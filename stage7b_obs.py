"""Stage 7b: snap only the OBSERVABLE part of the memory.

Finding that motivated this (results/stage7_a5_k32_s0.json and the probes in the README): with spare
capacity (4 Householder steps, 32 dims) the memory state is NOT a function of the group element. It
also carries history-dependent content that never decays and is never read. k-means on the full state
then clusters on that content (codeword purity 0.39) and the snap destroys the group state.

Control-theory view: the state S (d_v x d_k) is only ever read as  head(S @ T_w @ q), where w is a string
of future tokens (T_w the product of their transitions), q the read key of the last one and head the
network after the memory. Two things follow.
  Key side:   only the span of all T_w @ q matters. Gramian O = E[(T_w q)(T_w q)^T] over random future
              strings (lengths 0..32); E = eigenvectors with eigenvalue > 10% of the largest.
  Value side: only the directions the head is sensitive to matter. G = E[J^T J], J = d head / d read-out,
              on the model's own read-outs; F = eigenvectors with eigenvalue > 10% of the largest.
The snap (soft Hopfield step, learned codewords C_m of shape d_v x r_k):
  - WHICH codeword: decided in the clean coordinates only,  d_m = |F^T (S E - C_m)|^2
  - WHAT is replaced: everything the read keys can see,      S <- S + (sum_m w_m C_m - S E) E^T
No labels are used. E and F are computed once, when snapping is switched on, and then kept fixed.

On the first A5 model E and F both have rank 3: the state that matters is a 3 x 3 matrix, the
icosahedral (3-D rotation) representation of A5. Two earlier versions, one seed each, in results/pilot7:
  a5_o32_keyside_only   distances and replacement both on S E (32 x 3): accuracy flat at 0.9994 up to
                        8192, purity 0.984, 30% of length-8192 sequences fully correct
  a5_o32_replace_3x3_only  distances and replacement both on F^T S E (3 x 3): purity 1.000, but accuracy
                        still falls with position (0.40 on 513-8192)
The second one fails because the part of S E the head is NOT sensitive to (29 x 3) is a random walk:
its squared norm grows linearly with length (909 at 32 tokens, 23010 at 1024) and finally leaks into
the output. It has to be reset too, hence "decide in 3 x 3, replace all of S E".

Everything else (task, model, training, evaluation, result files) is stage 7; this script only swaps
the corrector. Variants:
  o1, o8, o16, o32, o64   as above; the part of S the read keys cannot see is left untouched
  z8, z32, z64            same decision, but the whole memory is replaced: S <- (sum_m w_m C_m) E^T
                          (the unseen part is set to zero; after a snap the memory is exactly a codeword)

Run:  python stage7b_obs.py --run a5_o32:0
      python stage7b_obs.py --spectrum a5_none:0      (observability spectrum of a saved stage-7 model)
"""

import math
import sys

import torch
import torch.nn as nn

import stage7_a5 as s7
from stage3_attractors import kmeans


@torch.no_grad()
def observability(net, task, n_words=4096, max_len=32, seed=123):
    """Eigen-decomposition of E[(T_w q)(T_w q)^T], largest first."""
    T, _, q = net.token_maps()
    gen = torch.Generator(device=task.device).manual_seed(seed)
    xw = torch.randint(0, task.n_tok, (n_words, max_len + 1), device=task.device, generator=gen)
    cur = q[xw[:, 0]]
    vecs = [cur]
    for i in range(1, max_len + 1):  # one more token in front of the string
        cur = torch.einsum("bij,bj->bi", T[xw[:, i]], cur)
        vecs.append(cur)
    V = torch.cat(vecs)
    ev, evec = torch.linalg.eigh(V.T @ V / len(V))
    return ev.flip(0), evec.flip(1)


def value_sensitivity(net, task, seed=124):
    """Eigen-decomposition of E[J^T J], J = d(output head)/d(read-out), on read-outs of random sequences."""
    with torch.no_grad():
        T, Bm, q = net.token_maps()
        gen = torch.Generator(device=task.device).manual_seed(seed)
        x, _ = task.batch(512, 40, gen)
        S, outs = T.new_zeros(len(x), net.A.d_v, net.A.d_k), []
        for i in range(40):
            S = S @ T[x[:, i]] + Bm[x[:, i]]
            outs.append(torch.einsum("bvk,bk->bv", S, q[x[:, i]]))
        R = torch.stack(outs[32:], 1).reshape(-1, net.A.d_v)
    with torch.enable_grad():
        J = torch.func.vmap(torch.func.jacrev(lambda v: net.out(net.trunk(v))))(R)
    ev, evec = torch.linalg.eigh(torch.einsum("nci,ncj->ij", J, J).detach() / len(R))
    return ev.flip(0), evec.flip(1)


ZERO_REST = False  # set from the variant name (z-variants)


class ObsSnap(nn.Module):
    def __init__(self, kind, d_v, d_k, M):
        super().__init__()
        self.active, self.zero_rest = False, ZERO_REST
        self.codes = nn.Parameter(torch.zeros(M, d_v, d_k))  # only the first rk columns are used
        self.log_beta = nn.Parameter(torch.zeros(()))
        self.register_buffer("E", torch.eye(d_k))
        self.register_buffer("F", torch.eye(d_v))
        self.register_buffer("rank", torch.tensor([d_v, d_k]))

    def forward(self, S):
        rv, rk = self.rank.tolist()
        E, F = self.E[:, :rk], self.F[:, :rv]
        SE, C = S @ E, self.codes[:, :, :rk]
        x, c = (F.T @ SE).flatten(1), (F.T @ C).flatten(1)
        d2 = (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None]
        w = torch.softmax(-self.log_beta.exp() * d2, 1)
        new = (w @ C.flatten(1)).view_as(SE)
        return (new @ E.T if self.zero_rest else S + (new - SE) @ E.T), S.new_zeros(()), d2.argmin(1)


@torch.no_grad()
def init_codebook(net, corr, K, task, seed):
    device = task.device
    ev, evec = observability(net, task)
    gv, gvec = value_sensitivity(net, task)
    rk, rv = max(1, int((ev > 0.1 * ev[0]).sum())), max(1, int((gv > 0.1 * gv[0]).sum()))
    corr.E.copy_(evec)
    corr.F.copy_(gvec)
    corr.rank.copy_(torch.tensor([rv, rk]))
    F_ = gvec[:, :rv]
    gen = torch.Generator(device=device).manual_seed(999)
    x, _ = task.batch(8192, 32, gen)
    T, Bm, _ = net.token_maps()
    S, keep, step = T.new_zeros(len(x), net.A.d_v, net.A.d_k), [], min(K, 32)
    for i in range(32):
        S = S @ T[x[:, i]] + Bm[x[:, i]]
        if (i + 1) % step == 0:
            idx = torch.randperm(len(x), device=device, generator=gen)[:max(1024, 32768 * step // 32)]
            keep.append(S[idx] @ evec[:, :rk])
    SE = torch.cat(keep)
    X = (F_.T @ SE).flatten(1)
    C = kmeans(X, corr.codes.shape[0], seed=seed)  # clusters found in the clean coordinates ...
    asg = torch.cdist(X, C).argmin(1)
    corr.codes.data.zero_()
    for m in range(len(C)):  # ... each codeword is the mean of S E over its cluster
        if (asg == m).any():
            corr.codes.data[m, :, :rk] = SE[asg == m].mean(0)
        else:
            corr.codes.data[m, :, :rk] = F_ @ C[m].view(rv, rk)
    w = (torch.cdist(X, C).min(1).values ** 2).mean()
    d2 = torch.cdist(C, C) ** 2
    nn_ = d2.masked_fill(d2 <= 16 * w, float("inf")).min(1).values
    nn_ = nn_[torch.isfinite(nn_)]
    scale = nn_.median() if len(nn_) else d2[d2 > 0].median()
    corr.log_beta.data.fill_(math.log(10.0 / scale.item()))
    return {"quant_err": w.item(), "nn_dist2": scale.item(), "beta0": 10.0 / scale.item(), "obs_rank": [rv, rk],
            "obs_spectrum": [round(v, 5) for v in ev.tolist()],
            "value_spectrum": [round(v, 5) for v in (gv / gv[0]).tolist()]}


def spectrum(name, seed):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(f"{s7.OUT}/models/stage7_{name}_s{seed}.pt", map_location=device)
    a = ck["args"]
    task = s7.Task(name.split("_")[0], a["tokens"], device)
    net = s7.GroupNet(task.n_tok, task.n_state, n_h=a["n_h"], d_k=a["d_k"], d_v=a["d_k"], width=a["width"]).to(device)
    net.load_state_dict(ck["net"])
    ev, _ = observability(net, task)
    gv, _ = value_sensitivity(net, task)
    print(f"{name} seed {seed}: key side rank {int((ev > 0.1 * ev[0]).sum())}, spectrum "
          + " ".join(f"{v:.3f}" for v in (ev / ev[0]).tolist()[:8]) + f" ...; value side rank "
          f"{int((gv > 0.1 * gv[0]).sum())}, spectrum " + " ".join(f"{v:.3f}" for v in (gv / gv[0]).tolist()[:8]) + " ...")


if __name__ == "__main__":
    if "--spectrum" in sys.argv:
        n, s = sys.argv[sys.argv.index("--spectrum") + 1].split(":")
        spectrum(n, s)
        sys.exit()
    # reuse stage 7 unchanged, with the corrector and its initialisation swapped
    s7.SNAP_K.update({"o1": 1, "o8": 8, "o16": 16, "o32": 32, "o64": 64, "z8": 8, "z32": 32, "z64": 64})
    s7.ORDER[:] = s7.ORDER + ["o64", "o32", "o16", "o8", "o1", "z64", "z32", "z8"]
    s7.Snap = ObsSnap
    s7.init_codebook = init_codebook
    if "--run" in sys.argv:
        v = sys.argv[sys.argv.index("--run") + 1].split(":")[0].split("_")[1]
        assert v[0] in "oz", "this script is for the o- and z-variants only; use stage7_a5.py for the others"
        ZERO_REST = v.startswith("z")
    s7.main()
