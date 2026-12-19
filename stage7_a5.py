"""Stage 7: larger groups (A5 is the standard hard case) with a chunk-parallel implementation.

Task: every token is a group element (uniform over the whole group); the model outputs the running
product at every step. A5 = even permutations of 5 objects, 60 elements, the smallest non-solvable
group (its word problem is the classic task that fixed-depth parallel models cannot track).

Memory: one delta-rule block (2 Householder steps per token, beta in (0,2)), as block A before.
Every K tokens the state is snapped with the soft Hopfield step (M learned codewords).

What is new in the implementation: between two snaps the memory is LINEAR, so a whole chunk is
computed by parallel prefix (log2 K rounds of batched matrix products) for all chunks at once;
only the chunk-boundary snaps are sequential. forward() does this; forward_seq() is the plain
token-by-token loop and is used as the reference (--check) and for the perturbation test.

Variants (name = group_variant):
  none   no snap                k1/k8/k16/k32/k64   snap every K tokens
  gru    GRU, hidden 128        gru256              GRU, hidden 256

Run:  python stage7_a5.py --check
      python stage7_a5.py --pilot a5 [--n-h 2] [--steps1 4000]
      python stage7_a5.py --run a5_k32:0 [--smoke]
      python stage7_a5.py --bench a5          (seconds per training step, run it alone)
      python stage7_a5.py --summary
"""

import argparse
import glob
import itertools
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage1_eigen import OUT
from stage3_attractors import Corrector, kmeans
from stage4_mixed import Head
from stage5_s3 import prefix_products

SNAP_K = {"k1": 1, "k8": 8, "k16": 16, "k32": 32, "k64": 64}
# settings found in pilots (results/pilot7): with all 60 elements as tokens the 2-step, 16-dim memory did not
# learn A5 (6% after 6000 steps, with or without a length curriculum); 4 steps, 32 dims and a curriculum did.
PRESETS = {"a5": dict(tokens="all", n_h=4, d_k=32, curric=True, steps1=6000, steps2=4000),
           "a5g": dict(tokens="gen2", n_h=2, d_k=16, curric=False, steps1=3000, steps2=3000),
           "s3": dict(tokens="all", n_h=2, d_k=16, curric=False, steps1=1000, steps2=2000)}
ORDER = ["none", "k64", "k32", "k16", "k8", "k1", "gru", "gru256"]
PERTURB = [0.35, 0.55]


def make_group(name):
    """'s3', 's4', 's5' (all permutations) or 'a4', 'a5' (even ones). table[a, b] = a then b."""
    name = name[:2]
    n = int(name[1])
    perms = list(itertools.permutations(range(n)))
    if name[0] == "a":
        perms = [p for p in perms if sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n)) % 2 == 0]
    idx = {p: i for i, p in enumerate(perms)}
    table = torch.tensor([[idx[tuple(perms[b][perms[a][i]] for i in range(n))] for b in range(len(perms))]
                          for a in range(len(perms))])
    orders = []
    for g in range(len(perms)):
        h, o = g, 1
        while h != 0:
            h, o = table[h, g].item(), o + 1
        orders.append(o)
    return table, orders, perms


def make_task(group, tokens):
    """tokens 'all': every group element is a token. 'gen2' (A5 only): two generators, the 3-cycle
    (0 1 2) and the 5-cycle (0 1 2 3 4). Returns (table, orders of the token elements, token -> element)."""
    table, orders, perms = make_group(group)
    if tokens == "all":
        elems = list(range(len(perms)))
    else:
        assert group[:2] == "a5" and tokens == "gen2"
        elems = [perms.index((1, 2, 0, 3, 4)), perms.index((1, 2, 3, 4, 0))]
    return table, [orders[e] for e in elems], torch.tensor(elems)


class Task:
    def __init__(self, group, tokens, device):
        table, self.orders, elems = make_task(group, tokens)
        self.table, self.elems, self.device = table.to(device), elems.to(device), device
        self.n_tok, self.n_state = len(elems), len(table)

    def batch(self, b, L, gen=None):
        x = torch.randint(0, self.n_tok, (b, L), device=self.device, generator=gen)
        return x, prefix_products(self.elems[x], self.table)


class GroupNet(nn.Module):
    def __init__(self, n_tok, n_state, n_h=2, d_k=16, d_v=16, d_model=64, width=256):
        super().__init__()
        self.emb = nn.Embedding(n_tok, d_model)
        self.A = Head(d_model, n_h, 2.0, d_k, d_v)
        self.trunk = nn.Sequential(nn.Linear(d_v, width), nn.GELU())
        self.out = nn.Linear(width, n_state)

    def token_maps(self):
        """Per token type: S -> S @ T + B (all Householder sub-steps folded together), and the read key q."""
        k, v, beta, q = self.A.params(self.emb.weight[None])
        eye = torch.eye(self.A.d_k, device=k.device)
        T = eye.expand(k.shape[1], -1, -1)
        B = k.new_zeros(k.shape[1], self.A.d_v, self.A.d_k)
        for h in range(self.A.n_h):
            kh, vh, bh = k[0, :, h], v[0, :, h], beta[0, :, h, None, None]
            H = eye - bh * kh[:, :, None] * kh[:, None, :]
            T = T @ H
            B = B @ H + bh * vh[:, :, None] * kh[:, None, :]
        return T, B, q[0]


class Snap(Corrector):
    """The same soft snap as Corrector('hop'), with the distances computed from inner products
    (the original builds a (batch, M, d_v, d_k) tensor per snap, too much memory for per-token snapping)."""

    def forward(self, S):
        x, c = S.flatten(1), self.codes.flatten(1)
        d2 = (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None]
        w = torch.softmax(-self.log_beta.exp() * d2, 1)
        return (w @ c).view_as(S), S.new_zeros(()), d2.argmin(1)


def prefix_affine(A, B):
    """Running composition of the maps S -> S @ A_t + B_t along dim 1, in log2(T) parallel rounds."""
    s, t = 1, A.shape[1]
    while s < t:
        A2 = A[:, :-s] @ A[:, s:]
        B2 = B[:, :-s] @ A[:, s:] + B[:, s:]
        A, B = torch.cat([A[:, :s], A2], 1), torch.cat([B[:, :s], B2], 1)
        s *= 2
    return A, B


def forward(net, corr, x, K, block=256, collect=False):
    """K = snap interval (0 = never). Chunkwise form of the delta rule (as in the DeltaNet paper):
    inside a chunk, write u_t = beta_t (v_t - S_{t-1} k_t), so S_t = S_0 + sum_{i<=t} u_i k_i^T and
    (I + diag(beta) strict_lower(K K^T)) U = diag(beta) (V - K S_0^T): one triangular solve per chunk, done
    for all chunks at once. U is linear in S_0, so every chunk reduces to S_0 -> S_0 A + B plus a read-out
    map; only the chunk-boundary snaps are sequential. Each Householder sub-step counts as one micro-step."""
    k, v, beta, q = (z[0] for z in net.A.params(net.emb.weight[None]))
    b, L = x.shape
    nh, dk, dv = net.A.n_h, net.A.d_k, net.A.d_v
    snap = corr is not None and corr.active and K > 0
    chunk = K if snap else min(L, 32)
    m = chunk * nh
    assert L % chunk == 0 and block % chunk == 0
    dev = x.device
    mask = (torch.arange(m, device=dev)[None] < (torch.arange(chunk, device=dev)[:, None] + 1) * nh).float()
    eye_m, eye_k = torch.eye(m, device=dev), torch.eye(dk, device=dev)
    S0 = k.new_zeros(b, dv, dk)
    outs, codes = [], []
    for o in range(0, L, block):
        xb = x[:, o:o + block]
        n = xb.shape[1] // chunk
        xc = xb.reshape(b * n, chunk)
        Kc, Vc, Bc = k[xc].reshape(b * n, m, dk), v[xc].reshape(b * n, m, dv), beta[xc].reshape(b * n, m)
        low = torch.tril(Kc @ Kc.transpose(1, 2), -1)
        M = torch.linalg.solve_triangular(eye_m + Bc[:, :, None] * low, torch.diag_embed(Bc), upper=False)
        U0, W = M @ Vc, M @ Kc
        Ac = (eye_k - W.transpose(1, 2) @ Kc).view(b, n, dk, dk)
        Bm = (U0.transpose(1, 2) @ Kc).view(b, n, dv, dk)
        Qc = q[xc]
        P = (Qc @ Kc.transpose(1, 2)) * mask
        Qeff, O0 = (Qc - P @ W).view(b, n, chunk, dk), (P @ U0).view(b, n, chunk, dv)
        starts = []
        for c in range(n):
            starts.append(S0)
            S0 = S0 @ Ac[:, c] + Bm[:, c]
            if snap and o + (c + 1) * chunk < L:
                S0, _, j = corr(S0)
                if collect:
                    codes.append((o + (c + 1) * chunk - 1, j))
        r = torch.einsum("bnck,bnvk->bncv", Qeff, torch.stack(starts, 1)) + O0
        outs.append(r.reshape(b, n * chunk, dv))
    return net.out(net.trunk(torch.cat(outs, 1))), codes


def forward_prefix(net, corr, x, K, block=1024, collect=False):
    """Earlier attempt, kept for the benchmark: parallel prefix over dense per-token transition matrices.
    Correct, but O(T log T) products of d_k x d_k matrices: no faster than the token loop, 10x the memory."""
    T, Bm, q = net.token_maps()
    b, L = x.shape
    dk, dv = net.A.d_k, net.A.d_v
    snap = corr is not None and corr.active and K > 0
    chunk = K if snap else min(L, 128)
    assert L % chunk == 0 and block % chunk == 0
    S0 = T.new_zeros(b, dv, dk)
    outs, codes = [], []
    for o in range(0, L, block):
        xb = x[:, o:o + block]
        n = xb.shape[1] // chunk
        PA, PB = prefix_affine(T[xb].view(b * n, chunk, dk, dk), Bm[xb].view(b * n, chunk, dv, dk))
        PA, PB = PA.view(b, n, chunk, dk, dk), PB.view(b, n, chunk, dv, dk)
        starts = []
        for c in range(n):
            starts.append(S0)
            S0 = S0 @ PA[:, c, -1] + PB[:, c, -1]
            if snap and o + (c + 1) * chunk < L:
                S0, _, j = corr(S0)
                if collect:
                    codes.append((o + (c + 1) * chunk - 1, j))
        qx = q[xb].view(b, n, chunk, dk)
        Aq = torch.einsum("bnckj,bncj->bnck", PA, qx)
        r = torch.einsum("bnvk,bnck->bncv", torch.stack(starts, 1), Aq) + torch.einsum("bncvk,bnck->bncv", PB, qx)
        outs.append(r.reshape(b, n * chunk, dv))
    return net.out(net.trunk(torch.cat(outs, 1))), codes


def forward_seq(net, corr, x, K, perturb=None, grab=None):
    """Reference: one token at a time. perturb = (token index, delta added to the state after it)."""
    T, Bm, q = net.token_maps()
    b, L = x.shape
    snap = corr is not None and corr.active and K > 0
    S = T.new_zeros(b, net.A.d_v, net.A.d_k)
    outs, grabbed = [], None
    for i in range(L):
        S = S @ T[x[:, i]] + Bm[x[:, i]]
        outs.append(torch.einsum("bvk,bk->bv", S, q[x[:, i]]))
        if grab is not None and i == grab:
            grabbed = S.clone()
        if perturb is not None and i == perturb[0]:
            S = S + perturb[1]
        if snap and (i + 1) % K == 0 and i + 1 < L:
            S, _, _ = corr(S)
    return net.out(net.trunk(torch.stack(outs, 1))), grabbed


@torch.no_grad()
def init_codebook(net, corr, K, task, seed):
    """k-means on states at snap positions of length-32 runs; no labels are used."""
    device = task.device
    gen = torch.Generator(device=device).manual_seed(999)
    x, _ = task.batch(8192, 32, gen)
    T, Bm, _ = net.token_maps()
    S, keep, step = T.new_zeros(len(x), net.A.d_v, net.A.d_k), [], min(K, 32)
    for i in range(32):
        S = S @ T[x[:, i]] + Bm[x[:, i]]
        if (i + 1) % step == 0:
            keep.append(S.flatten(1)[torch.randperm(len(x), device=device, generator=gen)[:max(1024, 32768 * step // 32)]])
    X = torch.cat(keep)
    if len(X) > 32768:
        X = X[torch.randperm(len(X), device=device, generator=gen)[:32768]]
    C = kmeans(X, corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    w = (torch.cdist(X, C).min(1).values ** 2).mean()  # spread of states around their codeword
    d2 = torch.cdist(C, C) ** 2
    nn_ = d2.masked_fill(d2 <= 16 * w, float("inf")).min(1).values  # nearest codeword of ANOTHER cluster
    nn_ = nn_[torch.isfinite(nn_)]
    scale = nn_.median() if len(nn_) else d2[d2 > 0].median()
    corr.log_beta.data.fill_(math.log(10.0 / scale.item()))
    return {"quant_err": w.item(), "nn_dist2": scale.item(), "beta0": 10.0 / scale.item()}


@torch.no_grad()
def pole_stats(net, orders):
    """For every token: the two eigenvalues of its transition that are farthest from 1."""
    T, _, _ = net.token_maps()
    ev = torch.linalg.eigvals(T.double().cpu())
    by = {}
    for g, o in enumerate(orders):
        if o == 1:
            by.setdefault("1", {"dev": []})["dev"].append((ev[g] - 1).abs().max().item())
            continue
        z = ev[g][(ev[g] - 1).abs().argsort(descending=True)[:2]]
        allowed = [min(a, 360 - a) for a in (360.0 * j / o for j in range(1, o))]
        errs = [min(abs(math.degrees(math.atan2(abs(c.imag), c.real)) - a) for a in allowed) for c in z.tolist()]
        d = by.setdefault(str(o), {"angle_err": [], "mag": []})
        d["angle_err"].append(max(errs))
        d["mag"].append(z.abs().mean().item())
    return {o: {k: [sum(v) / len(v), max(v), min(v)] for k, v in d.items()} for o, d in by.items()}


@torch.no_grad()
def evaluate(net, corr, K, task, seed, smoke):
    net.eval()
    device, n_st = task.device, task.n_state
    res = {}
    L1, L2 = (256, 512) if smoke else (2048, 8192)
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for L, B, tag in [(L1, 256, "len_a"), (L2, 64, "len_b")]:
        x, ys = task.batch(B, L, gen)
        logits, codes = forward(net, corr, x, K, collect=(tag == "len_a"))
        c = logits.argmax(-1) == ys
        res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                    "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                  for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L}}
        if codes:
            cnt = torch.zeros(corr.codes.shape[0], n_st, device=device)
            for i, j in codes:
                cnt.index_put_((j, ys[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            res["codes_used"] = int((cnt.sum(1) > 0).sum())
            res["purity_vs_state"] = (cnt.max(1).values.sum() / cnt.sum()).item()
            res["states_with_a_code"] = int((cnt.argmax(1)[cnt.sum(1) > 0]).unique().numel())
    # push the state after token 40 towards the mean state of the NEAREST other group element
    x, ys = task.batch(512 if smoke else 4096, 256 if smoke else 512, gen)
    l0, SA = forward_seq(net, corr, x, K, grab=39)
    s40 = ys[:, 39]
    mu = torch.stack([SA[s40 == c].mean(0) if (s40 == c).any() else SA.mean(0) for c in range(n_st)])
    dm = torch.cdist(mu.flatten(1), mu.flatten(1)) + 1e9 * torch.eye(n_st, device=device)
    near = dm.argmin(1)
    c0 = l0.argmax(-1) == ys
    res["perturb"] = {"clean": {"65-128": c0[:, 64:128].float().mean().item(),
                                "129-end": c0[:, 128:].float().mean().item()}}
    for r in PERTURB:
        l1, _ = forward_seq(net, corr, x, K, perturb=(39, r * (mu[near[s40]] - mu[s40])))
        c = l1.argmax(-1) == ys
        res["perturb"][str(r)] = {"65-128": c[:, 64:128].float().mean().item(),
                                  "129-end": c[:, 128:].float().mean().item()}
    res["mean_state_gap"] = {"nearest": dm.min(1).values.mean().item(),
                             "median": torch.cdist(mu.flatten(1), mu.flatten(1)).median().item()}
    res["poles"] = pole_stats(net, task.orders)
    return res


def lr_schedule(opt, total):
    warm = max(1, total // 20)
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


def phase1_len(step, args):
    """Phase 1 length. With --curric the length doubles from 2 to 32 over the first half of phase 1."""
    if not args.curric:
        return 32
    return min(32, 2 ** (1 + int(5 * step / max(1, args.steps1 // 2))))


def train(group, variant, seed, args, device, pilot=False):
    task = Task(group, args.tokens, device)
    K = SNAP_K.get(variant, 0)
    torch.manual_seed(seed)
    net = GroupNet(task.n_tok, task.n_state, n_h=args.n_h, d_k=args.d_k, d_v=args.d_k, width=args.width).to(device)
    corr = Snap("hop", net.A.d_v, net.A.d_k, args.M).to(device) if K else None
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.steps1 + (0 if pilot else args.steps2)
    sched = lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log, info, t_phase = time.time(), [], {}, [0.0, 0.0]
    for step in range(total):
        if step == args.steps1 and corr is not None:
            info = init_codebook(net, corr, K, task, seed)
            corr.active = True
        ph = int(step >= args.steps1)
        x, ys = task.batch(args.batch, args.train_len if ph else phase1_len(step, args), gen)
        ts = time.time()
        logits, _ = forward(net, corr, x, K)
        loss = F.cross_entropy(logits.reshape(-1, task.n_state), ys.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            acc = (logits.argmax(-1) == ys).float().mean().item()
            log.append([step, round(loss.item(), 5), round(acc, 4)])
            if pilot or args.verbose:
                print(f"step {step}: CE {loss.item():.4f} acc {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
        t_phase[ph] += time.time() - ts
    info["sec_per_step"] = [t_phase[0] / max(1, args.steps1), t_phase[1] / max(1, total - args.steps1)]
    if device == "cuda":
        info["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return net, corr, log, round(time.time() - t0, 1), info, (task, K)


class GRUNet(nn.Module):
    def __init__(self, n_tok, n_state, hidden):
        super().__init__()
        self.emb = nn.Embedding(n_tok, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_state)

    def forward(self, x):
        return self.out(self.gru(self.emb(x))[0])


def run_gru(group, variant, seed, args, device):
    task = Task(group, args.tokens, device)
    torch.manual_seed(seed)
    net = GRUNet(task.n_tok, task.n_state, 256 if variant == "gru256" else 128).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    total = args.steps1 + args.steps2
    sched = lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(total):
        x, ys = task.batch(args.batch, phase1_len(step, args) if step < args.steps1 else args.train_len, gen)
        logits = net(x)
        loss = F.cross_entropy(logits.reshape(-1, task.n_state), ys.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            log.append([step, round(loss.item(), 5), round((logits.argmax(-1) == ys).float().mean().item(), 4)])
    res = {"train_seconds": round(time.time() - t0, 1), "train_log": log,
           "params": sum(p.numel() for p in net.parameters())}
    net.eval()
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    with torch.no_grad():
        for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if args.smoke else [(2048, 256, "len_a"),
                                                                                         (8192, 64, "len_b")]:
            x, ys = task.batch(B, L, gen)
            c = net(x).argmax(-1) == ys
            res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                        "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                      for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L}}
    return res


def check(device):
    for name, n, hist in [("s3", 6, {1: 1, 2: 3, 3: 2}), ("a5", 60, {1: 1, 2: 15, 3: 20, 5: 24}),
                          ("s4", 24, {1: 1, 2: 9, 3: 8, 4: 6})]:
        table, orders, _ = make_group(name)
        t = table
        a, b, c = torch.meshgrid(torch.arange(n), torch.arange(n), torch.arange(n), indexing="ij")
        assoc = (t[t[a, b], c] == t[a, t[b, c]]).all().item()
        h = {o: orders.count(o) for o in sorted(set(orders))}
        nc = (t != t.T).sum().item()
        print(f"{name}: {n} elements, associative {assoc}, orders {h} (expected {hist}), "
              f"non-commuting ordered pairs {nc}, identity row ok {(t[0] == torch.arange(n)).all().item()}")
        g = torch.randint(0, n, (4, 50))
        ref = g.clone()
        for i in range(1, 50):
            ref[:, i] = t[ref[:, i - 1], g[:, i]]
        print("   prefix_products vs loop mismatches:", (prefix_products(g, t) != ref).sum().item())
    torch.manual_seed(0)
    net = GroupNet(60, 60).to(device)
    corr = Snap("hop", 16, 16, 128).to(device)
    corr.codes.data.normal_()
    corr.active = True
    x = torch.randint(0, 60, (8, 256), device=device)
    S = torch.randn(8, 16, 16, device=device)
    old = Corrector.forward(corr, S)
    print(f"   Snap vs original Corrector: max difference {(old[0] - corr(S)[0]).abs().max().item():.2e}, "
          f"same codeword {(old[2] == corr(S)[2]).all().item()}")
    with torch.no_grad():
        for K in [0, 1, 8, 32, 64]:
            a, _ = forward(net, corr, x, K, block=128)
            a2, _ = forward_prefix(net, corr, x, K, block=128)
            b, _ = forward_seq(net, corr, x, K)
            print(f"   K={K}: max |logit difference| to the token loop: chunkwise {(a - b).abs().max().item():.2e}, "
                  f"prefix {(a2 - b).abs().max().item():.2e} (logit scale {b.abs().max().item():.2f})")
        # folded token maps vs the original Householder sub-steps
        e = net.emb(x)
        p = net.A.params(e)
        S = e.new_zeros(8, 16, 16)
        T, Bm, _ = net.token_maps()
        S2 = S.clone()
        for i in range(64):
            S = net.A.step(S, p, i)
            S2 = S2 @ T[x[:, i]] + Bm[x[:, i]]
        print(f"   folded maps vs Head.step after 64 tokens: max difference {(S - S2).abs().max().item():.2e}")


def bench(group, args, device):
    """Seconds per training step (forward + backward), length 128, batch 256. Run with nothing else on the GPU."""
    task = Task(group, args.tokens, device)
    n_tok, rows = task.n_state, {}
    x, ys = task.batch(args.batch, 128)

    def timeit(fn, params):
        torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
        for i in range(25):
            if i == 5:
                torch.cuda.synchronize() if device == "cuda" else None
                t0 = time.time()
            loss = F.cross_entropy(fn().reshape(-1, n_tok), ys.reshape(-1))
            for q in params:
                q.grad = None
            loss.backward()
        torch.cuda.synchronize() if device == "cuda" else None
        return [(time.time() - t0) / 20, torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0]

    net = GroupNet(task.n_tok, task.n_state, n_h=args.n_h, d_k=args.d_k, d_v=args.d_k, width=args.width).to(device)
    corr = Snap("hop", net.A.d_v, net.A.d_k, args.M).to(device)
    corr.codes.data.normal_()
    corr.active = True
    ps = list(net.parameters()) + list(corr.parameters())
    for name, K in [("none", 0), ("k64", 64), ("k32", 32), ("k16", 16), ("k8", 8), ("k1", 1)]:
        rows[f"chunkwise {name}"] = timeit(lambda: forward(net, corr, x, K)[0], ps)
    rows["dense prefix, k32"] = timeit(lambda: forward_prefix(net, corr, x, 32)[0], ps)
    rows["token loop, k32"] = timeit(lambda: forward_seq(net, corr, x, 32)[0], ps)
    rows["token loop, none"] = timeit(lambda: forward_seq(net, corr, x, 0)[0], ps)
    for hid in (128, 256):
        g = GRUNet(task.n_tok, task.n_state, hid).to(device)
        rows[f"GRU {hid} (cuDNN)"] = timeit(lambda: g(x), list(g.parameters()))
    for k, v in rows.items():
        print(f"  {k:28s} {1000 * v[0]:8.1f} ms per step   peak GPU memory {v[1]:.2f} GB")
    with open(os.path.join(OUT, f"stage7_{group}_bench.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage7_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for group in sorted({r["group"] for r in rows}):
        lines.append(f"== {group}: seeds fully correct at 2048 / at 8192; per-seed fraction of fully correct sequences")
        for v in ORDER:
            rs = sorted([r for r in rows if r["group"] == group and r["variant"] == v], key=lambda r: r["seed"])
            if not rs:
                continue
            a = [r["len_a"]["state_perfect"] for r in rs]
            b = [r["len_b"]["state_perfect"] for r in rs]
            s = (f"  {v:7s} n={len(rs)}  {sum(z >= 0.99 for z in a)}/{len(rs)}  {sum(z >= 0.99 for z in b)}/{len(rs)}"
                 f"   @2048: " + " ".join(f"{z:.2f}" for z in a) + "   @8192: " + " ".join(f"{z:.2f}" for z in b) +
                 "   acc 513-8192: " + " ".join(f"{list(r['len_b']['state_acc'].values())[-1]:.3f}" for r in rs))
            if "purity_vs_state" in rs[0]:
                s += ("   purity " + " ".join(f"{r['purity_vs_state']:.3f}" for r in rs) +
                      "   codes " + " ".join(f"{r['codes_used']}({r['states_with_a_code']})" for r in rs))
            if "perturb" in rs[0]:
                s += "   push 0.35 (129-end): " + " ".join(f"{r['perturb']['0.35']['129-end']:.2f}" for r in rs)
            if "sec_per_step" in rs[0]:
                s += f"   s/step phase2 {sum(r['sec_per_step'][1] for r in rs) / len(rs):.3f}"
            lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage7_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="group_variant:seed, e.g. a5_k32:0")
    p.add_argument("--pilot", help="group name: phase 1 only, prints the learning curve")
    p.add_argument("--bench", help="group name")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int, default=128)
    p.add_argument("--n-h", type=int)
    p.add_argument("--d-k", type=int)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--steps1", type=int)
    p.add_argument("--steps2", type=int)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--tokens", choices=["all", "gen2"])
    p.add_argument("--curric", action="store_true", default=None, help="phase 1: lengths 2, 4, ..., 32")
    p.add_argument("--no-curric", dest="curric", action="store_false")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffix for the result file (for non-default settings)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.summary:
        return summary()
    if args.check:
        return check(device)
    group = args.bench or args.pilot or args.run.split(":")[0].split("_")[0]
    for k, v in PRESETS[group].items():  # preset for the group; explicit command-line values win
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.bench:
        return bench(args.bench, args, device)
    if args.pilot:
        net, _, _, secs, info, (task, _) = train(args.pilot, "none", args.seed, args, device, pilot=True)
        print(json.dumps({"seconds": secs, "sec_per_step": info["sec_per_step"], "poles": pole_stats(net, task.orders)}))
        return
    name, seed = args.run.split(":")
    group, variant = name.split("_")
    seed = int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    res = {"group": group, "variant": variant, "seed": seed, "M": args.M, "n_h": args.n_h, "d_k": args.d_k,
           "steps": [args.steps1, args.steps2], "lr": args.lr, "tokens": args.tokens, "curric": args.curric}
    if variant.startswith("gru"):
        res.update(run_gru(group, variant, seed, args, device))
    else:
        net, corr, log, secs, info, (task, K) = train(group, variant, seed, args, device)
        res.update({"K": K, "train_seconds": secs, "train_log": log, **info})
        res.update(evaluate(net, corr, K, task, seed, args.smoke))
        if not args.smoke:
            os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
            torch.save({"net": net.state_dict(), "corr": corr.state_dict() if corr else None, "args": vars(args)},
                       os.path.join(OUT, "models", f"stage7_{name}{args.tag}_s{seed}.pt"))
    out = f"stage7_{name}{args.tag}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log", "poles")})[:900], flush=True)


if __name__ == "__main__":
    main()
