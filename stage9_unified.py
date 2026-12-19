"""Stage 9: one memory block for control state AND content; the part to snap is found automatically.

Task: stage 5's mixed task. Tokens are S3 elements (p = 0.88), write(key, value) (0.06) and
query(key) (0.06); 8 keys, 8 values. Output at every step: the running S3 product (6 classes), and at
queries the value the key holds now.

Model: ONE delta-rule block (2 Householder steps per token, beta in (0,2), d_k = d_v = 32). No split
into a "control block" and a "content block" as in stages 4-5.

Which part of the memory is the control state? Two properties of a direction a of the key space,
both computed from the trained model itself, without labels:
  conserved   no token erases it:  |T_tok a| = |a| for every token type.
              Erasure Gramian R = sum_tok (I - T_tok^T T_tok)^2; conserved = eigenvalues < 0.5.
              (A write to key i erases the old value along that key, so content directions are NOT conserved.)
  observable  some later read sees it: a in span{T_w q}. Gramian O = E[(T_w q)(T_w q)^T] over
              continuations w drawn from the task (lengths 0..32).
                      observable              not observable
      conserved       CONTROL STATE: snap     junk that performs a random walk (stage 7b): set to zero
      erased by       content: leave alone    irrelevant
      some token
Control directions E_c = top eigenvectors (> 10% of the largest) of O restricted to the conserved subspace;
junk E_j = the rest of the conserved subspace. Value side F as in stage 7b (output sensitivity, both heads).
Snap every K tokens:  decide the codeword from F^T S E_c;  S <- S + (C_m - S E_c) E_c^T - S E_j E_j^T.

Variants:  none   no snap
           f32    snap the full state every 32 tokens (as stage 4's "full")
           c8, c32, c64   the control-subspace snap above
Training as stage 5 (length 32 without snap, then length 128 with snap). Evaluation at 2048 and 8192.

Run:  python stage9_unified.py --pilot
      python stage9_unified.py --run c32:0 [--smoke]
      python stage9_unified.py --summary
"""

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import stage5_s3 as s5
import stage7_a5 as s7
from stage1_eigen import OUT
from stage3_attractors import kmeans
from stage4_mixed import N_VAL, Head, query_stats

N_G = s5.N_G
SNAP_K = {"f32": 32, "c8": 8, "c32": 32, "c64": 64}
ORDER = ["none", "f32", "c64", "c32", "c8"]


class OneBlockNet(nn.Module):
    def __init__(self, d_k=32, d_model=64, width=256):
        super().__init__()
        self.register_buffer("feat", s5.token_features())
        self.emb = nn.Linear(self.feat.shape[1], d_model, bias=False)
        self.A = Head(d_model, 2, 2.0, d_k, d_k)
        self.trunk = nn.Sequential(nn.Linear(d_k, width), nn.GELU())
        self.out = nn.Linear(width, N_G)
        self.val_out = nn.Linear(width, N_VAL)

    def token_params(self):
        return [z[0] for z in self.A.params(self.emb(self.feat)[None])]  # k (V,2,dk), v, beta (V,2), q (V,dk)

    def token_maps(self):
        k, v, beta, q = self.token_params()
        eye = torch.eye(self.A.d_k, device=k.device)
        T, B = eye.expand(k.shape[0], -1, -1), k.new_zeros(k.shape[0], self.A.d_v, self.A.d_k)
        for h in range(self.A.n_h):
            H = eye - beta[:, h, None, None] * k[:, h, :, None] * k[:, h, None, :]
            T, B = T @ H, B @ H + beta[:, h, None, None] * v[:, h, :, None] * k[:, h, None, :]
        return T, B, q

    def heads(self, r):
        h = self.trunk(r)
        return self.out(h), self.val_out(h)


def forward(net, corr, x, K, block=256, collect=False):
    """Chunkwise delta rule (as stage7_a5.forward); returns state logits, value logits, chosen codewords."""
    k, v, beta, q = net.token_params()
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
        outs.append((torch.einsum("bnck,bnvk->bncv", Qeff, torch.stack(starts, 1)) + O0).reshape(b, n * chunk, dv))
    sl, vl = net.heads(torch.cat(outs, 1))
    return sl, vl, codes


@torch.no_grad()
def states_seq(net, x, every):
    """Token loop without snapping; returns the states after tokens every, 2*every, ... and all read-outs."""
    T, B, q = net.token_maps()
    S, keep, outs = T.new_zeros(len(x), net.A.d_v, net.A.d_k), [], []
    for i in range(x.shape[1]):
        S = S @ T[x[:, i]] + B[x[:, i]]
        outs.append(torch.einsum("bvk,bk->bv", S, q[x[:, i]]))
        if (i + 1) % every == 0:
            keep.append(S.clone())
    return keep, torch.stack(outs, 1)


def decompose(net, device, seed=123):
    """Returns the bases E_c (control), E_j (junk), F (value side) and the spectra they were read off."""
    with torch.no_grad():
        T, _, q = net.token_maps()
        dk = net.A.d_k
        eye = torch.eye(dk, device=device)
        # conserved subspace: directions no token type erases
        D = eye - T.transpose(1, 2) @ T
        r_ev, r_vec = torch.linalg.eigh((D @ D).sum(0))
        cons = r_vec[:, r_ev < 0.5]
        # observability, with continuations drawn from the task itself (the first 8 tokens of a batch are forced writes)
        gen = torch.Generator(device=device).manual_seed(seed)
        xw = s5.make_batch(4096, 8 + 33, device, gen, True)[0][:, 8:]
        cur = q[xw[:, 0]]
        vecs = [cur]
        for i in range(1, 33):
            cur = torch.einsum("bij,bj->bi", T[xw[:, i]], cur)
            vecs.append(cur)
        V = torch.cat(vecs)
        O = V.T @ V / len(V)
        o_ev, o_vec = torch.linalg.eigh(cons.T @ O @ cons)  # observability restricted to the conserved subspace
        o_ev, o_vec = o_ev.flip(0), o_vec.flip(1)
        rc = max(1, int((o_ev > 0.1 * o_ev[0]).sum()))
        Ec, Ej = cons @ o_vec[:, :rc], cons @ o_vec[:, rc:]
        full_ev = torch.linalg.eigvalsh(O).flip(0)
        x = s5.make_batch(512, 48, device, gen, True)[0]
        _, R = states_seq(net, x, 48)
        R = R[:, 32:].reshape(-1, net.A.d_v)
    with torch.enable_grad():
        J = torch.func.vmap(torch.func.jacrev(lambda r: torch.cat(net.heads(r), -1)))(R)
    g_ev, g_vec = torch.linalg.eigh(torch.einsum("nci,ncj->ij", J, J).detach() / len(R))
    g_ev, g_vec = g_ev.flip(0), g_vec.flip(1)
    rv = max(1, int((g_ev > 0.1 * g_ev[0]).sum()))
    info = {"erasure_spectrum": [round(z, 4) for z in r_ev.tolist()], "n_conserved": cons.shape[1],
            "obs_in_conserved": [round(z, 5) for z in (o_ev / o_ev[0]).tolist()],
            "obs_full": [round(z, 5) for z in (full_ev / full_ev[0]).tolist()],
            "value_spectrum": [round(z, 5) for z in (g_ev / g_ev[0]).tolist()], "ranks": {"control": rc, "junk": Ej.shape[1],
                                                                                         "value": rv}}
    return Ec, Ej, g_vec[:, :rv], info


class CtrlSnap(nn.Module):
    def __init__(self, d_v, d_k, M):
        super().__init__()
        self.active = False
        self.codes = nn.Parameter(torch.zeros(M, d_v, d_k))  # only the first rc columns are used
        self.log_beta = nn.Parameter(torch.zeros(()))
        self.Ec = self.Ej = self.F = None

    def set_bases(self, Ec, Ej, F_):
        self.Ec, self.Ej, self.F = Ec, Ej, F_

    def forward(self, S):
        Ec, Ej, F_ = self.Ec, self.Ej, self.F
        SE, C = S @ Ec, self.codes[:, :, :Ec.shape[1]]
        x, c = (F_.T @ SE).flatten(1), (F_.T @ C).flatten(1)
        d2 = (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None]
        w = torch.softmax(-self.log_beta.exp() * d2, 1)
        new = (w @ C.flatten(1)).view_as(SE)
        return S + (new - SE) @ Ec.T - (S @ Ej) @ Ej.T, S.new_zeros(()), d2.argmin(1)


@torch.no_grad()
def beta_from(X, C):
    w = (torch.cdist(X, C).min(1).values ** 2).mean()
    d2 = torch.cdist(C, C) ** 2
    nn_ = d2.masked_fill(d2 <= 16 * w, float("inf")).min(1).values
    nn_ = nn_[torch.isfinite(nn_)]
    scale = nn_.median() if len(nn_) else d2[d2 > 0].median()
    return math.log(10.0 / scale.item()), {"quant_err": w.item(), "nn_dist2": scale.item()}


def init_snap(net, corr, variant, K, device, seed):
    gen = torch.Generator(device=device).manual_seed(999)
    x = s5.make_batch(8192, 32, device, gen, True)[0]
    step = min(K, 32)
    keep, _ = states_seq(net, x, step)
    per = max(1024, 32768 * step // 32)
    S = torch.cat([s[torch.randperm(len(x), device=device, generator=gen)[:per]] for s in keep])
    with torch.no_grad():
        if variant.startswith("f"):
            X = S.flatten(1)
            C = kmeans(X, corr.codes.shape[0], seed=seed)
            corr.codes.data.copy_(C.view_as(corr.codes))
            lb, info = beta_from(X, C)
            corr.log_beta.data.fill_(lb)
            return info
    Ec, Ej, F_, info = decompose(net, device)
    corr.set_bases(Ec, Ej, F_)
    with torch.no_grad():
        SE = S @ Ec
        X = (F_.T @ SE).flatten(1)
        C = kmeans(X, corr.codes.shape[0], seed=seed)
        asg = torch.cdist(X, C).argmin(1)
        corr.codes.data.zero_()
        for m in range(len(C)):
            corr.codes.data[m, :, :Ec.shape[1]] = SE[asg == m].mean(0) if (asg == m).any() else F_ @ C[m].view(F_.shape[1], -1)
        lb, info2 = beta_from(X, C)
        corr.log_beta.data.fill_(lb)
    return {**info, **info2}


@torch.no_grad()
def evaluate(net, corr, K, device, seed, smoke):
    net.eval()
    res = {}
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if smoke else [(2048, 256, "len_a"), (8192, 64, "len_b")]:
        x, ys, yv, dist = s5.make_batch(B, L, device, gen, True)
        sl, vl, codes = forward(net, corr, x, K, collect=(tag == "len_a"))
        c = sl.argmax(-1) == ys
        res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                    "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                  for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L},
                    "query": query_stats(vl, yv, dist)}
        if codes:
            cnt = torch.zeros(corr.codes.shape[0], N_G, device=device)
            for i, j in codes:
                cnt.index_put_((j, ys[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            res["codes_used"] = int((cnt.sum(1) > 0).sum())
            res["purity_vs_state"] = (cnt.max(1).values.sum() / cnt.sum()).item()
    return res


def train(variant, seed, args, device, pilot=False):
    K = SNAP_K.get(variant, 0)
    torch.manual_seed(seed)
    net = OneBlockNet(d_k=args.d_k).to(device)
    corr = None
    if K:
        corr = (s7.Snap("hop", net.A.d_v, net.A.d_k, args.M) if variant.startswith("f")
                else CtrlSnap(net.A.d_v, net.A.d_k, args.M)).to(device)
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.steps1 + (0 if pilot else args.steps2)
    sched = s7.lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log, info = time.time(), [], {}
    for step in range(total):
        if step == args.steps1 and corr is not None:
            info = init_snap(net, corr, variant, K, device, seed)
            corr.active = True
        x, ys, yv, _ = s5.make_batch(args.batch, 32 if step < args.steps1 else args.train_len, device, gen, True)
        sl, vl, _ = forward(net, corr, x, K)
        ls = F.cross_entropy(sl.reshape(-1, N_G), ys.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        (ls + lv).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            acc = (sl.argmax(-1) == ys).float().mean().item()
            qa = ((vl.argmax(-1) == yv) & (yv >= 0)).sum().item() / max(1, (yv >= 0).sum().item())
            log.append([step, round(ls.item(), 5), round(lv.item(), 5), round(acc, 4), round(qa, 4)])
            if pilot or args.verbose:
                print(f"step {step}: state CE {ls.item():.4f} acc {acc:.3f}   value CE {lv.item():.4f} acc {qa:.3f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    return net, corr, log, round(time.time() - t0, 1), info, K


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage9_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for v in ORDER:
        rs = sorted([r for r in rows if r["variant"] == v], key=lambda r: r["seed"])
        if not rs:
            continue
        a, b = [r["len_a"]["state_perfect"] for r in rs], [r["len_b"]["state_perfect"] for r in rs]
        s = (f"{v:5s} n={len(rs)}  state fully correct @2048: " + " ".join(f"{z:.2f}" for z in a) + "  @8192: " +
             " ".join(f"{z:.2f}" for z in b) + "   query acc @8192: " +
             " ".join(f"{r['len_b']['query']['all']:.3f}" for r in rs) + "   query, written > 512 tokens ago: " +
             " ".join(f"{r['len_b']['query'].get('d513-inf', float('nan')):.3f}" for r in rs))
        if "purity_vs_state" in rs[0]:
            s += "   purity " + " ".join(f"{r['purity_vs_state']:.3f}" for r in rs)
        if "ranks" in rs[0]:
            s += "   ranks control/junk/value " + " ".join(
                f"{r['ranks']['control']}/{r['ranks']['junk']}/{r['ranks']['value']}" for r in rs)
        lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage9_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="variant:seed, e.g. c32:0")
    p.add_argument("--pilot", action="store_true", help="phase 1 only, then print the decomposition")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--d-k", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--steps1", type=int, default=2000)
    p.add_argument("--steps2", type=int, default=3000)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        return summary()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.pilot:
        net, _, _, secs, _, _ = train("none", args.seed, args, device, pilot=True)
        net.eval()
        Ec, Ej, F_, info = decompose(net, device)
        print(json.dumps(info))
        return
    variant, seed = args.run.split(":")
    seed = int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    net, corr, log, secs, info, K = train(variant, seed, args, device)
    res = {"variant": variant, "seed": seed, "K": K, "M": args.M, "d_k": args.d_k, "steps": [args.steps1, args.steps2],
           "train_seconds": secs, "train_log": log, **info}
    res.update(evaluate(net, corr, K, device, seed, args.smoke))
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        st = {"net": net.state_dict(), "corr": corr.state_dict() if corr else None, "args": vars(args)}
        if isinstance(corr, CtrlSnap):
            st.update({"Ec": corr.Ec, "Ej": corr.Ej, "F": corr.F})
        torch.save(st, os.path.join(OUT, "models", f"stage9_{variant}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage9_{variant}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    keep = {k: v for k, v in res.items() if k not in ("train_log", "erasure_spectrum", "obs_in_conserved", "obs_full",
                                                      "value_spectrum")}
    print(json.dumps(keep), flush=True)


if __name__ == "__main__":
    main()
