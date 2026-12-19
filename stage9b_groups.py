"""Stage 9b: stage 9 (one memory block, control subspace found automatically) for other groups.

Same method as stage9_unified.py; the group part of the mixed task is now any group from stage 7
(tokens = all its elements), in particular A5 with its 60 elements. Key-value part unchanged
(8 keys, 8 values, write p = 0.06, query p = 0.06).

Presets:  s3  2 Householder steps, 32 dims, 2000 + 3000 steps
          a5  4 Householder steps, 48 dims, length curriculum in phase 1, 8000 + 4000 steps, 128 codewords
Variants as stage 9: none, f32, c8, c32, c64.

Run:  python stage9b_groups.py --pilot a5
      python stage9b_groups.py --run a5_c32:0 [--smoke]
      python stage9b_groups.py --summary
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
from stage4_mixed import N_KEY, N_VAL, P_QUERY, P_WRITE, Head, query_stats

PRESETS = {"s3": dict(n_h=2, d_k=32, steps1=2000, steps2=3000, M=16, curric=False),
           "a5": dict(n_h=4, d_k=48, steps1=8000, steps2=4000, M=128, curric=True)}


class MixTask:
    def __init__(self, group, device):
        table, _, _ = s7.make_group(group)
        self.table, self.device, self.G = table.to(device), device, len(table)
        self.V = self.G + N_KEY * N_VAL + N_KEY

    def features(self):
        G = self.G
        f = torch.zeros(self.V, 3 + G + N_KEY + N_VAL)
        for g in range(G):
            f[g, 0], f[g, 3 + g] = 1, 1
        for i in range(N_KEY):
            for j in range(N_VAL):
                t = G + N_VAL * i + j
                f[t, 1], f[t, 3 + G + i], f[t, 3 + G + N_KEY + j] = 1, 1, 1
            t = G + N_KEY * N_VAL + i
            f[t, 2], f[t, 3 + G + i] = 1, 1
        return f

    def batch(self, batch, length, gen=None, init_writes=True):
        """As stage5_s3.make_batch (with key-value part). init_writes: the first 8 tokens write all 8 keys."""
        device, G = self.device, self.G
        u = torch.rand(batch, length, device=device, generator=gen)
        typ = torch.zeros(batch, length, dtype=torch.long, device=device)  # 0 group, 1 write, 2 query
        key = torch.randint(0, N_KEY, (batch, length), device=device, generator=gen)
        val = torch.randint(0, N_VAL, (batch, length), device=device, generator=gen)
        g = torch.randint(0, G, (batch, length), device=device, generator=gen)
        typ[u < P_WRITE + P_QUERY] = 2
        typ[u < P_WRITE] = 1
        if init_writes:
            n0 = min(N_KEY, length)
            typ[:, :n0] = 1
            key[:, :n0] = torch.argsort(torch.rand(batch, N_KEY, device=device, generator=gen), 1)[:, :n0]
        x = torch.where(typ == 0, g, torch.where(typ == 1, G + N_VAL * key + val, G + N_KEY * N_VAL + key))
        y_state = s5.prefix_products(torch.where(typ == 0, g, torch.zeros_like(g)), self.table)
        pos = torch.arange(length, device=device).expand(batch, length)
        y_val = torch.full_like(x, -100)
        dist = torch.full_like(x, -1)
        for i in range(N_KEY):
            last = torch.where((typ == 1) & (key == i), pos, torch.full_like(pos, -1)).cummax(1).values
            q = (typ == 2) & (key == i) & (last >= 0)
            y_val = torch.where(q, torch.gather(val, 1, last.clamp(min=0)), y_val)
            dist = torch.where(q, pos - last, dist)
        return x, y_state, y_val, dist

SNAP_K = {"f32": 32, "c8": 8, "c32": 32, "c64": 64}
ORDER = ["none", "f32", "c64", "c32", "c8"]


class OneBlockNet(nn.Module):
    def __init__(self, task, d_k=32, n_h=2, d_model=64, width=256):
        super().__init__()
        self.register_buffer("feat", task.features())
        self.emb = nn.Linear(self.feat.shape[1], d_model, bias=False)
        self.A = Head(d_model, n_h, 2.0, d_k, d_k)
        self.trunk = nn.Sequential(nn.Linear(d_k, width), nn.GELU())
        self.out = nn.Linear(width, task.G)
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


def decompose(net, task, seed=123):
    """Returns the bases E_c (control), E_j (junk), F (value side) and the spectra they were read off."""
    device = task.device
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
        xw = task.batch(4096, 8 + 33, gen)[0][:, 8:]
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
        x = task.batch(512, 48, gen)[0]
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


def init_snap(net, corr, variant, K, task, seed):
    device = task.device
    gen = torch.Generator(device=device).manual_seed(999)
    x = task.batch(8192, 32, gen)[0]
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
    Ec, Ej, F_, info = decompose(net, task)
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
def evaluate(net, corr, K, task, seed, smoke):
    net.eval()
    device, N_G = task.device, task.G
    res = {}
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if smoke else [(2048, 256, "len_a"), (8192, 64, "len_b")]:
        x, ys, yv, dist = task.batch(B, L, gen)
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


def phase1_batch(task, step, args, gen):
    """Phase 1. With the curriculum the length doubles 2 -> 32 over the first half (no forced writes below 16)."""
    L = 32 if not args.curric else min(32, 2 ** (1 + int(5 * step / max(1, args.steps1 // 2))))
    return task.batch(args.batch, L, gen, init_writes=L >= 16)


def train(group, variant, seed, args, device, pilot=False):
    task = MixTask(group, device)
    N_G = task.G
    K = SNAP_K.get(variant, 0)
    torch.manual_seed(seed)
    net = OneBlockNet(task, d_k=args.d_k, n_h=args.n_h).to(device)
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
            info = init_snap(net, corr, variant, K, task, seed)
            corr.active = True
        x, ys, yv, _ = (phase1_batch(task, step, args, gen) if step < args.steps1
                        else task.batch(args.batch, args.train_len, gen))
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
    return net, corr, log, round(time.time() - t0, 1), info, K, task


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage9b_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for grp, v in [(g, v) for g in sorted({r["group"] for r in rows}) for v in ORDER]:
        rs = sorted([r for r in rows if r["variant"] == v and r["group"] == grp], key=lambda r: r["seed"])
        if not rs:
            continue
        v = f"{grp}_{v}"
        a, b = [r["len_a"]["state_perfect"] for r in rs], [r["len_b"]["state_perfect"] for r in rs]
        s = (f"{v:8s} n={len(rs)}  state fully correct @2048: " + " ".join(f"{z:.2f}" for z in a) + "  @8192: " +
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
    with open(os.path.join(OUT, "stage9b_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="group_variant:seed, e.g. a5_c32:0")
    p.add_argument("--pilot", help="group: phase 1 only, then print the decomposition")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int)
    p.add_argument("--d-k", type=int)
    p.add_argument("--n-h", type=int)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--steps1", type=int)
    p.add_argument("--steps2", type=int)
    p.add_argument("--curric", action="store_true", default=None)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        return summary()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    group = args.pilot or args.run.split(":")[0].split("_")[0]
    for k, v in PRESETS[group].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.pilot:
        net, _, _, secs, _, _, task = train(group, "none", args.seed, args, device, pilot=True)
        net.eval()
        _, _, _, info = decompose(net, task)
        print(json.dumps(info))
        return
    name, seed = args.run.split(":")
    variant, seed = name.split("_")[1], int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    net, corr, log, secs, info, K, task = train(group, variant, seed, args, device)
    res = {"group": group, "variant": variant, "seed": seed, "K": K, "M": args.M, "d_k": args.d_k, "n_h": args.n_h,
           "steps": [args.steps1, args.steps2], "curric": args.curric, "train_seconds": secs, "train_log": log, **info}
    res.update(evaluate(net, corr, K, task, seed, args.smoke))
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        st = {"net": net.state_dict(), "corr": corr.state_dict() if corr else None, "args": vars(args)}
        if isinstance(corr, CtrlSnap):
            st.update({"Ec": corr.Ec, "Ej": corr.Ej, "F": corr.F})
        torch.save(st, os.path.join(OUT, "models", f"stage9b_{name}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage9b_{name}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    keep = {k: v for k, v in res.items() if k not in ("train_log", "erasure_spectrum", "obs_in_conserved", "obs_full",
                                                      "value_spectrum")}
    print(json.dumps(keep), flush=True)


if __name__ == "__main__":
    main()
