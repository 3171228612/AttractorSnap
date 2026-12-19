"""Stage 4 (direction C): can a discrete control state live next to continuous content memory?

Mixed task. Each sequence starts by writing all 8 keys, then every token is
  bit 0 / bit 1        (p = 0.88)  -> the count of 1-bits mod 3 must be output at every step
  write(key i, val j)  (p = 0.06)  -> key i now holds value j (overwrites)
  query(key i)         (p = 0.06)  -> output the value key i holds now
Count = a finite-state quantity (needs exact rotation; drifts in a linear memory).
Key-value content = continuous memory that must not be quantised.

Model: two delta-rule memory blocks read side by side.
  A ("control")  2 Householder steps, beta in (0,2): can rotate
  B ("content")  1 step, beta in (0,1): plain DeltaNet, cannot rotate   (variant split_sym: same as A)
Every 32 tokens a soft Hopfield-style snap (stage 3's hop32, M = 8 learned codewords) is applied to
  none       nothing
  full       the whole memory [A, B]
  split      block A only
  split_sym  block A only, but B could also rotate (does the count go to the snapped block by itself?)

Training as stage 3: 1000 steps on length 32 without snapping, k-means codebook init,
2000 steps on length 128 with snapping. Evaluation on length 2048 and 8192: count accuracy,
query accuracy by distance since the key was last written, codeword purity, and a
perturbation test: after token 40, block A is pushed a fraction r of the way from the mean
state of the true count towards the mean state of the next count (r < 0.5 should be pulled back).

Run:  python stage4_mixed.py --run split:0 [--smoke]
      python stage4_mixed.py --summary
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

from stage1_eigen import OUT
from stage3_attractors import Corrector, kmeans

N_KEY, N_VAL = 8, 8
V = 2 + N_KEY * N_VAL + N_KEY
P_WRITE, P_QUERY = 0.06, 0.06
K_SNAP = 32
VARIANTS = ["none", "full", "split", "split_sym"]
PERTURB = [0.2, 0.35, 0.45, 0.55, 0.7]
DIST = [(1, 32), (33, 128), (129, 512), (513, 10 ** 9)]


def token_features():
    f = torch.zeros(V, 3 + 2 + N_KEY + N_VAL)
    for b in range(2):
        f[b, 0], f[b, 3 + b] = 1, 1
    for i in range(N_KEY):
        for j in range(N_VAL):
            t = 2 + N_VAL * i + j
            f[t, 1], f[t, 5 + i], f[t, 5 + N_KEY + j] = 1, 1, 1
        t = 2 + N_KEY * N_VAL + i
        f[t, 2], f[t, 5 + i] = 1, 1
    return f


def make_batch(batch, length, device, gen):
    u = torch.rand(batch, length, device=device, generator=gen)
    typ = torch.zeros(batch, length, dtype=torch.long, device=device)  # 0 bit, 1 write, 2 query
    typ[u < P_WRITE + P_QUERY] = 2
    typ[u < P_WRITE] = 1
    key = torch.randint(0, N_KEY, (batch, length), device=device, generator=gen)
    val = torch.randint(0, N_VAL, (batch, length), device=device, generator=gen)
    bit = torch.randint(0, 2, (batch, length), device=device, generator=gen)
    n0 = min(N_KEY, length)
    typ[:, :n0] = 1
    key[:, :n0] = torch.argsort(torch.rand(batch, N_KEY, device=device, generator=gen), 1)[:, :n0]
    x = torch.where(typ == 0, bit, torch.where(typ == 1, 2 + N_VAL * key + val, 2 + N_KEY * N_VAL + key))
    y_count = torch.cumsum((typ == 0) & (bit == 1), 1) % 3
    pos = torch.arange(length, device=device).expand(batch, length)
    y_val = torch.full_like(x, -100)
    dist = torch.full_like(x, -1)
    for i in range(N_KEY):
        last = torch.where((typ == 1) & (key == i), pos, torch.full_like(pos, -1)).cummax(1).values
        q = (typ == 2) & (key == i) & (last >= 0)
        y_val = torch.where(q, torch.gather(val, 1, last.clamp(min=0)), y_val)
        dist = torch.where(q, pos - last, dist)
    return x, y_count, y_val, dist


class Head(nn.Module):
    def __init__(self, d_model, n_h, beta_max, d_k=16, d_v=16):
        super().__init__()
        self.n_h, self.d_k, self.d_v, self.beta_max = n_h, d_k, d_v, beta_max
        self.Wk = nn.Linear(d_model, n_h * d_k, bias=False)
        self.Wv = nn.Linear(d_model, n_h * d_v, bias=False)
        self.Wb = nn.Linear(d_model, n_h)
        self.Wq = nn.Linear(d_model, d_k, bias=False)

    def params(self, e):
        b, t, _ = e.shape
        k = F.normalize(self.Wk(e).view(b, t, self.n_h, self.d_k), dim=-1)
        v = self.Wv(e).view(b, t, self.n_h, self.d_v)
        beta = self.beta_max * torch.sigmoid(self.Wb(e))
        q = F.normalize(self.Wq(e), dim=-1)
        return k, v, beta, q

    def step(self, S, p, i):
        k, v, beta, _ = p
        for h in range(self.n_h):
            kt, vt = k[:, i, h], v[:, i, h]
            Sk = torch.einsum("bvk,bk->bv", S, kt)
            S = S - beta[:, i, h, None, None] * torch.einsum("bv,bk->bvk", Sk - vt, kt)
        return S

    @torch.no_grad()
    def bit1_pole(self, e1):
        k, _, beta, _ = self.params(e1[None, None])
        A = torch.eye(self.d_k, device=e1.device)
        for h in range(self.n_h):
            A = A @ (torch.eye(self.d_k, device=e1.device) - beta[0, 0, h] * torch.outer(k[0, 0, h], k[0, 0, h]))
        z = max(torch.linalg.eigvals(A.double().cpu()).tolist(), key=lambda z: abs(z.imag))
        return abs(math.degrees(math.atan2(abs(z.imag), z.real)) - 120.0), abs(z)


class MixedNet(nn.Module):
    def __init__(self, sym, d_model=64):
        super().__init__()
        self.register_buffer("feat", token_features())
        self.emb = nn.Linear(self.feat.shape[1], d_model, bias=False)
        self.A = Head(d_model, 2, 2.0)
        self.B = Head(d_model, 2, 2.0) if sym else Head(d_model, 1, 1.0)
        self.trunk = nn.Sequential(nn.Linear(32, 128), nn.GELU())
        self.count_out = nn.Linear(128, 3)
        self.val_out = nn.Linear(128, N_VAL)


def run(net, corr, mode, x, perturb=None, grab=None, collect=False):
    """perturb = (after_token_index, delta added to block A); grab = token index whose A state is returned."""
    e = net.emb(net.feat[x])
    pa, pb = net.A.params(e), net.B.params(e)
    b, t = x.shape
    SA = e.new_zeros(b, net.A.d_v, net.A.d_k)
    SB = e.new_zeros(b, net.B.d_v, net.B.d_k)
    outs, codes, grabbed = [], [], None
    use = corr is not None and corr.active
    for i in range(t):
        SA, SB = net.A.step(SA, pa, i), net.B.step(SB, pb, i)
        outs.append(torch.cat([torch.einsum("bvk,bk->bv", SA, pa[3][:, i]),
                               torch.einsum("bvk,bk->bv", SB, pb[3][:, i])], -1))
        if grab is not None and i == grab:
            grabbed = SA.clone()
        if perturb is not None and i == perturb[0]:
            SA = SA + perturb[1]
        if use and (i + 1) % K_SNAP == 0 and i + 1 < t:
            if mode == "full":
                S, _, j = corr(torch.cat([SA, SB], -1))
                SA, SB = S[..., :net.A.d_k], S[..., net.A.d_k:]
            else:
                SA, _, j = corr(SA)
            if collect:
                codes.append((i, j))
    h = net.trunk(torch.stack(outs, 1))
    return net.count_out(h), net.val_out(h), codes, grabbed


@torch.no_grad()
def init_codebook(net, corr, mode, device, seed):
    gen = torch.Generator(device=device).manual_seed(999)
    x, _, _, _ = make_batch(2048, 32, device, gen)
    e = net.emb(net.feat[x])
    pa, pb = net.A.params(e), net.B.params(e)
    SA = e.new_zeros(len(x), net.A.d_v, net.A.d_k)
    SB = e.new_zeros(len(x), net.B.d_v, net.B.d_k)
    for i in range(32):
        SA, SB = net.A.step(SA, pa, i), net.B.step(SB, pb, i)
    X = (torch.cat([SA, SB], -1) if mode == "full" else SA).flatten(1)
    C = kmeans(X, corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    d2 = torch.cdist(C, C) ** 2
    med = d2[~torch.eye(len(C), dtype=torch.bool, device=device)].median()
    corr.log_beta.data.fill_(math.log(10.0 / med.item()))


def query_stats(vlogits, y_val, dist):
    m = y_val >= 0
    ok = (vlogits.argmax(-1) == y_val) & m
    out = {"all": (ok.sum() / m.sum()).item()}
    for a, b in DIST:
        mm = m & (dist >= a) & (dist <= b)
        if mm.sum() > 0:
            out[f"d{a}-{b if b < 10 ** 9 else 'inf'}"] = (ok & mm).sum().item() / mm.sum().item()
    return out


@torch.no_grad()
def evaluate(net, corr, mode, device, seed, smoke):
    net.eval()
    res = {}
    L1, L2 = (256, 512) if smoke else (2048, 8192)
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for L, B, tag in [(L1, 256, "len_a"), (L2, 64, "len_b")]:
        x, yc, yv, dist = make_batch(B, L, device, gen)
        cl, vl, codes, _ = run(net, corr, mode, x, collect=(tag == "len_a"))
        c = cl.argmax(-1) == yc
        res[tag] = {"length": L, "count_perfect": c.all(1).float().mean().item(),
                    "count_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                  for a, b in [(0, 128), (128, 512), (512, L)] if b <= L},
                    "query": query_stats(vl, yv, dist)}
        if codes:
            M = corr.codes.shape[0]
            cnt = torch.zeros(M, 3, device=device)
            for i, j in codes:
                cnt.index_put_((j, yc[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            res["codes_used"] = int((cnt.sum(1) > 0.01 * cnt.sum()).sum())
            res["purity_vs_count"] = (cnt.max(1).values.sum() / cnt.sum()).item()
    # perturbation of block A towards the next count's mean state
    x, yc, yv, dist = make_batch(512, 128, device, gen)
    _, _, _, SA = run(net, corr, mode, x, grab=39)
    c40 = yc[:, 39]
    mu = torch.stack([SA[c40 == c].mean(0) for c in range(3)])
    res["perturb"] = {}
    for r in PERTURB:
        delta = r * (mu[(c40 + 1) % 3] - mu[c40])
        cl, vl, _, _ = run(net, corr, mode, x, perturb=(39, delta))
        c = cl.argmax(-1) == yc
        res["perturb"][str(r)] = {"41-64": c[:, 40:64].float().mean().item(),
                                  "65-128": c[:, 64:128].float().mean().item(),
                                  "query": query_stats(vl, yv, dist)["all"]}
    e1 = net.emb(net.feat[1])
    res["A_angle_err"], res["A_pole_mag"] = net.A.bit1_pole(e1)
    if net.B.n_h == 2:
        res["B_angle_err"], res["B_pole_mag"] = net.B.bit1_pole(e1)
    return res


def train_eval(variant, seed, args, device):
    mode = variant
    torch.manual_seed(seed)
    net = MixedNet(sym=(variant == "split_sym")).to(device)
    corr = None
    if variant != "none":
        dk = net.A.d_k + (net.B.d_k if variant == "full" else 0)
        corr = Corrector("hop", net.A.d_v, dk, args.M).to(device)
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    total = args.steps1 + args.steps2
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(total):
        if step == args.steps1 and corr is not None:
            init_codebook(net, corr, mode, device, seed)
            corr.active = True
        length = 32 if step < args.steps1 else args.train_len
        x, yc, yv, _ = make_batch(args.batch, length, device, gen)
        cl, vl, _, _ = run(net, corr, mode, x)
        lc = F.cross_entropy(cl.reshape(-1, 3), yc.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100)
        loss = lc + lv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            log.append([step, round(lc.item(), 5), round(lv.item(), 5)])
    res = {"variant": variant, "seed": seed, "train_seconds": round(time.time() - t0, 1), "train_log": log}
    res.update(evaluate(net, corr, mode, device, seed, args.smoke))
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({"net": net.state_dict(), "corr": corr.state_dict() if corr else None},
                   os.path.join(OUT, "models", f"stage4_{variant}_s{seed}.pt"))
    return res


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage4_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        lines.append(f"== {v}  (n={len(rs)})")
        for r in rs:
            a, b = r["len_a"], r["len_b"]
            s = (f"  seed {r['seed']}: COUNT acc {a['count_acc']}  perfect@{a['length']} {a['count_perfect']:.2f}  "
                 f"perfect@{b['length']} {b['count_perfect']:.2f}\n"
                 f"          QUERY @{a['length']} " + ", ".join(f"{k}:{x:.3f}" for k, x in a["query"].items()) +
                 f"\n          QUERY @{b['length']} " + ", ".join(f"{k}:{x:.3f}" for k, x in b["query"].items()) +
                 f"\n          block A angle err {r['A_angle_err']:.2f} deg |pole| {r['A_pole_mag']:.4f}")
            if "B_angle_err" in r:
                s += f"   block B angle err {r['B_angle_err']:.2f} deg |pole| {r['B_pole_mag']:.4f}"
            if "purity_vs_count" in r:
                s += f"   codes used {r['codes_used']} purity vs count {r['purity_vs_count']:.3f}"
            s += "\n          perturb r -> count acc 41-64 / 65-128: " + ", ".join(
                f"{k}:{p['41-64']:.2f}/{p['65-128']:.2f}" for k, p in r["perturb"].items())
            lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage4_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    names = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for xi, v in enumerate(names):
        for r in [r for r in rows if r["variant"] == v]:
            axes[0].scatter(xi, r["len_b"]["count_perfect"], color="C0", s=25)
    axes[0].set_xticks(range(len(names)), names)
    axes[0].set_ylabel("fraction of sequences with every count right")
    axes[0].set_title("Count, length 8192 (trained on 128), one dot per seed")
    axes[0].grid(alpha=0.3)
    for v in names:
        rs = [r for r in rows if r["variant"] == v]
        ks = [k for k in rs[0]["len_a"]["query"] if k != "all"]
        axes[1].plot(range(len(ks)), [sum(r["len_a"]["query"].get(k, float("nan")) for r in rs) / len(rs)
                                      for k in ks], "-o", label=v)
        axes[1].set_xticks(range(len(ks)), ks)
        axes[2].plot(PERTURB, [sum(r["perturb"][str(p)]["65-128"] for r in rs) / len(rs) for p in PERTURB],
                     "-o", label=v)
    axes[1].axhline(1 / N_VAL, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("tokens since the key was last written")
    axes[1].set_ylabel("query accuracy, length 2048 (mean over seeds)")
    axes[1].set_title("Content memory")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[2].axvline(0.5, color="gray", ls=":", lw=1)
    axes[2].set_xlabel("push r towards the next count's state (after token 40)")
    axes[2].set_ylabel("count accuracy on tokens 65-128")
    axes[2].set_title("Is the control state pulled back?")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage4_mixed.png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="variant:seed, e.g. split:0")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int, default=8)
    p.add_argument("--steps1", type=int, default=1000)
    p.add_argument("--steps2", type=int, default=2000)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary()
        return
    variant, seed = args.run.split(":")
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = train_eval(variant, int(seed), args, device)
    name = f"stage4_{variant}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "train_log"}), flush=True)


if __name__ == "__main__":
    main()
