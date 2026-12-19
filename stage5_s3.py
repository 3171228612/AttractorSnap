"""Stage 5: does sparse snapping survive a non-commutative group (S3)?

State task: every group token is one of the 6 permutations of 3 objects; the model must output the
running product at every step (6 classes). S3 needs rotations (the two 3-cycles) AND reflections
(the three swaps) that fit together exactly, so a linear memory has more ways to drift than in mod 3.

Same two-block memory and soft snap (every 32 tokens, M = 16 learned codewords, block A only)
as stage 4. Variants:
  s3_none    S3 only, no snap             s3_snap    S3 only, snap block A
  s3kv_none  S3 + key-value, no snap      s3kv_snap  S3 + key-value, snap block A
(key-value part exactly as stage 4: write p = 0.06, query p = 0.06, 8 keys, 8 values)

Training: --steps1 steps on length 32 without snapping, k-means codebook init, --steps2 steps on
length 128 with snapping. Evaluation on length 2048 and 8192.

Run:  python stage5_s3.py --run s3_snap:0 [--smoke]
      python stage5_s3.py --pilot           (phase 1 only: can the linear memory learn S3 at all?)
      python stage5_s3.py --summary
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
from stage4_mixed import DIST, N_KEY, N_VAL, P_QUERY, P_WRITE, Head, query_stats, run

PERMS = list(itertools.permutations(range(3)))  # 0 id, 1/2/5 swaps, 3/4 three-cycles
N_G = len(PERMS)
ROT, REFL = [3, 4], [1, 2, 5]
TABLE = torch.tensor([[PERMS.index(tuple(PERMS[b][PERMS[a][i]] for i in range(3))) for b in range(N_G)]
                      for a in range(N_G)])  # TABLE[a, b] = a then b
V = N_G + N_KEY * N_VAL + N_KEY
VARIANTS = {"s3_none": (False, False), "s3_snap": (False, True),
            "s3kv_none": (True, False), "s3kv_snap": (True, True)}  # (key-value?, snap?)
PERTURB = [0.35, 0.45, 0.55]


def token_features():
    f = torch.zeros(V, 3 + N_G + N_KEY + N_VAL)
    for g in range(N_G):
        f[g, 0], f[g, 3 + g] = 1, 1
    for i in range(N_KEY):
        for j in range(N_VAL):
            t = N_G + N_VAL * i + j
            f[t, 1], f[t, 3 + N_G + i], f[t, 3 + N_G + N_KEY + j] = 1, 1, 1
        t = N_G + N_KEY * N_VAL + i
        f[t, 2], f[t, 3 + N_G + i] = 1, 1
    return f


def prefix_products(g, table):
    """Running product g_1 g_2 ... g_t by parallel prefix (the table lookup is associative)."""
    p, s = g.clone(), 1
    while s < p.shape[1]:
        p[:, s:] = table[p[:, :-s], p[:, s:]]
        s *= 2
    return p


def make_batch(batch, length, device, gen, kv):
    u = torch.rand(batch, length, device=device, generator=gen)
    typ = torch.zeros(batch, length, dtype=torch.long, device=device)  # 0 group, 1 write, 2 query
    key = torch.randint(0, N_KEY, (batch, length), device=device, generator=gen)
    val = torch.randint(0, N_VAL, (batch, length), device=device, generator=gen)
    g = torch.randint(0, N_G, (batch, length), device=device, generator=gen)
    if kv:
        typ[u < P_WRITE + P_QUERY] = 2
        typ[u < P_WRITE] = 1
        n0 = min(N_KEY, length)
        typ[:, :n0] = 1
        key[:, :n0] = torch.argsort(torch.rand(batch, N_KEY, device=device, generator=gen), 1)[:, :n0]
    x = torch.where(typ == 0, g, torch.where(typ == 1, N_G + N_VAL * key + val, N_G + N_KEY * N_VAL + key))
    y_state = prefix_products(torch.where(typ == 0, g, torch.zeros_like(g)), TABLE.to(device))
    pos = torch.arange(length, device=device).expand(batch, length)
    y_val = torch.full_like(x, -100)
    dist = torch.full_like(x, -1)
    for i in range(N_KEY):
        last = torch.where((typ == 1) & (key == i), pos, torch.full_like(pos, -1)).cummax(1).values
        q = (typ == 2) & (key == i) & (last >= 0)
        y_val = torch.where(q, torch.gather(val, 1, last.clamp(min=0)), y_val)
        dist = torch.where(q, pos - last, dist)
    return x, y_state, y_val, dist


class S3Net(nn.Module):
    """Same layout as stage 4's MixedNet; count_out now has 6 classes."""

    def __init__(self, d_model=64):
        super().__init__()
        self.register_buffer("feat", token_features())
        self.emb = nn.Linear(self.feat.shape[1], d_model, bias=False)
        self.A = Head(d_model, 2, 2.0)
        self.B = Head(d_model, 1, 1.0)
        self.trunk = nn.Sequential(nn.Linear(32, 128), nn.GELU())
        self.count_out = nn.Linear(128, N_G)
        self.val_out = nn.Linear(128, N_VAL)

    @torch.no_grad()
    def transitions(self):
        """Eigenvalues of block A's transition for each group token."""
        out = {}
        eye = torch.eye(self.A.d_k, device=self.feat.device)
        for g in range(N_G):
            k, _, beta, _ = self.A.params(self.emb(self.feat[g])[None, None])
            A = eye.clone()
            for h in range(self.A.n_h):
                A = A @ (eye - beta[0, 0, h] * torch.outer(k[0, 0, h], k[0, 0, h]))
            out[g] = torch.linalg.eigvals(A.double().cpu()).tolist()
        rot = [max(out[g], key=lambda z: abs(z.imag)) for g in ROT]
        refl = [min(out[g], key=lambda z: z.real) for g in REFL]
        return {"rot_angle_err": [abs(math.degrees(math.atan2(abs(z.imag), z.real)) - 120.0) for z in rot],
                "rot_mag": [abs(z) for z in rot],
                "refl_eig": [z.real for z in refl],
                "id_dev": max(abs(z - 1) for z in out[0])}


@torch.no_grad()
def init_codebook(net, corr, kv, device, seed):
    gen = torch.Generator(device=device).manual_seed(999)
    x, _, _, _ = make_batch(4096, 32, device, gen, kv)
    e = net.emb(net.feat[x])
    pa = net.A.params(e)
    SA = e.new_zeros(len(x), net.A.d_v, net.A.d_k)
    for i in range(32):
        SA = net.A.step(SA, pa, i)
    C = kmeans(SA.flatten(1), corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    d2 = torch.cdist(C, C) ** 2
    med = d2[~torch.eye(len(C), dtype=torch.bool, device=device)].median()
    corr.log_beta.data.fill_(math.log(10.0 / med.item()))


@torch.no_grad()
def evaluate(net, corr, kv, device, seed, smoke):
    net.eval()
    res = {}
    L1, L2 = (256, 512) if smoke else (2048, 8192)
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for L, B, tag in [(L1, 256, "len_a"), (L2, 64, "len_b")]:
        x, ys, yv, dist = make_batch(B, L, device, gen, kv)
        sl, vl, codes, _ = run(net, corr, "split", x, collect=(tag == "len_a"))
        c = sl.argmax(-1) == ys
        res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                    "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                  for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L}}
        if kv:
            res[tag]["query"] = query_stats(vl, yv, dist)
        if codes:
            cnt = torch.zeros(corr.codes.shape[0], N_G, device=device)
            for i, j in codes:
                cnt.index_put_((j, ys[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            res["codes_used"] = int((cnt.sum(1) > 0.01 * cnt.sum()).sum())
            res["purity_vs_state"] = (cnt.max(1).values.sum() / cnt.sum()).item()
            res["code_state_counts"] = cnt.long().tolist()
    x, ys, _, _ = make_batch(1024, 512, device, gen, kv)
    sl0, _, _, SA = run(net, corr, "split", x, grab=39)
    s40 = ys[:, 39]
    mu = torch.stack([SA[s40 == c].mean(0) for c in range(N_G)])
    c0 = sl0.argmax(-1) == ys
    res["perturb"] = {"clean": {"65-128": c0[:, 64:128].float().mean().item(),
                                "129-512": c0[:, 128:].float().mean().item()}}
    for r in PERTURB:
        sl, _, _, _ = run(net, corr, "split", x, perturb=(39, r * (mu[(s40 + 1) % N_G] - mu[s40])))
        c = sl.argmax(-1) == ys
        res["perturb"][str(r)] = {"65-128": c[:, 64:128].float().mean().item(),
                                  "129-512": c[:, 128:].float().mean().item()}
    res["poles"] = net.transitions()
    return res


def train(variant, seed, args, device, pilot=False):
    kv, snap = VARIANTS[variant]
    torch.manual_seed(seed)
    net = S3Net().to(device)
    corr = Corrector("hop", net.A.d_v, net.A.d_k, args.M).to(device) if snap else None
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    total = args.steps1 + args.steps2
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(args.steps1 if pilot else total):
        if step == args.steps1 and corr is not None:
            init_codebook(net, corr, kv, device, seed)
            corr.active = True
        length = 32 if step < args.steps1 else args.train_len
        x, ys, yv, _ = make_batch(args.batch, length, device, gen, kv)
        sl, vl, _, _ = run(net, corr, "split", x)
        ls = F.cross_entropy(sl.reshape(-1, N_G), ys.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100) if kv else ls.new_zeros(())
        opt.zero_grad(set_to_none=True)
        (ls + lv).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            log.append([step, round(ls.item(), 5), round(lv.item(), 5)])
            if pilot:
                acc = (sl.argmax(-1) == ys).float().mean().item()
                print(f"step {step}: state CE {ls.item():.4f} acc {acc:.3f}  value CE {lv.item():.4f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    return net, corr, log, round(time.time() - t0, 1)


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage5_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        lines.append(f"== {v}  (n={len(rs)})")
        for r in rs:
            a, b, p = r["len_a"], r["len_b"], r["poles"]
            s = (f"  seed {r['seed']}: STATE acc " + ", ".join(f"{k}:{x:.3f}" for k, x in a["state_acc"].items()) +
                 f"  perfect@{a['length']} {a['state_perfect']:.2f}  perfect@{b['length']} {b['state_perfect']:.2f}")
            if "query" in a:
                s += (f"\n          QUERY @{a['length']} " + ", ".join(f"{k}:{x:.3f}" for k, x in a["query"].items()) +
                      f"\n          QUERY @{b['length']} " + ", ".join(f"{k}:{x:.3f}" for k, x in b["query"].items()))
            s += ("\n          poles: 3-cycle angle err " + "/".join(f"{x:.2f}" for x in p["rot_angle_err"]) +
                  " deg, |pole| " + "/".join(f"{x:.4f}" for x in p["rot_mag"]) +
                  "; swap eigenvalue " + "/".join(f"{x:.4f}" for x in p["refl_eig"]) +
                  f"; identity deviation {p['id_dev']:.4f}")
            if "purity_vs_state" in r:
                s += f"\n          codes used {r['codes_used']}  purity vs state {r['purity_vs_state']:.3f}"
            s += "\n          perturb -> state acc 65-128 / 129-512: " + ", ".join(
                f"{k}:{q['65-128']:.2f}/{q['129-512']:.2f}" for k, q in r["perturb"].items())
            lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage5_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    names = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for xi, v in enumerate(names):
        for r in [r for r in rows if r["variant"] == v]:
            axes[0].scatter(xi - 0.1, r["len_a"]["state_perfect"], color="C0", s=25)
            axes[0].scatter(xi + 0.1, r["len_b"]["state_perfect"], color="C3", s=25)
    axes[0].scatter([], [], color="C0", label="length 2048")
    axes[0].scatter([], [], color="C3", label="length 8192")
    axes[0].set_xticks(range(len(names)), names)
    axes[0].set_ylabel("fraction of sequences with every state right")
    axes[0].set_title("S3 running product (trained on length 128), one dot per seed")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for v in names:
        rs = [r for r in rows if r["variant"] == v and "query" in r["len_b"]]
        if not rs:
            continue
        ks = [k for k in rs[0]["len_b"]["query"] if k != "all"]
        axes[1].plot(range(len(ks)), [sum(r["len_b"]["query"].get(k, float("nan")) for r in rs) / len(rs)
                                      for k in ks], "-o", label=v)
        axes[1].set_xticks(range(len(ks)), ks)
    axes[1].axhline(1 / N_VAL, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("tokens since the key was last written")
    axes[1].set_ylabel("query accuracy, length 8192 (mean over seeds)")
    axes[1].set_title("Content memory next to the S3 state")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage5_s3.png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="variant:seed, e.g. s3_snap:0")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--steps1", type=int, default=1000)
    p.add_argument("--steps2", type=int, default=2000)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary()
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.pilot:
        net, _, _, _ = train("s3_none", 0, args, device, pilot=True)
        print(json.dumps(net.transitions()))
        return
    variant, seed = args.run.split(":")
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    net, corr, log, secs = train(variant, int(seed), args, device)
    res = {"variant": variant, "seed": int(seed), "M": args.M, "steps": [args.steps1, args.steps2],
           "train_seconds": secs, "train_log": log}
    res.update(evaluate(net, corr, VARIANTS[variant][0], device, int(seed), args.smoke))
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({"net": net.state_dict(), "corr": corr.state_dict() if corr else None},
                   os.path.join(OUT, "models", f"stage5_{variant}_s{seed}.pt"))
    name = f"stage5_{variant}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log", "code_state_counts")}), flush=True)


if __name__ == "__main__":
    main()
