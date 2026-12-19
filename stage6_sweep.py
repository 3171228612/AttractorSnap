"""Stage 6: how sparse can the correction be? Interval sweep on S3 with baselines.

Pure S3 running product (as stage 5, block A snapped with the soft Hopfield step, M = 16).
Train variants (trained on length 128, 5 seeds each):
  k1    snap after every token  (dense correction; the per-step baseline)
  k8    snap every 8 tokens
  k32   snap every 32 tokens    (seeds 0-2 are the stage-5 s3_snap runs, reused)
  k64   snap every 64 tokens
  none  no snap                 (seeds 0-2 are the stage-5 s3_none runs, reused)
  gru   a GRU (hidden 128): a standard recurrent net that is nonlinear at every step

Then every snap model is evaluated with other intervals at test time (--testk):
train K x test K in {1, 8, 32, 64, 128, 256}, length 2048.

Run:  python stage6_sweep.py --run k8:0 [--smoke]
      python stage6_sweep.py --testk k8        (after training; all seeds of one train variant)
      python stage6_sweep.py --summary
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

import stage4_mixed as s4
import stage5_s3 as s5
from stage1_eigen import OUT
from stage3_attractors import Corrector, kmeans

TRAIN_K = {"k1": 1, "k8": 8, "k32": 32, "k64": 64}
TEST_K = [1, 8, 32, 64, 128, 256]
ORDER = ["none", "k64", "k32", "k8", "k1", "gru"]
SEEDS = range(5)


@torch.no_grad()
def init_codebook_k(net, corr, kv, device, seed):
    """As stage 5, but states are collected at every multiple of K up to 32 (matters for K < 32)."""
    K = min(s4.K_SNAP, 32)
    gen = torch.Generator(device=device).manual_seed(999)
    x, _, _, _ = s5.make_batch(4096, 32, device, gen, kv)
    e = net.emb(net.feat[x])
    pa = net.A.params(e)
    SA = e.new_zeros(len(x), net.A.d_v, net.A.d_k)
    keep = []
    for i in range(32):
        SA = net.A.step(SA, pa, i)
        if (i + 1) % K == 0:
            keep.append(SA.flatten(1).clone())
    X = torch.cat(keep)
    if len(X) > 16384:
        X = X[torch.randperm(len(X), device=device, generator=gen)[:16384]]
    C = kmeans(X, corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    d2 = torch.cdist(C, C) ** 2
    med = d2[~torch.eye(len(C), dtype=torch.bool, device=device)].median()
    corr.log_beta.data.fill_(math.log(10.0 / med.item()))


s5.init_codebook = init_codebook_k


class GRUNet(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(s5.N_G, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.out = nn.Linear(hidden, s5.N_G)

    def forward(self, x):
        return self.out(self.gru(self.emb(x))[0])


def run_gru(seed, args, device):
    torch.manual_seed(seed)
    net = GRUNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.0)
    total = args.steps1 + args.steps2
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    for step in range(total):
        x, ys, _, _ = s5.make_batch(args.batch, 32 if step < args.steps1 else args.train_len, device, gen, False)
        loss = F.cross_entropy(net(x).reshape(-1, s5.N_G), ys.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    res = {"variant": "gru", "seed": seed, "train_seconds": round(time.time() - t0, 1), "final_loss": loss.item(),
           "params": sum(p.numel() for p in net.parameters())}
    net.eval()
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    with torch.no_grad():
        for L, B, tag in [((256, 256, "len_a"), (512, 64, "len_b")) if args.smoke else
                          ((2048, 256, "len_a"), (8192, 64, "len_b"))][0]:
            x, ys, _, _ = s5.make_batch(B, L, device, gen, False)
            c = net(x).argmax(-1) == ys
            res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                        "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                      for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L}}
    return res


def model_path(variant, seed):
    if variant in ("k32", "none") and seed < 3:  # reused stage-5 runs
        return os.path.join(OUT, "models", f"stage5_s3_{'snap' if variant == 'k32' else 'none'}_s{seed}.pt")
    return os.path.join(OUT, "models", f"stage6_{variant}_s{seed}.pt")


def result_path(variant, seed):
    if variant in ("k32", "none") and seed < 3:
        return os.path.join(OUT, f"stage5_s3_{'snap' if variant == 'k32' else 'none'}_s{seed}.json")
    return os.path.join(OUT, f"stage6_{variant}_s{seed}.json")


@torch.no_grad()
def test_k(variant, device, smoke):
    rows = []
    for seed in SEEDS:
        if not os.path.exists(model_path(variant, seed)):
            continue
        ck = torch.load(model_path(variant, seed), map_location=device)
        net = s5.S3Net().to(device)
        net.load_state_dict(ck["net"])
        net.eval()
        corr = Corrector("hop", 16, 16, ck["corr"]["codes"].shape[0]).to(device)
        corr.load_state_dict(ck["corr"])
        corr.active = True
        gen = torch.Generator(device=device).manual_seed(60_000 + seed)
        x, ys, _, _ = s5.make_batch(64 if smoke else 256, 256 if smoke else 2048, device, gen, False)
        for kt in TEST_K:
            s4.K_SNAP = kt
            sl, _, _, _ = s4.run(net, corr, "split", x)
            c = sl.argmax(-1) == ys
            rows.append({"train": variant, "seed": seed, "test_k": kt, "perfect": c.all(1).float().mean().item(),
                         "acc": c.float().mean().item()})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {}
    for v in ORDER:
        for seed in SEEDS:
            p = result_path(v, seed)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    res[(v, seed)] = json.load(fh)
    lines = ["TRAINED AND TESTED AT THE SAME INTERVAL (fraction of sequences with every state right)"]
    for v in ORDER:
        rs = [res[(v, s)] for s in SEEDS if (v, s) in res]
        if not rs:
            continue
        a = [r["len_a"]["state_perfect"] for r in rs]
        b = [r["len_b"]["state_perfect"] for r in rs]
        cost = "-" if v in ("none", "gru") else f"{1000 / TRAIN_K[v]:.0f}"
        s = (f"  {v:5s} n={len(rs)}  snaps per 1000 tokens {cost:>5s}   @2048: " + " ".join(f"{z:.2f}" for z in a) +
             "   @8192: " + " ".join(f"{z:.2f}" for z in b))
        if "poles" in rs[0]:
            s += ("   |3-cycle pole| " + " ".join(f"{sum(r['poles']['rot_mag']) / 2:.4f}" for r in rs) +
                  "   angle err " + " ".join(f"{max(r['poles']['rot_angle_err']):.2f}" for r in rs))
        if "purity_vs_state" in rs[0]:
            s += "   purity " + " ".join(f"{r['purity_vs_state']:.3f}" for r in rs)
        lines.append(s)
    tk = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage6_testk_*.json"))):
        with open(f, encoding="utf-8") as fh:
            tk += json.load(fh)
    if tk:
        lines.append("\nTRAIN INTERVAL x TEST INTERVAL, length 2048: seeds fully correct (perfect >= 0.99) / mean perfect")
        lines.append("  train\\test " + "".join(f"{k:>12d}" for k in TEST_K))
        for v in ["k1", "k8", "k32", "k64"]:
            cells = []
            for k in TEST_K:
                z = [r["perfect"] for r in tk if r["train"] == v and r["test_k"] == k]
                cells.append(f"{sum(p >= 0.99 for p in z)}/{len(z)} {sum(z) / max(1, len(z)):.2f}" if z else "-")
            lines.append(f"  {v:10s} " + "".join(f"{c:>12s}" for c in cells))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage6_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    xs = {"none": 0, "k64": 1, "k32": 2, "k8": 3, "k1": 4, "gru": 5}
    lab = ["no snap", "every 64", "every 32", "every 8", "every token", "GRU"]
    for (v, seed), r in res.items():
        axes[0].scatter(xs[v] - 0.12, r["len_a"]["state_perfect"], color="C0", s=22)
        axes[0].scatter(xs[v] + 0.12, r["len_b"]["state_perfect"], color="C3", s=22)
    axes[0].scatter([], [], color="C0", label="length 2048")
    axes[0].scatter([], [], color="C3", label="length 8192")
    axes[0].set_xticks(range(6), lab)
    axes[0].set_ylabel("fraction of sequences with every state right")
    axes[0].set_title("S3, trained on length 128: same interval at train and test (one dot per seed)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for v in ["k1", "k8", "k32", "k64"]:
        ys_ = [[r["perfect"] for r in tk if r["train"] == v and r["test_k"] == k] for k in TEST_K]
        if any(ys_):
            axes[1].plot(TEST_K, [sum(z) / max(1, len(z)) for z in ys_], "-o", label=f"trained with every {TRAIN_K[v]}")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("snap interval used at test time (tokens)")
    axes[1].set_ylabel("fraction fully correct, length 2048 (mean over seeds)")
    axes[1].set_title("Changing the interval after training")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage6_sweep.png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="variant:seed, e.g. k8:0")
    p.add_argument("--testk", help="train variant whose saved models get the test-interval sweep")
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
    tag = "_smoke" if args.smoke else ""
    if args.testk:
        rows = test_k(args.testk, device, args.smoke)
        with open(os.path.join(OUT, f"stage6_testk_{args.testk}{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
        return
    variant, seed = args.run.split(":")
    seed = int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    if variant == "gru":
        res = run_gru(seed, args, device)
    else:
        s4.K_SNAP = TRAIN_K.get(variant, 32)
        net, corr, log, secs = s5.train("s3_none" if variant == "none" else "s3_snap", seed, args, device)
        res = {"variant": variant, "seed": seed, "K": s4.K_SNAP, "M": args.M, "train_seconds": secs, "train_log": log}
        res.update(s5.evaluate(net, corr, False, device, seed, args.smoke))
        if not args.smoke:
            torch.save({"net": net.state_dict(), "corr": corr.state_dict() if corr else None},
                       os.path.join(OUT, "models", f"stage6_{variant}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage6_{variant}_s{seed}{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log", "code_state_counts")})[:600], flush=True)


if __name__ == "__main__":
    main()
