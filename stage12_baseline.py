"""Stage 12: how far does the model without snapping get when it is made stronger?

Same one-block model and mixed tasks as stages 9 - 11 (S3 + key-value with 3 Householder steps per token,
A5 + key-value with 4). No snapping anywhere in the new runs. Phase 1 is unchanged (length 32, batch 256);
the configurations change the model or phase 2:

  s3_h6       6 Householder steps per token (DeltaProduct with more products)
  s3_d96      memory 96 x 96 instead of 32 x 32
  s3_L512     phase 2 on length 512, batch 64      (same number of tokens per step as 128 x 256)
  s3_L2048    phase 2 on length 2048, batch 16     (same number of tokens)
  s3_L2048x4  phase 2 on length 2048, batch 64     (4 times the tokens)
  a5_h6, a5_L512, a5_L2048   the same changes for A5

Reference points, evaluated from saved models with the same code (--saved):
  s3_base / a5_base   no snapping, phase 2 on length 128 (stage 10 s3h_none, stage 9b a5_none)
  s3_snap / a5_snap   snapping every 32 tokens, new criterion (stage 10 s3h_r32, a5_r32)

Evaluation: 64 sequences of length 8192. "horizon" = first position where the state accuracy, averaged
over the batch and over a window of 64 positions, falls below 0.99 (8192 if it never does).

Run:  python stage12_baseline.py --config s3_L512 [--seeds 0 1 2]
      python stage12_baseline.py --saved
      python stage12_baseline.py --long s3_snap s3_L2048 [--device cpu]     (length 65536, from saved models)
      python stage12_baseline.py --summary
"""

import argparse
import glob
import json
import os
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import stage7_a5 as s7
import stage9b_groups as s9
import stage10_nongroup as s10
from stage1_eigen import OUT
from stage4_mixed import N_VAL, query_stats

S3 = dict(task="s3h", n_h=3, d_k=32, steps1=2000, steps2=3000, curric=False, train_len=128, batch2=256)
A5 = dict(task="a5", n_h=4, d_k=48, steps1=8000, steps2=4000, curric=True, train_len=128, batch2=256)
CONFIGS = {"s3_h6": {**S3, "n_h": 6}, "s3_d96": {**S3, "d_k": 96},
           "s3_L512": {**S3, "train_len": 512, "batch2": 64}, "s3_L2048": {**S3, "train_len": 2048, "batch2": 16},
           "s3_L2048x4": {**S3, "train_len": 2048, "batch2": 64},
           "s3_L2048b": {**S3, "train_len": 2048, "batch2": 16},  # second set of s3_L2048, trained on the CPU, models saved
           "a5_h6": {**A5, "n_h": 6}, "a5_L512": {**A5, "train_len": 512, "batch2": 64},
           "a5_L2048": {**A5, "train_len": 2048, "batch2": 16}}
SAVED = {"s3_base": ("stage10_s3h_none", "s3h"), "s3_snap": ("stage10_s3h_r32", "s3h"),
         "a5_base": ("stage9b_a5_none", "a5"), "a5_snap": ("stage10_a5_r32", "a5")}
ORDER = ["s3_base", "s3_h6", "s3_d96", "s3_L512", "s3_L2048", "s3_L2048b", "s3_L2048x4", "s3_snap", "a5_base", "a5_h6", "a5_L512", "a5_L2048", "a5_snap"]


@torch.no_grad()
def evaluate(net, corr, K, task, seed, B=64, L=8192):
    net.eval()
    gen = torch.Generator(device=task.device).manual_seed(120_000 + seed)
    x, ys, yv, dist = task.batch(B, L, gen)
    sl, vl, _ = s9.forward(net, corr, x, K)
    c = sl.argmax(-1) == ys
    win = c.float().mean(0).view(-1, 64).mean(1)  # accuracy per window of 64 positions
    below = (win < 0.99).nonzero().flatten()
    at = {str(p): round(win[p // 64 - 1].item(), 4) for p in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536) if p <= L}
    return {"state_perfect": c.all(1).float().mean().item(), "state_perfect_2048": c[:, :2048].all(1).float().mean().item(),
            "errors_per_seq": (~c).sum(1).float().mean().item(), "horizon": int(below[0]) * 64 if len(below) else L,
            "acc_window_ending_at": at, "query": query_stats(vl, yv, dist)}


def run(cfg, seed, device):
    c = SimpleNamespace(**CONFIGS[cfg], batch=256, lr=3e-3)
    task = s10.AutoTask(c.task, device)
    torch.manual_seed(seed)
    net = s9.OneBlockNet(task, d_k=c.d_k, n_h=c.n_h).to(device)
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=0.0)
    total = c.steps1 + c.steps2
    sched = s7.lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log, acc1 = time.time(), [], None
    for step in range(total):
        x, ys, yv, _ = (s9.phase1_batch(task, step, c, gen) if step < c.steps1 else task.batch(c.batch2, c.train_len, gen))
        sl, vl, _ = s9.forward(net, None, x, 0)
        ls = F.cross_entropy(sl.reshape(-1, task.G), ys.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        (ls + lv).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step in (c.steps1 - 1, total - 1):
            acc = (sl.argmax(-1) == ys).float().mean().item()
            log.append([step, round(ls.item(), 5), round(acc, 4)])
            if step == c.steps1 - 1:
                acc1 = acc
    res = {"config": cfg, "seed": seed, **CONFIGS[cfg], "train_seconds": round(time.time() - t0, 1), "phase1_acc": acc1,
           "final_train_acc": log[-1][2], "train_log": log}
    res.update(evaluate(net, None, 0, task, seed))
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    torch.save({"net": net.state_dict(), "corr": None, "args": {"d_k": c.d_k, "n_h": c.n_h, "M": 16}},
               os.path.join(OUT, "models", f"stage12_{cfg}_s{seed}.pt"))
    return res


def saved(device, cfgs=None, B=64, L=8192, tag=""):
    """Evaluate saved models: the reference points, or (with cfgs) any configuration whose models exist."""
    for cfg in cfgs or SAVED:
        prefix, name = SAVED.get(cfg, (f"stage12_{cfg}", CONFIGS.get(cfg, S3)["task"]))
        out = []
        for seed in range(5):
            path = os.path.join(OUT, "models", f"{prefix}_s{seed}.pt")
            if not os.path.exists(path):
                continue
            st = torch.load(path, map_location=device)
            a = st["args"]
            task = s10.AutoTask(name, device)
            net = s9.OneBlockNet(task, d_k=a["d_k"], n_h=a["n_h"]).to(device)
            net.load_state_dict(st["net"])
            corr, K = None, 0
            if st["corr"] is not None:
                corr = s9.CtrlSnap(net.A.d_v, net.A.d_k, a["M"]).to(device)
                corr.load_state_dict(st["corr"])
                corr.set_bases(st["Ec"], st["Ej"], st["F"])
                corr.active, K = True, 32
            res = {"config": cfg, "seed": seed, "n_h": a["n_h"], "d_k": a["d_k"], "train_len": 128, "batch2": 256,
                   "from": prefix, "length": L, **evaluate(net, corr, K, task, seed, B, L)}
            out.append(res)
            print(json.dumps({k: res[k] for k in ("config", "seed", "state_perfect", "horizon", "errors_per_seq")}), flush=True)
        with open(os.path.join(OUT, f"stage12{tag}_{cfg}.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


def summary():
    rows = {}
    for f in glob.glob(os.path.join(OUT, "stage12_*.json")):  # the length-65536 files are named stage12long_*
        with open(f, encoding="utf-8") as fh:
            rs = json.load(fh)
        if rs:
            rows[rs[0]["config"]] = rs
    lines = []
    for cfg in ORDER:
        if cfg not in rows:
            continue
        rs = rows[cfg]
        lines.append(f"{cfg:11s} n={len(rs)}  horizon: " + " ".join(f"{r['horizon']:5d}" for r in rs)
                     + "   fully correct @2048: " + " ".join(f"{r['state_perfect_2048']:.2f}" for r in rs)
                     + "  @8192: " + " ".join(f"{r['state_perfect']:.2f}" for r in rs)
                     + "   errors/seq: " + " ".join(f"{r['errors_per_seq']:.1f}" for r in rs)
                     + "   query: " + " ".join(f"{r['query']['all']:.3f}" for r in rs)
                     + ("   train s: " + " ".join(f"{r['train_seconds']:.0f}" for r in rs) if "train_seconds" in rs[0] else ""))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage12_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--saved", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--long", nargs="+", help="configurations to evaluate from saved models on 16 sequences of length 65536")
    p.add_argument("--device")
    a = p.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.summary:
        summary()
    elif a.long:
        saved(dev, a.long, B=16, L=65536, tag="long")
    elif a.saved:
        saved(dev)
    else:
        path = os.path.join(OUT, f"stage12_{a.config}.json")
        out = []
        if os.path.exists(path):  # keep the seeds already there, replace the ones run again
            with open(path, encoding="utf-8") as fh:
                out = [r for r in json.load(fh) if r["seed"] not in a.seeds]
        for s in a.seeds:
            out.append(run(a.config, s, dev))
            out.sort(key=lambda r: r["seed"])
            last = next(r for r in out if r["seed"] == s)
            print(json.dumps({k: last[k] for k in ("config", "seed", "phase1_acc", "final_train_acc", "state_perfect",
                                                   "horizon", "errors_per_seq", "train_seconds")}), flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
