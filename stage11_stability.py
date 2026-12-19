"""Stage 11: why do some seeds not learn the mixed S3 task of stage 9 (one block, 2 Householder steps)?

Phase 1 only (length 32, as stages 9 / 10), 10 seeds per configuration, one process per configuration.
The learning-rate schedule is the one of the full run (warm-up and cosine over steps1 + 3000 steps),
stopped after steps1, so that "base" repeats the first 2000 steps of stage 9 exactly.

Configurations:
  base    2 steps per token, 2000 steps, lr 3e-3, warm-up 250 steps
  h3, h4  3 / 4 Householder steps per token
  curric  length doubles 2 -> 32 over the first half
  warm    warm-up 1000 steps
  lr1     lr 1e-3
  long    6000 steps

For every run: accuracy curve, accuracy on a fresh batch by position, which states are confused,
beta of the group tokens, the stage 10 decomposition, and the spread of the six state means.

Run:  python stage11_stability.py --config base [--seeds 0 1 2]
      python stage11_stability.py --summary
"""

import argparse
import glob
import json
import math
import os
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import stage9b_groups as s9
import stage10_nongroup as s10
from stage1_eigen import OUT
from stage4_mixed import N_VAL

BASE = dict(task="s3", n_h=2, d_k=32, steps1=2000, lr=3e-3, warm=None, curric=False)
CONFIGS = {"base": {}, "h3": dict(n_h=3), "h4": dict(n_h=4), "curric": dict(curric=True), "warm": dict(warm=1000),
           "lr1": dict(lr=1e-3), "long": dict(steps1=6000)}


def run(cfg, seed, device):
    c = SimpleNamespace(**{**BASE, **CONFIGS[cfg]}, batch=256)
    task = s10.AutoTask(c.task, device)
    torch.manual_seed(seed)
    net = s9.OneBlockNet(task, d_k=c.d_k, n_h=c.n_h).to(device)
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=0.0)
    total = c.steps1 + 3000
    warm = c.warm or max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, curve = time.time(), []
    for step in range(c.steps1):
        x, ys, yv, _ = s9.phase1_batch(task, step, c, gen)
        sl, vl, _ = s9.forward(net, None, x, 0)
        ls = F.cross_entropy(sl.reshape(-1, task.G), ys.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        (ls + lv).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == c.steps1 - 1:
            curve.append([step, round((sl.argmax(-1) == ys).float().mean().item(), 4)])
    net.eval()
    res = {"config": cfg, "seed": seed, "seconds": round(time.time() - t0, 1), "curve": curve}
    with torch.no_grad():
        g2 = torch.Generator(device=device).manual_seed(90_000 + seed)
        x, ys, yv, _ = task.batch(4096, 32, g2)
        sl, vl, _ = s9.forward(net, None, x, 0)
        pred = sl.argmax(-1)
        ok = pred == ys
        res["acc"] = ok.float().mean().item()
        res["acc_by_position"] = {f"{a + 1}-{b}": round(ok[:, a:b].float().mean().item(), 4) for a, b in [(0, 8), (8, 16), (16, 32)]}
        res["query_acc"] = (((vl.argmax(-1) == yv) & (yv >= 0)).sum() / (yv >= 0).sum()).item()
        conf = torch.zeros(task.G, task.G, device=device)
        conf.index_put_((ys[:, 16:].flatten(), pred[:, 16:].flatten()), torch.ones(ys[:, 16:].numel(), device=device), accumulate=True)
        conf = conf / conf.sum(1, keepdim=True)
        res["confusion"] = [[round(z, 3) for z in row] for row in conf.tolist()]
        k, v, beta, q = net.token_params()
        res["beta_group"] = [[round(z, 3) for z in row] for row in beta[:task.G].tolist()]
        # the six state means of the whole memory after token 32, and how spread they are
        keep, _ = s9.states_seq(net, x, 32)
        S = keep[0].flatten(1)
        means = torch.stack([S[ys[:, -1] == g].mean(0) for g in range(task.G)])
        within = torch.stack([(S[ys[:, -1] == g] - means[g]).norm(dim=1).mean() for g in range(task.G)]).mean().item()
        d = torch.cdist(means, means)
        res["state_mean_dist"] = [[round(z, 2) for z in row] for row in d.tolist()]
        res["within_state_spread"] = round(within, 2)
        res["state_mean_singular"] = [round(z, 2) for z in torch.linalg.svdvals(means - means.mean(0)).tolist()]
    try:
        Ec, _, _, info = s10.decompose_rot(net, task)
        res["ranks"], res["move_spectrum"] = info["ranks"], info["move_spectrum"][:8]
        res["control_by_token_class"] = info["control_by_token_class"]
        with torch.no_grad():  # each group token restricted to the control subspace: does it lose anything?
            T = net.token_maps()[0][:task.G]
            R = Ec.T @ T @ Ec
            res["token_sv"] = [[round(z, 3) for z in row] for row in torch.linalg.svdvals(R).tolist()]
            res["token_in_from_outside"] = [round(z, 3) for z in (T @ Ec - Ec @ R).flatten(1).norm(dim=1).tolist()]
    except Exception as e:  # the decomposition is only a description here
        res["decompose_error"] = repr(e)
    return res


def summary():
    lines = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage11_*.json"))):
        with open(f, encoding="utf-8") as fh:
            rs = json.load(fh)
        if not rs:
            continue
        ok = [r["acc"] >= 0.995 for r in rs]
        lines.append(f"{rs[0]['config']:7s} learned {sum(ok)}/{len(rs)}   acc: " + " ".join(f"{r['acc']:.3f}" for r in rs)
                     + "   at step 500: " + " ".join(f"{dict(map(tuple, r['curve'])).get(500, float('nan')):.2f}" for r in rs))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage11_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--summary", action="store_true")
    p.add_argument("--tag", help="write to stage11x_<config>_<tag>.json instead (not part of the summary)")
    a = p.parse_args()
    if a.summary:
        summary()
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        out = []
        for s in a.seeds:
            out.append(run(a.config, s, dev))
            print(json.dumps({k: out[-1][k] for k in ("config", "seed", "acc", "acc_by_position", "seconds")}), flush=True)
            name = f"stage11x_{a.config}_{a.tag}.json" if a.tag else f"stage11_{a.config}.json"
            with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
