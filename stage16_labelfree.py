"""Stage 16: training with the snap, without choosing the head by labels (level B).

Stage 15 snapped the one head a linear probe pointed to. Here the snapped heads are fixed by a rule that
needs no labels:

  all    every head of both layers that has at least one direction whose movement eigenvalue is above 10% of
         the largest of the whole model; each such head gets its own control directions and 32 codewords
  L1     the same, second layer only (the layer was picked knowing where the probe found the state: not label-free)
  l:h    one given head, control directions as in stage 15 (for "what if the wrong head is snapped")

Everything else is as in stage 15, configuration snap_sparse: start from the trained level-B model, 2000 further
steps at length 512 with reveal spacing 1 - 64, snap every 32 tokens, codewords are parameters.

Run:  python stage16_labelfree.py all 0 [--steps 2000]
      python stage16_labelfree.py --summary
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

import stage13_repl as s13
from stage13b_find import load
from stage13c_snap import fit
from stage15_snaptrain import DENSE, K, M, SPARSE, TrainSnap, report
from stage1_eigen import OUT


class MultiSnap(nn.Module):
    def __init__(self, snaps):
        super().__init__()
        self.snaps = nn.ModuleList(snaps)

    def forward(self, S):
        for s in self.snaps:
            S = s(S)
        return S


def full_report(net, task, corrs, seed):
    res = report(net, task, corrs, seed)
    task.spacings = DENSE
    ev = s13.evaluate(net, task, seed, (8192,), corrs, K if corrs else 0)["8192"]
    res["dense_8192"] = {k: ev[k] for k in ("var_acc", "reg_acc", "seq_all_var_correct")}
    return res


@torch.no_grad()
def purity(net, task, corrs, snaps):
    """Per snapped head: purity of the chosen codeword against the true state, at statement ends and inside
    statements (uses labels; diagnosis only)."""
    gen = torch.Generator(device=task.device).manual_seed(4321)
    task.spacings = DENSE
    x, st, _, _ = task.batch(64, 2048, gen)
    for _, _, s in snaps:
        s.log = []
    net(x, corrs, K)
    out = []
    for li, hd, s in snaps:
        j = torch.stack(s.log, 1)
        s.log = None
        pos = torch.arange(K - 1, x.shape[1], K, device=task.device)[:j.shape[1]]
        y, e = st[:, pos], task.is_end[:, pos]
        row = {"layer": li, "head": hd}
        for name, m in (("ends", e), ("inside", ~e)):
            cnt = torch.zeros(s.codes.shape[0], task.G, device=task.device)
            cnt.index_put_((j[m], y[m]), torch.ones(int(m.sum()), device=task.device), accumulate=True)
            row[name] = [round((cnt.max(1).values.sum() / cnt.sum()).item(), 4), int((cnt.sum(1) > 0).sum())]
        out.append(row)
    return out


def run(which, seed, steps, device, variant="B", lr=5e-4, batch=64, ref="head", M=M, nseq=None):
    net, task = load(variant, seed, device)
    before = full_report(net, task, None, seed)
    task.spacings = DENSE
    if which in ("all", "L1"):
        only = {(li, hd) for li, layer in enumerate(net.layers) for hd in range(layer.H) if which == "all" or li == 1}
        c, inf = fit(net, task, M=M, seed=seed, only=only, ref="model", nseq=nseq)
    else:
        li, hd = (int(z) for z in which.split(":"))
        c, inf = fit(net, task, M=M, seed=seed, only={(li, hd)}, ref=ref, nseq=nseq)
    snaps, corrs = [], []
    for li, layer in enumerate(net.layers):
        here = [(li, hd, TrainSnap(layer.H, hd, sp["Ec"], sp["codes"]).to(device)) for hd, sp in (c[li].specs.items() if c[li] is not None else [])]
        snaps += here
        corrs.append(MultiSnap([s for _, _, s in here]).to(device) if here else None)
    for _, _, s in snaps:
        s.eval()
    info = {"heads": [{"layer": i["layer"], "head": i["head"], "move_top": i["move_top"], "control_dims": i["control_dims"],
                       "codewords": i["codewords"]} for i in inf],
            "snap_before_training": full_report(net, task, corrs, seed)}
    params = list(net.parameters()) + [s.codes for _, _, s in snaps]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    gen = torch.Generator(device=device).manual_seed(15_000 + seed)
    task.spacings = SPARSE
    t0, log = time.time(), []
    for step in range(steps):
        net.train()
        for _, _, s in snaps:
            s.train()
            s.aux.clear()
        x, _, is_pv, is_reg = task.batch(batch, 512, gen)
        logits = net(x, corrs, K)
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, task.V), x[:, 1:].reshape(-1))
        aux = sum(torch.stack(s.aux).mean() for _, _, s in snaps if s.aux)
        opt.zero_grad(set_to_none=True)
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            ok = logits[:, :-1].argmax(-1) == x[:, 1:]
            av = ((ok & is_pv[:, :-1]).sum() / is_pv[:, :-1].sum().clamp(min=1)).item()
            log.append([step, round(ce.item(), 4), round(float(aux), 4), round(av, 4)])
    for _, _, s in snaps:
        s.eval()
    res = {"which": which, "seed": seed, "variant": variant, "steps": steps, "M": M, "fit_sequences": nseq, "train_seconds": round(time.time() - t0, 1), **info,
           "before": before, "after": full_report(net, task, corrs, seed), "purity_after_training": purity(net, task, corrs, snaps),
           "after_snap_switched_off": full_report(net, task, None, seed), "train_log": log}
    tag = f"stage16_{which.replace(':', '_')}{'m' if ref == 'model' and ':' in which else ''}{'' if M == 32 else f'M{M}'}_{variant}_s{seed}"
    torch.save({"net": net.state_dict(), "snaps": [(li, hd, s.state_dict()) for li, hd, s in snaps]}, os.path.join(OUT, "models", tag + ".pt"))
    with open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


def line(r):
    g = lambda d: (f"in range var {d['in_range']['var_acc']:.4f} reg {d['in_range']['reg_acc']:.4f} | 8192 dense: var {d['dense_8192']['var_acc']:.4f} reg {d['dense_8192']['reg_acc']:.4f}"
                   f" | 8192: spacing 64 {d['8192_64']['acc']:.4f}, 512 {d['8192_512']['acc']:.4f} | 32768, spacing 512: {d['32768_512']['acc']:.4f} (all correct {d['32768_512']['all_correct']:.2f})")
    pad = " " * 14
    s = f"{r['which']:4s} seed {r['seed']}  before: {g(r['before'])}\n{pad}snap, untrained: {g(r['snap_before_training'])}\n{pad}after:  {g(r['after'])}\n{pad}after, snap off: {g(r['after_snap_switched_off'])}\n{pad}heads: "
    dims = {(h["layer"], h["head"]): h["control_dims"] for h in r["heads"]}
    s += "; ".join(f"L{p['layer']}H{p['head']} {dims[(p['layer'], p['head'])]}d ends {p['ends'][0]:.2f}/{p['ends'][1]}cw inside {p['inside'][0]:.2f}/{p['inside'][1]}cw" for p in r["purity_after_training"])
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which", nargs="?")
    p.add_argument("seed", nargs="?", type=int)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--variant", default="B")
    p.add_argument("--ref", default="head", help="for one given head: threshold relative to the head (stage 15) or to the model")
    p.add_argument("--M", type=int, default=M, help="codewords per snapped head (k-means initialisation)")
    p.add_argument("--nseq", type=int, help="sequences used to fit directions and codewords (default 32 at length 512)")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        for f in sorted(glob.glob(os.path.join(OUT, f"stage16_*_{a.variant}_s[0-9].json"))):
            with open(f, encoding="utf-8") as fh:
                print(line(json.load(fh)))
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(line(run(a.which, a.seed, a.steps, dev, a.variant, ref=a.ref, M=a.M, nseq=a.nseq)), flush=True)
