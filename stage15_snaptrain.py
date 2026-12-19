"""Stage 15: training WITH the snap on level B (multi-token statements).

Stage 13 added the snap only at test time and failed on level B: in the head that holds the state, the
"control" directions also carry other content, which the snap destroys. Here a trained level-B model is
trained further with the snap active in one head, so that the model is under pressure to move that other
content elsewhere.

  snap_dense    snap active, training data as before (reveal spacing 1 - 8)
  snap_sparse   snap active, training data with spacing 1 - 64
  ctrl_dense    no snap, same extra training, spacing 1 - 8        (control for "more training")
  ctrl_sparse   no snap, spacing 1 - 64                            (control for "sparse reveals in training")

The head is given on the command line. In this first run it is the head a linear probe points to
(chosen with labels: diagnosis of feasibility, not yet a label-free method). Its control directions come
from the movement spectrum (no labels), the 32 codewords from k-means (no labels). During training the
codewords are parameters; the control part of the head is replaced by the nearest codeword every 32 tokens.
Loss: next-token cross-entropy plus the usual codebook and commitment terms.

Run:  python stage15_snaptrain.py snap_dense 0 1:3 [--steps 2000]
      python stage15_snaptrain.py --summary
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
from stage13d_spacing import answers
from stage1_eigen import OUT

K, M = 32, 32
DENSE, SPARSE = (1, 2, 4, 8), (1, 2, 4, 8, 16, 32, 64)


class TrainSnap(nn.Module):
    def __init__(self, H, hd, Ec, codes):
        super().__init__()
        self.H, self.hd = H, hd
        self.register_buffer("Ec", Ec.clone())
        self.codes = nn.Parameter(codes.clone())
        self.aux, self.active, self.log = [], True, None

    def forward(self, S):
        if not self.active:
            return S
        BH, dv, dk = S.shape
        S4 = S.view(BH // self.H, self.H, dv, dk)
        SE = S4[:, self.hd] @ self.Ec
        j = torch.cdist(SE.detach().flatten(1), self.codes.detach().flatten(1)).argmin(1)
        code = self.codes[j]
        if self.training:
            scale = code.detach().pow(2).sum((1, 2)).mean()
            self.aux.append(((SE.detach() - code).pow(2).sum((1, 2)).mean() + 0.25 * (SE - code.detach()).pow(2).sum((1, 2)).mean()) / scale)
        if self.log is not None:
            self.log.append(j)
        new = S4[:, self.hd] + (code - SE) @ self.Ec.T
        return torch.cat([S4[:, :self.hd], new[:, None], S4[:, self.hd + 1:]], 1).reshape(BH, dv, dk)


@torch.no_grad()
def report(net, task, corrs, seed):
    net.eval()
    task.spacings = DENSE
    k = K if corrs else 0
    res = {"in_range": s13.evaluate(net, task, seed, (512,), corrs, k)["512"]}
    for L, sp in ((8192, 8), (8192, 64), (8192, 512), (32768, 512)):
        res[f"{L}_{sp}"] = answers(net, task, L, sp, corrs, k)
    return res


@torch.no_grad()
def purity(net, task, corrs, snap):
    """Do the codewords chosen at the snaps separate the true states? (uses labels; diagnosis)"""
    gen = torch.Generator(device=task.device).manual_seed(4321)
    task.spacings = DENSE
    x, st, _, _ = task.batch(64, 2048, gen)
    snap.log = []
    net(x, corrs, K)
    j = torch.stack(snap.log, 1)  # (B, n_snaps), snap c happens after token (c + 1) * K - 1
    snap.log = None
    y = st[:, K - 1::K][:, :j.shape[1]]
    cnt = torch.zeros(snap.codes.shape[0], task.G, device=task.device)
    cnt.index_put_((j.reshape(-1), y.reshape(-1)), torch.ones(j.numel(), device=task.device), accumulate=True)
    return (cnt.max(1).values.sum() / cnt.sum()).item(), int((cnt.sum(1) > 0).sum())


def run(mode, seed, head, steps, device, variant="B", lr=5e-4, batch=64):
    net, task = load(variant, seed, device)
    use_snap, sparse = mode.startswith("snap"), mode.endswith("sparse")
    corrs, snap, info = None, None, {}
    before = report(net, task, None, seed)
    if use_snap:
        task.spacings = DENSE
        c, inf = fit(net, task, M=M, seed=seed, only={head})
        sp = c[head[0]].specs[head[1]]
        snap = TrainSnap(net.layers[head[0]].H, head[1], sp["Ec"], sp["codes"]).to(device)
        corrs = [snap if li == head[0] else None for li in range(len(net.layers))]
        snap.eval()
        info = {"head": list(head), "control_dims": inf[0]["control_dims"], "codewords": inf[0]["codewords"],
                "snap_before_training": report(net, task, corrs, seed), "purity_before_training": purity(net, task, corrs, snap)}
    params = list(net.parameters()) + (list(snap.parameters()) if snap is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    gen = torch.Generator(device=device).manual_seed(15_000 + seed)
    task.spacings = SPARSE if sparse else DENSE
    t0, log = time.time(), []
    for step in range(steps):
        net.train()
        if snap is not None:
            snap.train()
            snap.aux.clear()
        x, _, is_pv, _ = task.batch(batch, 512, gen)
        logits = net(x, corrs, K if use_snap else 0)
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, task.V), x[:, 1:].reshape(-1))
        aux = torch.stack(snap.aux).mean() if snap is not None and snap.aux else ce.new_zeros(())
        opt.zero_grad(set_to_none=True)
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            ok = logits[:, :-1].argmax(-1) == x[:, 1:]
            av = ((ok & is_pv[:, :-1]).sum() / is_pv[:, :-1].sum().clamp(min=1)).item()
            log.append([step, round(ce.item(), 4), round(aux.item(), 4), round(av, 4)])
    if snap is not None:
        snap.eval()
    res = {"mode": mode, "seed": seed, "variant": variant, "steps": steps, "train_seconds": round(time.time() - t0, 1), **info,
           "before": before, "after": report(net, task, corrs, seed), "train_log": log}
    if snap is not None:
        res["purity_after_training"] = purity(net, task, corrs, snap)
        res["after_snap_switched_off"] = report(net, task, None, seed)
    tag = f"stage15_{mode}_{variant}_s{seed}"
    torch.save({"net": net.state_dict(), "snap": snap.state_dict() if snap is not None else None, "head": list(head)},
               os.path.join(OUT, "models", tag + ".pt"))
    with open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


def line(r):
    g = lambda d: f"in range {d['in_range']['var_acc']:.4f} | 8192 tokens: spacing 8 {d['8192_8']['acc']:.4f}, 64 {d['8192_64']['acc']:.4f}, 512 {d['8192_512']['acc']:.4f} | 32768, spacing 512: {d['32768_512']['acc']:.4f}"
    s = f"{r['mode']:11s} {r['variant']} seed {r['seed']}  before: {g(r['before'])}\n" + " " * 26 + f"after:  {g(r['after'])}"
    if "purity_after_training" in r:
        s += (f"\n" + " " * 26 + f"snap on the untrained model: {g(r['snap_before_training'])}"
              f"\n" + " " * 26 + f"codeword purity {r['purity_before_training'][0]:.3f} -> {r['purity_after_training'][0]:.3f} "
              f"({r['purity_after_training'][1]} codewords in use); trained model with the snap switched off: 8192/512 {r['after_snap_switched_off']['8192_512']['acc']:.4f}")
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?")
    p.add_argument("seed", nargs="?", type=int)
    p.add_argument("head", nargs="?", default="1:0", help="layer:head")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--variant", default="B")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        for f in sorted(glob.glob(os.path.join(OUT, "stage15_*_s[0-9].json"))):
            with open(f, encoding="utf-8") as fh:
                print(line(json.load(fh)))
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(line(run(a.mode, a.seed, tuple(int(z) for z in a.head.split(":")), a.steps, dev, a.variant)), flush=True)
