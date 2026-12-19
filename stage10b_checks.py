"""Stage 10b: two checks on the saved r32 models of stage 10, without retraining.

  --interval  snap every 8 / 16 / 32 tokens at test time (the models were trained with 32)
  --growth    find the key directions outside control and junk whose energy grows with length
              (one batch of length 4096, no labels), set the top 1 or 3 to zero at every snap,
              evaluate on a different batch of length 8192

Run:  python stage10b_checks.py --interval z7c s3a s3m
      python stage10b_checks.py --growth z7c s3a s3m
"""

import argparse
import os

import torch

import stage9b_groups as s9
import stage10_nongroup as s10
from stage1_eigen import OUT


def load(task_name, variant, seed, device):
    st = torch.load(os.path.join(OUT, "models", f"stage10_{task_name}_{variant}_s{seed}.pt"), map_location=device)
    a = st["args"]
    task = s10.AutoTask(task_name, device)
    net = s9.OneBlockNet(task, d_k=a["d_k"], n_h=a["n_h"]).to(device)
    net.load_state_dict(st["net"])
    net.eval()
    corr = s9.CtrlSnap(net.A.d_v, net.A.d_k, a["M"]).to(device)
    corr.load_state_dict(st["corr"])
    corr.set_bases(st["Ec"], st["Ej"], st["F"])
    corr.active = True
    return task, net, corr


@torch.no_grad()
def interval(task_name, device):
    for seed in range(5):
        task, net, corr = load(task_name, "r32", seed, device)
        row = []
        for rate in ["rare", "train"]:
            gen = torch.Generator(device=device).manual_seed(4242)
            x, ys, _, _ = task.batch(64, 8192, gen, p_special=s10.RATES[rate])
            for K in [8, 16, 32]:
                c = s9.forward(net, corr, x, K)[0].argmax(-1) == ys
                row.append(f"{rate} every {K}: {c.all(1).float().mean():.2f} ({(~c).sum(1).float().mean():.1f} errors)")
        print(f"{task_name} seed {seed}: " + " | ".join(row), flush=True)


@torch.no_grad()
def loop(net, corr, x, ys, extra=None, grams=None):
    """Token loop with the saved snap every 32 tokens; extra: directions also set to zero at every snap."""
    T, Bm, q = net.token_maps()
    S = T.new_zeros(len(x), net.A.d_v, net.A.d_k)
    outs = []
    for i in range(x.shape[1]):
        S = S @ T[x[:, i]] + Bm[x[:, i]]
        outs.append(torch.einsum("bvk,bk->bv", S, q[x[:, i]]))
        if (i + 1) % 32 == 0 and i + 1 < x.shape[1]:
            if grams is not None and i + 1 in grams:
                grams[i + 1] = torch.einsum("bvk,bvl->kl", S, S) / len(x)
            S, _, _ = corr(S)
            if extra is not None:
                S = S - (S @ extra) @ extra.T
    c = net.heads(torch.stack(outs, 1))[0].argmax(-1) == ys
    return c.all(1).float().mean().item(), (~c).sum(1).float().mean().item()


@torch.no_grad()
def growth(task_name, device):
    for seed in range(5):
        task, net, corr = load(task_name, "r32", seed, device)
        Pr = torch.eye(net.A.d_k, device=device) - corr.Ec @ corr.Ec.T - corr.Ej @ corr.Ej.T
        g1 = torch.Generator(device=device).manual_seed(777)
        xa, ya, _, _ = task.batch(64, 4096, g1, p_special=s10.RATES["train"])
        grams = {128: None, 4064: None}
        loop(net, corr, xa, ya, grams=grams)
        ev, vec = torch.linalg.eigh(Pr @ (grams[4064] - grams[128]) @ Pr)
        out = [f"growth eigenvalues {[round(z, 1) for z in ev.flip(0)[:4].tolist()]}"]
        for rate in ["train", "rare"]:
            g2 = torch.Generator(device=device).manual_seed(4242)
            x, ys, _, _ = task.batch(64, 8192, g2, p_special=s10.RATES[rate])
            for n in [0, 1, 3]:
                p, e = loop(net, corr, x, ys, extra=vec[:, -n:] if n else None)
                out.append(f"{rate} +{n}: {p:.2f} ({e:.1f} errors)")
        print(f"{task_name} seed {seed}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--interval", nargs="+", default=[])
    p.add_argument("--growth", nargs="+", default=[])
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for t in args.interval:
        interval(t, dev)
    for t in args.growth:
        growth(t, dev)
