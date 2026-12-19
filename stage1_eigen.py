"""Stage 1: how the eigenvalues of a fast-weight (delta-rule) memory decide what it can track.

One DeltaNet-style layer reads a stream of bits and must output, at every step,
  parity : (number of 1s so far) mod 2
  mod3   : (number of 1s so far) mod 3

State update per token (row-vector convention, n_h Householder sub-steps):
    S <- S (I - beta k k^T) + beta v k^T          (k is unit-norm)
Along k this is a first-order loop with pole 1 - beta, so
    beta_max = 1  -> pole in (0, 1)   : smooth, never overshoots
    beta_max = 2  -> pole in (-1, 1)  : may overshoot (sign flip)
With n_h = 2 the per-token transition is a product of two such matrices, which can
have complex eigenvalues (a rotation) only when beta can exceed 1.

Expected (Grazzi et al., ICLR 2025; Siems et al., DeltaProduct, 2025):
    pos/1 step : parity no, mod3 no
    neg/1 step : parity yes, mod3 no   (a real pole can flip, not rotate)
    pos/2 step : parity no, mod3 no    (product of SPD matrices has real positive eigenvalues)
    neg/2 step : parity yes, mod3 yes  (two reflections make a rotation)

Run:  python stage1_eigen.py               (full run, about 10-20 min on one GPU)
      python stage1_eigen.py --smoke       (quick check)
      python stage1_eigen.py --plot-only   (redraw figures from results/)
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_float32_matmul_precision("highest")

TASKS = {"parity": 2, "mod3": 3}
CONFIGS = [
    # name, beta_max, n_h
    ("pos_1step", 1.0, 1),
    ("neg_1step", 2.0, 1),
    ("pos_2step", 1.0, 2),
    ("neg_2step", 2.0, 2),
]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def make_batch(task, batch, length, device, gen):
    x = torch.randint(0, 2, (batch, length), device=device, generator=gen)
    y = torch.cumsum(x, dim=1) % TASKS[task]
    return x, y


class DeltaNetLayer(nn.Module):
    def __init__(self, n_out, beta_max=1.0, n_h=1, d_model=32, d_k=16, d_v=16):
        super().__init__()
        self.n_h, self.d_k, self.d_v, self.beta_max = n_h, d_k, d_v, beta_max
        self.emb = nn.Embedding(2, d_model)
        self.Wk = nn.Linear(d_model, n_h * d_k, bias=False)
        self.Wv = nn.Linear(d_model, n_h * d_v, bias=False)
        self.Wb = nn.Linear(d_model, n_h)
        self.Wq = nn.Linear(d_model, d_k, bias=False)
        self.readout = nn.Sequential(nn.Linear(d_v, 64), nn.GELU(), nn.Linear(64, n_out))

    def token_params(self, e):
        b, t, _ = e.shape
        k = F.normalize(self.Wk(e).view(b, t, self.n_h, self.d_k), dim=-1)
        v = self.Wv(e).view(b, t, self.n_h, self.d_v)
        beta = self.beta_max * torch.sigmoid(self.Wb(e))  # (b, t, n_h)
        q = F.normalize(self.Wq(e), dim=-1)
        return k, v, beta, q

    def forward(self, x):
        k, v, beta, q = self.token_params(self.emb(x))
        b, t = x.shape
        S = k.new_zeros(b, self.d_v, self.d_k)
        outs = []
        for i in range(t):
            for h in range(self.n_h):
                kt, vt = k[:, i, h], v[:, i, h]
                bt = beta[:, i, h, None, None]
                Sk = torch.einsum("bvk,bk->bv", S, kt)
                S = S - bt * torch.einsum("bv,bk->bvk", Sk - vt, kt)
            outs.append(torch.einsum("bvk,bk->bv", S, q[:, i]))
        return self.readout(torch.stack(outs, 1))

    @torch.no_grad()
    def transition(self, token):
        """Per-token state transition A_token (S_new = S A + injection)."""
        e = self.emb.weight[token][None, None]
        k, _, beta, _ = self.token_params(e)
        eye = torch.eye(self.d_k, device=e.device)
        A = eye.clone()
        for h in range(self.n_h):
            kh = k[0, 0, h]
            A = A @ (eye - beta[0, 0, h] * torch.outer(kh, kh))
        return A, beta[0, 0].tolist()


def train_one(task, cfg, seed, args, device):
    name, beta_max, n_h = cfg
    torch.manual_seed(seed)
    model = DeltaNetLayer(TASKS[task], beta_max=beta_max, n_h=n_h,
                          d_k=args.d_k, d_v=args.d_v).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    for step in range(args.steps):
        x, y = make_batch(task, args.batch, args.train_len, device, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        x, y = make_batch(task, args.eval_batch, args.eval_len, device, gen)
        correct = (model(x).argmax(-1) == y).float().mean(0)  # per position
    L = args.train_len
    ranges = {
        f"1-{L}": correct[:L].mean().item(),
        f"{L + 1}-128": correct[L:128].mean().item(),
        f"129-{args.eval_len}": correct[128:].mean().item(),
    }
    poles = {}
    for tok in (0, 1):
        A, betas = model.transition(tok)
        ev = torch.linalg.eigvals(A.double().cpu())
        poles[str(tok)] = {"eig": [[z.real.item(), z.imag.item()] for z in ev], "beta": betas}
    return {"task": task, "config": name, "beta_max": beta_max, "n_h": n_h, "seed": seed,
            "final_loss": loss.item(), "acc": ranges, "poles": poles,
            "seconds": round(time.time() - t0, 1)}


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg_names = [c[0] for c in CONFIGS]
    tasks = list(TASKS)
    labels = {"pos_1step": "pole (0,1)\n1 step", "neg_1step": "pole (-1,1)\n1 step",
              "pos_2step": "pole (0,1)\n2 steps", "neg_2step": "pole (-1,1)\n2 steps"}

    # accuracy by length range
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4), sharey=False)
    for ax, task in zip(axes, tasks):
        rows = [r for r in results if r["task"] == task]
        if not rows:
            continue
        rng_keys = list(rows[0]["acc"].keys())
        width = 0.8 / len(rng_keys)
        xs = np.arange(len(cfg_names))
        for j, rk in enumerate(rng_keys):
            means, stds = [], []
            for c in cfg_names:
                vals = [r["acc"][rk] for r in rows if r["config"] == c]
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else 0)
            ax.bar(xs + (j - (len(rng_keys) - 1) / 2) * width, means, width, yerr=stds,
                   label=f"positions {rk}", capsize=2)
        ax.axhline(1 / TASKS[task], color="gray", ls="--", lw=1, label="chance")
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[c] for c in cfg_names], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{task}: accuracy by position (trained on positions {rng_keys[0]})")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "accuracy.png"), dpi=150)
    plt.close(fig)

    # pole map of the token-1 transition, first seed
    fig, axes = plt.subplots(len(tasks), len(cfg_names), figsize=(3.2 * len(cfg_names), 3.2 * len(tasks)))
    th = np.linspace(0, 2 * np.pi, 400)
    for i, task in enumerate(tasks):
        for j, c in enumerate(cfg_names):
            ax = axes[i, j]
            ax.plot(np.cos(th), np.sin(th), color="gray", lw=0.8)
            ax.axhline(0, color="lightgray", lw=0.5)
            ax.axvline(0, color="lightgray", lw=0.5)
            run = next((r for r in results if r["task"] == task and r["config"] == c), None)
            if run:
                for tok, col in (("0", "tab:blue"), ("1", "tab:red")):
                    ev = np.array(run["poles"][tok]["eig"])
                    ax.scatter(ev[:, 0], ev[:, 1], s=18, color=col, alpha=0.8,
                               label=f"token {tok}")
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-1.2, 1.2)
            ax.set_aspect("equal")
            ax.set_title(f"{task} | {labels[c].replace(chr(10), ', ')}", fontsize=8)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Eigenvalues (poles) of the per-token state transition, seed 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pole_map.png"), dpi=150)
    plt.close(fig)


def summarize(results):
    lines = []
    for task in TASKS:
        lines.append(f"\n== {task} (chance {1 / TASKS[task]:.2f}) ==")
        for c, _, _ in CONFIGS:
            rows = [r for r in results if r["task"] == task and r["config"] == c]
            if not rows:
                continue
            keys = list(rows[0]["acc"])
            accs = "  ".join(
                f"{k}: {sum(r['acc'][k] for r in rows) / len(rows):.3f}" for k in keys)
            tok1 = rows[0]["poles"]["1"]["eig"]
            min_re = min(z[0] for z in tok1)
            max_im = max(abs(z[1]) for z in tok1)
            lines.append(f"{c:10s} {accs}   | token-1 poles: min Re={min_re:+.3f}, max |Im|={max_im:.3f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--train-len", type=int, default=32)
    p.add_argument("--eval-len", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--d-k", type=int, default=16)
    p.add_argument("--d-v", type=int, default=16)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "stage1_results.json")
    if args.plot_only:
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        plot(results)
        print(summarize(results))
        return

    if args.smoke:
        args.steps, args.seeds, args.eval_len = 60, 1, 160
        path = os.path.join(OUT, "smoke_results.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} steps={args.steps} seeds={args.seeds}", flush=True)
    results = []
    for task in TASKS:
        for cfg in CONFIGS:
            for seed in range(args.seeds):
                r = train_one(task, cfg, seed, args, device)
                results.append(r)
                print(f"[{task:6s} {cfg[0]:10s} seed {seed}] loss={r['final_loss']:.4f} "
                      f"acc={ {k: round(v, 3) for k, v in r['acc'].items()} } ({r['seconds']}s)", flush=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=1)
    if not args.smoke:
        plot(results)
    print(summarize(results), flush=True)


if __name__ == "__main__":
    main()
