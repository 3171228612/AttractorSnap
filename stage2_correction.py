"""Stage 2: how often must a drifting memory be corrected?

mod3 memory: every "1" should rotate the state by 120 deg; the learned rotation is off by a
systematic bias delta (deg per "1") plus optional random error sigma (deg per "1").
A correction ("snap") moves the state to the nearest legal state (multiples of 120 deg).
A snap is a miscorrection when the accumulated error has passed 60 deg: the state is then
legal but wrong, and stays wrong.

Part "ideal" (exact phase arithmetic, readout = nearest legal state, no learning):
  fixed  snap every K tokens, K in {1, 2, ..., 1024, never}
  event  snap only when the distance to the nearest legal state exceeds tau
  theory P(chunk of K tokens fails) = sum_n Bin(n; K, 1/2) * P(|n*delta + sqrt(n)*sigma*Z| >= 60)
         P(sequence of T tokens perfect) ~ (1 - P_fail)^(T/K)
  deltas are the mean learned errors from stage 1b: 3.47 (L=32), 1.82 (L=64), 0.85 (L=128),
  0.28 (L=32 + periodic lock).

Part "learned" (the stage-1 DeltaNet trained on mod3, poles in (-1,1), 2 steps):
  snap every K tokens inside the token-1 rotation plane U = span{k1a, k1b}, to the nearest of
  three codebook states = the model's own plane state after the prefixes "", "1", "11".
  (Diagnostic only: choosing those prefixes uses knowledge of the task, but no labels are read
  at test time.) Compare the largest safe K with the training length and with 120/delta tokens.

Run:  python stage2_correction.py --part ideal
      python stage2_correction.py --part learned
      python stage2_correction.py --part plot
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from stage1_eigen import OUT, TASKS, DeltaNetLayer, make_batch

STEP, HALF = 120.0, 60.0
DELTAS = [3.47, 1.82, 0.85, 0.28]
SIGMAS = [0.0, 1.0, 3.0]
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, None]  # None = never correct
TAUS = [15.0, 30.0, 45.0]


# ------------------------------------------------------------------ ideal phase memory
def snap(phase):
    return np.round(phase / STEP) * STEP


def sim_fixed(x, inc, K):
    b, t = x.shape
    target = np.cumsum(x, 1) % 3
    phase = np.zeros(b)
    pred = np.empty((b, t), dtype=np.int64)
    K = K or t
    for s in range(0, t, K):
        seg = phase[:, None] + np.cumsum(inc[:, s:s + K], 1)
        pred[:, s:s + K] = np.round(seg / STEP).astype(np.int64) % 3
        phase = snap(seg[:, -1])
    correct = pred == target
    n_corr = (math.ceil(t / K) - 1)
    return correct, np.full(b, n_corr)


def sim_event(x, inc, tau):
    b, t = x.shape
    target = np.cumsum(x, 1) % 3
    phase = np.zeros(b)
    n_corr = np.zeros(b)
    correct = np.empty((b, t), dtype=bool)
    for i in range(t):
        phase = phase + inc[:, i]
        correct[:, i] = (np.round(phase / STEP).astype(np.int64) % 3) == target[:, i]
        trig = np.abs(phase - snap(phase)) > tau
        phase = np.where(trig, snap(phase), phase)
        n_corr += trig
    return correct, n_corr


def p_fail_chunk(delta, sigma, K):
    p = 0.0
    for n in range(K + 1):
        logw = math.lgamma(K + 1) - math.lgamma(n + 1) - math.lgamma(K - n + 1) - K * math.log(2)
        mu = n * delta
        if sigma == 0 or n == 0:
            f = 1.0 if abs(mu) >= HALF else 0.0
        else:
            sd = math.sqrt(n) * sigma * math.sqrt(2)
            f = 0.5 * math.erfc((HALF - mu) / sd) + 0.5 * math.erfc((HALF + mu) / sd)
        p += math.exp(logw) * f
    return min(1.0, p)


def run_ideal(args):
    rng = np.random.default_rng(0)
    T, B = args.ideal_len, args.ideal_batch
    rows = []
    for delta in DELTAS:
        for sigma in SIGMAS:
            x = rng.integers(0, 2, (B, T))
            inc = x * (STEP + delta + sigma * rng.standard_normal((B, T)))
            for K in KS:
                c, nc = sim_fixed(x, inc, K)
                kk = K or T
                pf = p_fail_chunk(delta, sigma, kk)
                rows.append({"part": "ideal", "mode": "fixed", "delta": delta, "sigma": sigma, "K": K,
                             "acc": c.mean().item(), "perfect": c.all(1).mean().item(),
                             "corr_per_1k": float(nc.mean() / T * 1000),
                             "theory_perfect": (1 - pf) ** math.ceil(T / kk)})
            for tau in TAUS:
                c, nc = sim_event(x, inc, tau)
                rows.append({"part": "ideal", "mode": "event", "delta": delta, "sigma": sigma, "tau": tau,
                             "acc": c.mean().item(), "perfect": c.all(1).mean().item(),
                             "corr_per_1k": float(nc.mean() / T * 1000)})
            print(f"delta={delta} sigma={sigma} done", flush=True)
    return rows


# ------------------------------------------------------------------ learned model
def train_model(train_len, seed, steps, device):
    path = os.path.join(OUT, "models", f"mod3_neg2_L{train_len}_s{seed}.pt")
    torch.manual_seed(seed)  # before the model is built, as in stage 1b (the first run seeded too late)
    model = DeltaNetLayer(3, beta_max=2.0, n_h=2).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        x, y = make_batch("mod3", 256, train_len, device, gen)
        loss = F.cross_entropy(model(x).reshape(-1, 3), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    model.eval()
    return model


@torch.no_grad()
def run_with_snap(model, x, K=None, U=None, C=None):
    """Forward pass; every K tokens (after the output at that step) snap the plane state to the codebook."""
    k, v, beta, q = model.token_params(model.emb(x))
    b, t = x.shape
    S = k.new_zeros(b, model.d_v, model.d_k)
    outs = []
    for i in range(t):
        for h in range(model.n_h):
            kt, vt = k[:, i, h], v[:, i, h]
            Sk = torch.einsum("bvk,bk->bv", S, kt)
            S = S - beta[:, i, h, None, None] * torch.einsum("bv,bk->bvk", Sk - vt, kt)
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, i]))
        if K and (i + 1) % K == 0:
            P = S @ U                                              # (b, d_v, 2)
            j = ((P[:, None] - C[None]) ** 2).sum((-1, -2)).argmin(1)
            S = S + (C[j] - P) @ U.T
    return model.readout(torch.stack(outs, 1)), S


@torch.no_grad()
def plane_codebook(model, device):
    k1, _, _, _ = model.token_params(model.emb.weight[1][None, None])
    U, _ = torch.linalg.qr(k1[0, 0].T)  # (d_k, 2)
    C = []
    for j in range(3):
        if j == 0:
            C.append(torch.zeros(model.d_v, 2, device=device))
        else:
            _, S = run_with_snap(model, torch.ones(1, j, dtype=torch.long, device=device))
            C.append(S[0] @ U)
    return U, torch.stack(C)


def token1_angle_err(model):
    A, _ = model.transition(1)
    ev = torch.linalg.eigvals(A.double().cpu()).tolist()
    z = max(ev, key=lambda z: abs(z.imag))
    return abs(math.degrees(math.atan2(abs(z.imag), z.real)) - STEP), abs(z)


def run_learned(args, device):
    rows = []
    for L in args.train_lens:
        t0 = time.time()
        model = train_model(L, 0, args.steps, device)
        err, mag = token1_angle_err(model)
        U, C = plane_codebook(model, device)
        gen = torch.Generator(device=device).manual_seed(123)
        x, y = make_batch("mod3", args.learned_batch, args.learned_len, device, gen)
        for K in [None, 512, 256, 192, 128, 96, 64, 48, 32, 24, 16, 8, 1]:
            logits, _ = run_with_snap(model, x, K, U, C)
            c = logits.argmax(-1) == y
            rows.append({"part": "learned", "train_len": L, "K": K, "angle_err": err, "pole_mag": mag,
                         "acc": c.float().mean().item(), "perfect": c.all(1).float().mean().item(),
                         "pred_K_from_delta_tokens": 2 * HALF / err})
            print(json.dumps(rows[-1]), flush=True)
        print(f"L={L} done in {time.time() - t0:.0f}s", flush=True)
    return rows


# ------------------------------------------------------------------ plots
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(OUT, "stage2_ideal.json"), encoding="utf-8") as f:
        ideal = json.load(f)
    T = 4096
    xs = lambda K: K if K else 2 * KS[-2]
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(5 * len(SIGMAS), 4), sharey=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, sigma in zip(axes, SIGMAS):
        for ci, delta in enumerate(DELTAS):
            r = [z for z in ideal if z["mode"] == "fixed" and z["delta"] == delta and z["sigma"] == sigma]
            ax.plot([xs(z["K"]) for z in r], [z["theory_perfect"] for z in r], "-", color=colors[ci], alpha=0.6)
            ax.plot([xs(z["K"]) for z in r], [z["perfect"] for z in r], "o", color=colors[ci],
                    label=f"delta={delta} deg")
            if sigma == 0:
                ax.axvline(2 * HALF / delta, color=colors[ci], ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("snap every K tokens (rightmost = never)")
        ax.set_title(f"random error sigma={sigma} deg per '1'")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"fraction of {T}-token sequences fully correct")
    axes[0].legend(fontsize=7)
    fig.suptitle("Fixed-interval correction: simulation (dots) vs theory (lines); dotted = 120/delta tokens")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage2_fixed_interval.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(5 * len(SIGMAS), 4), sharey=True)
    for ax, sigma in zip(axes, SIGMAS):
        for ci, delta in enumerate(DELTAS):
            fx = [z for z in ideal if z["mode"] == "fixed" and z["delta"] == delta and z["sigma"] == sigma and z["K"]]
            ev = [z for z in ideal if z["mode"] == "event" and z["delta"] == delta and z["sigma"] == sigma]
            ax.plot([z["corr_per_1k"] for z in fx], [z["perfect"] for z in fx], "-o", ms=3, color=colors[ci],
                    alpha=0.5, label=f"fixed, delta={delta}")
            ax.plot([z["corr_per_1k"] for z in ev], [z["perfect"] for z in ev], "*", ms=10, color=colors[ci],
                    label=f"event (tau 15/30/45), delta={delta}")
        ax.set_xscale("log")
        ax.set_xlabel("corrections per 1000 tokens")
        ax.set_title(f"sigma={sigma} deg")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction fully correct")
    axes[0].legend(fontsize=6)
    fig.suptitle("Event-triggered vs fixed-interval correction (event needs a per-token check)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage2_event.png"), dpi=150)
    plt.close(fig)

    p = os.path.join(OUT, "stage2_learned.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            learned = json.load(f)
        fig, ax = plt.subplots(figsize=(6, 4))
        for ci, L in enumerate(sorted({z["train_len"] for z in learned})):
            r = [z for z in learned if z["train_len"] == L]
            ax.plot([xs(z["K"]) for z in r], [z["perfect"] for z in r], "-o", color=colors[ci],
                    label=f"trained L={L}, angle err {r[0]['angle_err']:.2f} deg")
            ax.axvline(L, color=colors[ci], ls="--", lw=1)
            ax.axvline(r[0]["pred_K_from_delta_tokens"], color=colors[ci], ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("snap every K tokens (rightmost = never)")
        ax.set_ylabel("fraction of sequences fully correct")
        ax.set_title("Learned DeltaNet + sparse snap (dashed = L, dotted = 120/delta)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "stage2_learned.png"), dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["ideal", "learned", "plot"], required=True)
    p.add_argument("--ideal-len", type=int, default=4096)
    p.add_argument("--ideal-batch", type=int, default=1000)
    p.add_argument("--train-lens", type=int, nargs="+", default=[32, 128])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--learned-len", type=int, default=2048)
    p.add_argument("--learned-batch", type=int, default=256)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.part == "plot":
        plot()
        return
    if args.smoke:
        args.ideal_len, args.ideal_batch = 512, 100
        args.train_lens, args.steps, args.learned_len, args.learned_batch = [16], 30, 64, 16
    if args.part == "ideal":
        rows = run_ideal(args)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rows = run_learned(args, device)
    name = f"stage2_{args.part}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
