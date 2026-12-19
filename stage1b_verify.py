"""Stage 1b: why did mod3 (2 Householder steps, poles in the unit disc) fit length 32 but not extrapolate?

Learned token-1 poles in stage 1: |lambda| ~ 0.987 at +-116..123 deg, target is exactly 1 at +-120 deg.
Three checks:

  fixed   Freeze the state dynamics by hand and train only the readout.
          2x2 design: angle {exact 120, learned-like 116.4} x magnitude {exact 1, learned-like 0.987}.
          If "exact" extrapolates and "angle off" does not, the failure is a learning problem, not a
          representation problem, and we know which pole error causes it.
  length  Train the same learnable model on longer sequences (64, 128). Does the angle error shrink?
  reg     Train at length 32 with a lock-in term switched on for the second half of training:
            mag       push the pole magnitude to 1 (uses no knowledge of the task)
            periodic  also pull the pole angle to the nearest 2*pi*j/m, m <= 6 (assumes a short cycle)

Run (each writes results/stage1b_<tag>.json):
  python stage1b_verify.py --exp fixed
  python stage1b_verify.py --exp length --train-len 64
  python stage1b_verify.py --exp reg --reg mag
  python stage1b_verify.py --exp summary          (table + figure from all stage1b_*.json)
Add --smoke for a quick check.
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

from stage1_eigen import OUT, TASKS, DeltaNetLayer, make_batch

TASK = "mod3"
TARGET_DEG = 120.0
# angles (radians, in [0, pi]) of all m-th roots of unity with m <= 6
LOCK_ANGLES = sorted({abs(math.atan2(math.sin(2 * math.pi * j / m), math.cos(2 * math.pi * j / m)))
                      for m in range(1, 7) for j in range(m)})


def ranges_for(train_len, eval_len):
    cuts = [0, train_len, max(train_len, 512), eval_len]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a:
            out.append((a, b))
    return out


def eval_acc(model, train_len, eval_len, device, seed, batch=256):
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    model.eval()
    with torch.no_grad():
        x, y = make_batch(TASK, batch, eval_len, device, gen)
        correct = (model(x).argmax(-1) == y).float().mean(0)
    model.train()
    return {f"{a + 1}-{b}": correct[a:b].mean().item() for a, b in ranges_for(train_len, eval_len)}


# ---------------------------------------------------------------- fixed dynamics
class FixedDynamics(nn.Module):
    """Token 1 applies two Householder steps in a 2-D state; token 0 does nothing.
    The pair (angle, beta) sets the token-1 poles to (beta - 1) * exp(+-i angle) exactly."""

    def __init__(self, angle_deg, beta):
        super().__init__()
        th = math.radians(angle_deg)
        c = math.sqrt(2 * (beta - 1) * (1 + math.cos(th))) / beta  # cos of angle between k1 and k2
        phi = math.acos(min(1.0, c))
        self.register_buffer("k", torch.tensor([[1.0, 0.0], [math.cos(phi), math.sin(phi)]]))
        self.register_buffer("v", torch.tensor([[1.0, 0.3], [0.2, 1.0]]))
        self.beta = beta
        self.readout = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 3))

    @torch.no_grad()
    def states(self, x):
        b, t = x.shape
        S = torch.zeros(b, 2, 2, device=x.device)
        out = []
        for i in range(t):
            on = (x[:, i] == 1).float()[:, None, None] * self.beta
            for h in range(2):
                kt, vt = self.k[h], self.v[h]
                Sk = S @ kt
                S = S - on * ((Sk - vt)[:, :, None] * kt[None, None, :])
            out.append(S.reshape(b, 4))
        return torch.stack(out, 1)

    def forward(self, x):
        return self.readout(self.states(x))

    def poles(self):
        eye = torch.eye(2, dtype=torch.float64)
        A = eye.clone()
        for h in range(2):
            kh = self.k[h].double().cpu()
            A = A @ (eye - self.beta * torch.outer(kh, kh))
        ev = torch.linalg.eigvals(A)
        z = ev[ev.imag.argmax()]
        return abs(z).item(), math.degrees(math.atan2(z.imag.item(), z.real.item()))


def run_fixed(args, device):
    conds = [("exact", 120.0, 2.0), ("mag_off", 120.0, 1.987),
             ("angle_off", 116.4, 2.0), ("both_off", 116.4, 1.987)]
    results = []
    for name, ang, beta in conds:
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = FixedDynamics(ang, beta).to(device)
            opt = torch.optim.Adam(model.readout.parameters(), lr=3e-3)
            gen = torch.Generator(device=device).manual_seed(seed)
            t0 = time.time()
            for _ in range(args.fixed_steps):
                x, y = make_batch(TASK, args.batch, 32, device, gen)
                loss = F.cross_entropy(model(x).reshape(-1, 3), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            mag, deg = model.poles()
            r = {"exp": "fixed", "cond": name, "seed": seed, "train_len": 32, "final_loss": loss.item(),
                 "pole_mag": mag, "pole_deg": deg,
                 "acc": eval_acc(model, 32, args.eval_len, device, seed),
                 "seconds": round(time.time() - t0, 1)}
            print(json.dumps(r), flush=True)
            results.append(r)
    return results


# ---------------------------------------------------------------- learnable model
def pair_geometry(model, token=1):
    """Trace and determinant of the token transition restricted to span{k1, k2} (n_h = 2).
    det = (1 - b1)(1 - b2), tr = 2 - b1 - b2 + b1 b2 (k1.k2)^2; complex pair has |lambda|^2 = det."""
    e = model.emb.weight[token][None, None]
    k, _, beta, _ = model.token_params(e)
    k1, k2 = k[0, 0, 0], k[0, 0, 1]
    b1, b2 = beta[0, 0, 0], beta[0, 0, 1]
    c = (k1 * k2).sum()
    return 2 - b1 - b2 + b1 * b2 * c * c, (1 - b1) * (1 - b2)


def lock_penalty(model, kind):
    tr, det = pair_geometry(model)
    pen = (1 - det) ** 2
    if kind == "periodic" and det.item() > 1e-3:
        cos = (tr / (2 * det.sqrt())).clamp(-1 + 1e-6, 1 - 1e-6)
        th = torch.acos(cos)
        pen = pen + torch.stack([(th - a) ** 2 for a in LOCK_ANGLES]).min()
    return pen


def token1_pole(model):
    A, _ = model.transition(1)
    ev = torch.linalg.eigvals(A.double().cpu())
    moved = [z for z in ev.tolist() if abs(z - 1) > 1e-3]
    if not moved:
        return 1.0, 0.0
    z = max(moved, key=lambda z: (abs(z.imag), -z.real))
    return abs(z), math.degrees(math.atan2(abs(z.imag), z.real))


def run_learn(args, device, tag, reg=None):
    results = []
    seeds = [args.seed] if args.seed is not None else range(args.seeds)
    for seed in seeds:
        torch.manual_seed(seed)
        model = DeltaNetLayer(TASKS[TASK], beta_max=2.0, n_h=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        warm = max(1, args.steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        gen = torch.Generator(device=device).manual_seed(seed)
        t0 = time.time()
        trace = []
        for step in range(args.steps):
            x, y = make_batch(TASK, args.batch, args.train_len, device, gen)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1))
            if reg and step >= args.steps // 2:
                loss = loss + args.reg_w * lock_penalty(model, reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % max(1, args.steps // 30) == 0 or step == args.steps - 1:
                mag, deg = token1_pole(model)
                trace.append([step, round(mag, 5), round(deg, 3)])
        mag, deg = token1_pole(model)
        r = {"exp": tag, "seed": seed, "train_len": args.train_len, "reg": reg,
             "final_loss": loss.item(), "pole_mag": mag, "pole_deg": deg,
             "acc": eval_acc(model, args.train_len, args.eval_len, device, seed),
             "trace": trace, "seconds": round(time.time() - t0, 1)}
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}), flush=True)
        results.append(r)
    return results


# ---------------------------------------------------------------- summary
def summary():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "stage1b_*.json"))):
        if "smoke" in p:
            continue
        with open(p, encoding="utf-8") as f:
            rows += json.load(f)
    s1 = os.path.join(OUT, "stage1_results.json")
    if os.path.exists(s1):  # stage-1 baseline at length 32
        with open(s1, encoding="utf-8") as f:
            for r in json.load(f):
                if r["task"] == TASK and r["config"] == "neg_2step":
                    z = max((complex(*e) for e in r["poles"]["1"]["eig"]), key=lambda z: abs(z.imag))
                    rows.append({"exp": "length", "seed": r["seed"], "train_len": 32, "reg": None,
                                 "pole_mag": abs(z), "pole_deg": math.degrees(math.atan2(abs(z.imag), z.real)),
                                 "acc": r["acc"], "from_stage1": True})

    def group_key(r):
        if r["exp"] == "fixed":
            return ("fixed", r["cond"])
        if r["exp"] == "length":
            return ("length", f"L={r['train_len']}")
        return ("reg", r["reg"])

    groups = {}
    for r in rows:
        groups.setdefault(group_key(r), []).append(r)
    lines = []
    for key in sorted(groups):
        g = groups[key]
        accs = {}
        for r in g:
            for k, v in r["acc"].items():
                accs.setdefault(k, []).append(v)
        acc_s = "  ".join(f"{k}: {sum(v) / len(v):.3f}" for k, v in accs.items())
        mags = ", ".join(f"{r['pole_mag']:.4f}" for r in g)
        degs = ", ".join(f"{abs(r['pole_deg']):.2f}" for r in g)
        lines.append(f"{key[0]:6s} {key[1]:10s} n={len(g)} | |lambda|: {mags} | deg: {degs}\n"
                     f"{'':18s}{acc_s}")
    text = "\n".join(lines)
    with open(os.path.join(OUT, "stage1b_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for key, g in groups.items():
        if key[0] == "fixed":
            continue
        lab = key[1] if key[0] == "length" else f"L=32 + {key[1]} lock"
        ax.scatter([abs(r["pole_deg"]) for r in g], [r["pole_mag"] for r in g], label=lab, s=30)
    ax.scatter([TARGET_DEG], [1.0], marker="*", s=200, color="black", label="target (120 deg, 1)")
    ax.set_xlabel("token-1 pole angle (deg)")
    ax.set_ylabel("|pole|")
    ax.set_title("Where the learned pole ends up")
    ax.legend(fontsize=7)
    ax = axes[1]
    for key, g in groups.items():
        if key[0] != "length":
            continue
        for r in g:
            if "trace" in r:
                tr = r["trace"]
                ax.plot([t[0] for t in tr], [abs(abs(t[2]) - TARGET_DEG) for t in tr], alpha=0.7,
                        label=f"{key[1]} seed {r['seed']}")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("|angle - 120| (deg)")
    ax.set_title("Angle error during training")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage1b_poles.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["fixed", "length", "reg", "summary"], required=True)
    p.add_argument("--train-len", type=int, default=32)
    p.add_argument("--eval-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--fixed-steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=None, help="run only this seed")
    p.add_argument("--reg", choices=["mag", "periodic"], default=None)
    p.add_argument("--reg-w", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.exp == "summary":
        summary()
        return
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke:
        args.steps, args.fixed_steps, args.seeds, args.eval_len = 40, 40, 1, 200
    if args.exp == "fixed":
        tag = "fixed"
        results = run_fixed(args, device)
    elif args.exp == "length":
        tag = f"length{args.train_len}" + (f"_s{args.seed}" if args.seed is not None else "")
        results = run_learn(args, device, "length")
    else:
        tag = f"reg_{args.reg}"
        results = run_learn(args, device, "reg", reg=args.reg)
    if args.smoke:
        tag = "smoke_" + tag
    with open(os.path.join(OUT, f"stage1b_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
