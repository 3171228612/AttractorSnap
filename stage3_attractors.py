"""Stage 3: can the memory learn its own attractors (no task knowledge)?

Same DeltaNet memory as stage 1 (mod3, poles in (-1,1), 2 Householder steps). Every K tokens a
learned corrector maps the whole state S (d_v x d_k) to a new state. Nobody tells it how many
legal states exist or where they are.

Variants
  none   no corrector (baseline)
  vq32   every 32 tokens: hard snap to the nearest of M=8 learned codewords
         (forward = codeword; gradient straight through to S and to the codeword;
          VQ-VAE codebook + commitment losses)
  hop32  every 32 tokens: soft snap, S <- sum_m softmax(-beta * |S - c_m|^2) c_m
         (a modern-Hopfield cleanup step; beta is learned; used as is at test time)
  mlp32  every 32 tokens: S <- S + MLP(S)   (generic nonlinearity, no codebook)
  vq1    hard snap after every token (dense; close to State-Regularized RNNs, 2019)

Training (3000 steps, batch 256, AdamW 3e-3, warmup + cosine):
  steps 0-999     length 32, no corrector (the linear memory learns the task inside one chunk)
  step 1000       codewords <- k-means of states at multiples of K (length-32 runs)
  steps 1000-2999 length 128 with the corrector, trained end to end

Evaluation: length 2048 (test K = K, K/2, 2K), length 8192, code usage and purity
(does each codeword stand for one count mod 3?), and recovery from a state perturbation
(noise of relative size r added after token 40; accuracy on tokens 41-64 and 65-128).

Run:  python stage3_attractors.py --run vq32:0      (one variant, one seed)
      python stage3_attractors.py --summary          (table + figure from all results)
      python stage3_attractors.py --run vq32:0 --smoke
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage1_eigen import OUT, DeltaNetLayer, make_batch
from stage2_correction import token1_angle_err

VARIANTS = {
    "none": ("none", 32),
    "vq32": ("vq", 32),
    "hop32": ("hop", 32),
    "mlp32": ("mlp", 32),
    "vq1": ("vq", 1),
}
NOISE = [0.05, 0.1, 0.2, 0.5, 1.0]


class Corrector(nn.Module):
    def __init__(self, kind, d_v, d_k, M):
        super().__init__()
        self.kind, self.active = kind, False
        self.codes = nn.Parameter(torch.zeros(M, d_v, d_k))
        self.log_beta = nn.Parameter(torch.zeros(()))
        if kind == "mlp":
            D = d_v * d_k
            self.mlp = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, D))
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, S):
        """Return (corrected state, auxiliary loss, chosen codeword or None)."""
        if self.kind == "mlp":
            return S + self.mlp(S.flatten(1)).view_as(S), S.new_zeros(()), None
        d2 = ((S[:, None] - self.codes[None]) ** 2).sum((-1, -2))  # (b, M)
        j = d2.argmin(1)
        if self.kind == "vq":
            C = self.codes[j]
            scale = (self.codes.detach() ** 2).mean() + 1e-8
            aux = (0.25 * ((S - C.detach()) ** 2).mean() + ((S.detach() - C) ** 2).mean()) / scale
            return C + S - S.detach(), aux, j
        w = torch.softmax(-self.log_beta.exp() * d2, 1)
        return torch.einsum("bm,mvk->bvk", w, self.codes), S.new_zeros(()), j


def delta_step(model, S, k, v, beta, i):
    for h in range(model.n_h):
        kt, vt = k[:, i, h], v[:, i, h]
        Sk = torch.einsum("bvk,bk->bv", S, kt)
        S = S - beta[:, i, h, None, None] * torch.einsum("bv,bk->bvk", Sk - vt, kt)
    return S


def run(model, corr, x, K, noise=None, collect=False):
    """noise = (after_token_index, relative_size, generator)."""
    k, v, beta, q = model.token_params(model.emb(x))
    b, t = x.shape
    S = k.new_zeros(b, model.d_v, model.d_k)
    outs, aux, n_snap, codes = [], 0.0, 0, []
    use = corr is not None and corr.active
    for i in range(t):
        S = delta_step(model, S, k, v, beta, i)
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, i]))
        if noise is not None and i == noise[0]:
            z = torch.randn(S.shape, device=S.device, generator=noise[2])
            z = z / z.norm(dim=(1, 2), keepdim=True) * S.norm(dim=(1, 2), keepdim=True) * noise[1]
            S = S + z
        if use and (i + 1) % K == 0 and i + 1 < t:
            S, a, j = corr(S)
            aux, n_snap = aux + a, n_snap + 1
            if collect and j is not None:
                codes.append((i, j))
    return model.readout(torch.stack(outs, 1)), aux / max(1, n_snap), codes


@torch.no_grad()
def kmeans(X, M, iters=60, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randint(len(X), (1,), device=X.device, generator=g)]
    for _ in range(M - 1):  # k-means++
        d = torch.cdist(X, C).min(1).values ** 2
        C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=g)]])
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for m in range(M):
            if (a == m).any():
                C[m] = X[a == m].mean(0)
    return C


@torch.no_grad()
def init_codebook(model, corr, K, device, seed):
    gen = torch.Generator(device=device).manual_seed(999)
    x, _ = make_batch("mod3", 2048, 32, device, gen)
    k, v, beta, _ = model.token_params(model.emb(x))
    S = k.new_zeros(len(x), model.d_v, model.d_k)
    keep = []
    for i in range(32):
        S = delta_step(model, S, k, v, beta, i)
        if (i + 1) % K == 0:
            keep.append(S.flatten(1).clone())
    X = torch.cat(keep)
    C = kmeans(X, corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    d2 = torch.cdist(C, C) ** 2
    med = d2[~torch.eye(len(C), dtype=torch.bool, device=device)].median()
    corr.log_beta.data.fill_(math.log(10.0 / med.item()))


def acc_buckets(c, ranges):
    return {f"{a + 1}-{b}": c[:, a:b].float().mean().item() for a, b in ranges if b <= c.shape[1]}


@torch.no_grad()
def evaluate(model, corr, K, device, seed, smoke):
    model.eval()
    res = {}
    L1, L2 = (256, 512) if smoke else (2048, 8192)
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    x, y = make_batch("mod3", 256, L1, device, gen)
    for Kt in ([1] if K == 1 else [K // 2, K, 2 * K]):
        logits, _, codes = run(model, corr, x, Kt, collect=(Kt == K))
        c = logits.argmax(-1) == y
        res[f"testK{Kt}"] = {**acc_buckets(c, [(0, 128), (128, 512), (512, 2048)]),
                             "perfect": c.all(1).float().mean().item()}
        if codes:
            M = corr.codes.shape[0]
            cnt = torch.zeros(M, 3, device=device)
            for i, j in codes:
                cnt.index_put_((j, y[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            tot = cnt.sum()
            res["codes_used"] = int((cnt.sum(1) > 0.01 * tot).sum())
            res["purity"] = (cnt.max(1).values.sum() / tot).item()
            res["code_label_counts"] = cnt.long().tolist()
    x8, y8 = make_batch("mod3", 64, L2, device, gen)
    logits, _, _ = run(model, corr, x8, K)
    c = logits.argmax(-1) == y8
    res[f"len{L2}"] = {"acc_last_half": c[:, L2 // 2:].float().mean().item(),
                       "perfect": c.all(1).float().mean().item()}
    xn, yn = make_batch("mod3", 512, 128, device, gen)
    res["noise"] = {}
    for r in NOISE:
        ng = torch.Generator(device=device).manual_seed(7)
        logits, _, _ = run(model, corr, xn, K, noise=(39, r, ng))
        c = logits.argmax(-1) == yn
        res["noise"][str(r)] = {"41-64": c[:, 40:64].float().mean().item(),
                                "65-128": c[:, 64:128].float().mean().item()}
    if corr is not None and corr.kind == "hop":
        res["hop_beta_x_median_d2"] = None
    err, mag = token1_angle_err(model)
    res["angle_err"], res["pole_mag"] = err, mag
    return res


def train_eval(variant, seed, args, device):
    kind, K = VARIANTS[variant]
    torch.manual_seed(seed)
    model = DeltaNetLayer(3, beta_max=2.0, n_h=2).to(device)
    corr = None if kind == "none" else Corrector(kind, model.d_v, model.d_k, args.M).to(device)
    params = list(model.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    total = args.steps1 + args.steps2
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(total):
        if step == args.steps1 and corr is not None:
            if kind in ("vq", "hop"):
                init_codebook(model, corr, K, device, seed)
            corr.active = True
        length = 32 if step < args.steps1 else args.train_len
        x, y = make_batch("mod3", args.batch, length, device, gen)
        logits, aux, _ = run(model, corr, x, K)
        ce = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1))
        loss = ce + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            log.append([step, round(ce.item(), 5), round(float(aux.detach()) if torch.is_tensor(aux) else aux, 5)])
    res = {"variant": variant, "seed": seed, "K": K, "M": args.M, "train_seconds": round(time.time() - t0, 1),
           "train_log": log}
    res.update(evaluate(model, corr, K, device, seed, args.smoke))
    if corr is not None and kind == "hop":
        d2 = torch.cdist(corr.codes.flatten(1), corr.codes.flatten(1)) ** 2
        med = d2[~torch.eye(len(d2), dtype=torch.bool, device=device)].median().item()
        res["hop_beta_x_median_d2"] = corr.log_beta.exp().item() * med
    if not args.smoke:  # keep the weights for later probes (the first stage-3 run did not save them)
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({"model": model.state_dict(), "corr": corr.state_dict() if corr else None,
                    "kind": kind, "K": K},
                   os.path.join(OUT, "models", f"stage3_{variant}_s{seed}.pt"))
    return res


def summary():
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage3_*_s*.json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        K = rs[0]["K"]
        lines.append(f"== {v}  (n={len(rs)})")
        for r in rs:
            m = r[f"testK{K}"]
            n8 = r["len8192"]
            s = (f"  seed {r['seed']}: 1-128 {m['1-128']:.3f}  129-512 {m['129-512']:.3f}  "
                 f"513-2048 {m['513-2048']:.3f}  perfect@2048 {m['perfect']:.2f}  "
                 f"perfect@8192 {n8['perfect']:.2f}  angle err {r['angle_err']:.2f} deg  |pole| {r['pole_mag']:.4f}")
            if "purity" in r:
                s += f"  codes used {r['codes_used']}  purity {r['purity']:.3f}"
            if K > 1:
                s += "  | other test K: " + ", ".join(
                    f"K={kk} perfect {r[f'testK{kk}']['perfect']:.2f}" for kk in (K // 2, 2 * K))
            s += "\n           noise r -> acc 65-128: " + ", ".join(
                f"{rr}:{r['noise'][rr]['65-128']:.2f}" for rr in r["noise"])
            lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage3_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    for xi, v in enumerate(names):
        rs = [r for r in rows if r["variant"] == v]
        K = rs[0]["K"]
        for r in rs:
            axes[0].scatter(xi - 0.12, r[f"testK{K}"]["perfect"], color="C0", s=25)
            axes[0].scatter(xi + 0.12, r["len8192"]["perfect"], color="C3", s=25)
        nz = [float(z) for z in rs[0]["noise"]]
        mean = [sum(r["noise"][str(z)]["65-128"] for r in rs) / len(rs) for z in nz]
        axes[1].plot(nz, mean, "-o", label=v)
    axes[0].scatter([], [], color="C0", label="length 2048")
    axes[0].scatter([], [], color="C3", label="length 8192")
    axes[0].set_xticks(range(len(names)), names)
    axes[0].set_ylabel("fraction of sequences fully correct")
    axes[0].set_title("Long sequences (trained on length 128), one dot per seed")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("noise added after token 40 (relative to |S|)")
    axes[1].set_ylabel("accuracy on tokens 65-128 (mean over seeds)")
    axes[1].set_title("Recovery from a state perturbation")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage3_attractors.png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="variant:seed, e.g. vq32:0")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int, default=8)
    p.add_argument("--steps1", type=int, default=1000)
    p.add_argument("--steps2", type=int, default=2000)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary()
        return
    variant, seed = args.run.split(":")
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = train_eval(variant, int(seed), args, device)
    name = f"stage3_{variant}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log", "code_label_counts")}), flush=True)


if __name__ == "__main__":
    main()
