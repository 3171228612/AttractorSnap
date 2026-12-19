"""Stage 7e: how much of the long-range failure does each kind of correction remove? (no training)

Saved stage-7 models trained WITHOUT any snap (variant none). At test time, every 32 tokens:

  base      nothing
  key       S <- S E E^T                      keep what the read keys can see (linear)
  both      S <- F F^T S E E^T                keep the part the output reads (linear); removes the random walk
  both+norm as both, then rescale F^T S E to the Frobenius norm it has at position 32
            (no codebook). THIS ONE IS A DESIGN ERROR, kept for the record: the states are not on a sphere
            around the origin (the norm at position 32 varies by 22-25% between states), so it distorts them.
  maha      the rescaling of both+maha applied to z = F^T S E only; everything else in S is left as it is
            (the random walk stays):  S <- S + F (z' - z) E^T
  both+maha as both, then rescale around the centre: z <- w + (z - w) * sqrt(r / d), w = mean of z = F^T S E at
            position 32, C = its covariance, d = (z - w)^T C^+ (z - w), r = rank of C. For an exact group orbit
            C is invariant under the group, so d is the same (= r) for every state: the orbit lies on that
            ellipsoid. No codebook; removes the decay towards the centre, not the error along the ellipsoid.

E, F as in stage 7b (key-side observability, value-side output sensitivity; eigenvalues > 10% of the largest).
What is left after "both+norm" is the error in the angles, which only a snap to codewords removes
(stage 7b, variant z: trained with the snap).

Run:  python stage7e_linear.py a5 a5g      -> results/stage7e_{group}.json
      python stage7e_linear.py --summary
"""

import glob
import json
import os
import sys

import torch
import torch.nn as nn

import stage7_a5 as s7
import stage7b_obs as s7b
from stage1_eigen import OUT

BUCKETS = [(0, 128), (128, 512), (512, 2048), (2048, 8192)]
MODES = ["base", "key", "both", "both+norm", "maha", "both+maha"]


class Linear(nn.Module):
    active = True

    def __init__(self, E, F_, mode, norm, w=None, Cinv=None, r=None):
        super().__init__()
        self.E, self.F, self.mode, self.norm, self.w, self.Cinv, self.r = E, F_, mode, norm, w, Cinv, r

    def forward(self, S):
        idx = torch.zeros(len(S), dtype=torch.long, device=S.device)
        if self.mode == "key":
            return (S @ self.E) @ self.E.T, S.new_zeros(()), idx
        z = self.F.T @ S @ self.E
        if self.mode == "both+norm":
            z = z * (self.norm / z.flatten(1).norm(dim=1).clamp(min=1e-6))[:, None, None]
        if self.mode in ("both+maha", "maha"):
            y = z.flatten(1) - self.w
            d = ((y @ self.Cinv) * y).sum(1).clamp(min=1e-9)
            z_new = (self.w + y * (self.r / d).sqrt()[:, None]).view_as(z)
            if self.mode == "maha":
                return S + self.F @ (z_new - z) @ self.E.T, S.new_zeros(()), idx
            z = z_new
        return self.F @ z @ self.E.T, S.new_zeros(()), idx


@torch.no_grad()
def one(group, path, device):
    seed = int(path[-4])
    ck = torch.load(path, map_location=device)
    a = ck["args"]
    task = s7.Task(group, a["tokens"], device)
    net = s7.GroupNet(task.n_tok, task.n_state, n_h=a["n_h"], d_k=a["d_k"], d_v=a["d_k"], width=a["width"]).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    ev, evec = s7b.observability(net, task)
    gv, gvec = s7b.value_sensitivity(net, task)
    rk, rv = int((ev > 0.1 * ev[0]).sum()), int((gv > 0.1 * gv[0]).sum())
    E, F_ = evec[:, :rk], gvec[:, :rv]
    # norm of the readable block after 32 tokens
    T, B, _ = net.token_maps()
    gen = torch.Generator(device=device).manual_seed(999)
    x, _ = task.batch(2048, 32, gen)
    S = T.new_zeros(len(x), net.A.d_v, net.A.d_k)
    for i in range(32):
        S = S @ T[x[:, i]] + B[x[:, i]]
    z32 = (F_.T @ S @ E).flatten(1)
    zn = z32.norm(dim=1)
    w = z32.mean(0)
    cev, cvec = torch.linalg.eigh((z32 - w).T @ (z32 - w) / len(z32))
    keep = cev > 1e-3 * cev[-1]
    Cinv = (cvec[:, keep] / cev[keep]) @ cvec[:, keep].T
    d32 = (((z32 - w) @ Cinv) * (z32 - w)).sum(1)
    row = {"group": group, "seed": seed, "rank": [rk, rv], "norm32_mean": zn.mean().item(), "norm32_std": zn.std().item(),
           "maha_rank": int(keep.sum()), "maha32_mean": d32.mean().item(), "maha32_std": d32.std().item()}
    gen = torch.Generator(device=device).manual_seed(80_000 + seed)
    x, ys = task.batch(64, 8192, gen)
    for mode in MODES:
        corr = None if mode == "base" else Linear(E, F_, mode, zn.mean(), w, Cinv, float(keep.sum()))
        c = s7.forward(net, corr, x, 32 if corr else 0)[0].argmax(-1) == ys
        row[mode] = {"perfect": c.all(1).float().mean().item(), "errors_per_seq": (~c).sum(1).float().mean().item(),
                     "acc": {f"{p + 1}-{q}": c[:, p:q].float().mean().item() for p, q in BUCKETS}}
    print(json.dumps(row), flush=True)
    return row


def summary():
    lines = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage7e_*.json"))):
        with open(f, encoding="utf-8") as fh:
            rows = json.load(fh)
        lines.append(f"== {rows[0]['group']} (none models, seeds {[r['seed'] for r in rows]}), ranks {[r['rank'] for r in rows]}")
        for mode in MODES:
            lines.append(f"  {mode:10s} fully correct @8192: " + " ".join(f"{r[mode]['perfect']:.2f}" for r in rows)
                         + "   acc 513-2048: " + " ".join(f"{r[mode]['acc']['513-2048']:.3f}" for r in rows)
                         + "   acc 2049-8192: " + " ".join(f"{r[mode]['acc']['2049-8192']:.4f}" for r in rows)
                         + "   errors per sequence: " + " ".join(f"{r[mode]['errors_per_seq']:.1f}" for r in rows))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage7e_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    if "--summary" in sys.argv:
        return summary()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for group in [a for a in sys.argv[1:] if not a.startswith("-")]:
        rows = [one(group, p, device) for p in sorted(glob.glob(os.path.join(OUT, "models", f"stage7_{group}_none_s[0-9].pt")))]
        with open(os.path.join(OUT, f"stage7e_{group}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
