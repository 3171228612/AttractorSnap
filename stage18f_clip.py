"""Stage 18f: causal test of the norm growth found in stage 18e (no training, no labels).

Every head gets a cap: the q-quantile of the Frobenius norm of its memory at command ends on traces of the training
regime (64 commands, spacing 8). At test time, at the end of every permutation command, a memory above its cap is
scaled back to the cap. Evaluated on the same traces as stage18_official.evaluate.

Run (inside WSL):  python stage18f_clip.py 0 --name sw --task swap
"""
import argparse
import json
import os
import numpy as np
import torch
import stage18_official as s18
from stage18_official import OUT, make_batch
from stage18b_snap import cuts_for, run_pieces


def norms(cache, nl):
    return torch.stack([cache[li]["recurrent_state"].float().flatten(2).norm(dim=-1) for li in range(nl)], 1)  # (B, layers, heads)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--q", type=float, default=0.95)
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--spacings", type=int, nargs="+", default=[8, 16])
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    nl = len(net.model.layers)
    rng, seen = np.random.default_rng(41), []
    with torch.no_grad():
        for _ in range(4):
            xb = make_batch(16, 64, 8, rng)[0]
            run_pieces(net, torch.from_numpy(xb).cuda(), cuts_for(xb[0], "cmd", 1), lambda cache, n: seen.append(norms(cache, nl)))
        cap = torch.quantile(torch.cat(seen).flatten(0, 0), a.q, dim=0)  # (layers, heads)
        clipped = []

        def clip(cache, n):
            f = (cap / norms(cache, nl).clamp(min=1e-8)).clamp(max=1.0)  # (B, layers, heads)
            clipped.append((f < 1).float().mean().item())
            for li in range(nl):
                st = cache[li]["recurrent_state"]
                st.mul_(f[:, li, :, None, None].to(st.dtype))

        res = {}
        for L in a.lengths:
            for S in a.spacings:
                rg = np.random.default_rng(1234 + 1000 * L + S)
                oks = []
                clipped.clear()
                for i in range(0, 64, 16):
                    xb, ans, _, _ = make_batch(16, L, S, rg)
                    x = torch.from_numpy(xb).cuda()
                    pred, _ = run_pieces(net, x, cuts_for(xb[0], "cmd", 1), clip)
                    oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
                ok = torch.cat(oks)
                res[f"{L}_{S}"] = {"mean": ok.mean().item(), "final": ok[:, -1].mean().item(), "all_correct": ok.all(1).float().mean().item(),
                                   "clipped": float(np.mean(clipped))}
                print(f"clip q{a.q}  {L:5d} commands, spacing {S:3d}: mean {ok.mean():.3f}  final {ok[:, -1].mean():.3f}  "
                      f"all correct {ok.all(1).float().mean():.2f}  (head-states scaled back: {np.mean(clipped):.2f})", flush=True)
    with open(os.path.join(OUT, f"stage18f{a.name}_clip_q{a.q}_s{a.seed}.json"), "w") as fh:
        json.dump(res, fh)
