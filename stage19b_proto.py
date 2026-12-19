"""Stage 19, step 2: per-state prototypes of the whole memory of the state heads (uses labels; diagnosis / upper bound).

Prototypes: mean memory at command ends per true state (120 states), per head, on traces of the training regime
(64 commands, spacing 8). Measured on held-out in-range traces and on long traces, per block of 64 commands:
distance to the prototype of the true state and to the nearest prototype (as a fraction of the in-range variance),
and whether the nearest prototype is the true state. Intervention: at the end of every `--every`-th command the whole
memory of the state heads is replaced by the nearest prototype (distances summed over the heads). No training.

Run (inside WSL):  python stage19b_proto.py 0 --name sw --task swap --state-heads 10:6 12:6 12:7 14:6
"""
import argparse
import itertools
import json
import os
import numpy as np
import torch
import stage18_official as s18
from stage18_official import NV, OUT, make_batch
from stage18b_snap import cuts_for, run_pieces

PERMS = {p: i for i, p in enumerate(itertools.permutations(range(NV)))}


def sid(st):  # (..., 5) value index of each variable -> state id 0..119
    return np.array([PERMS[tuple(r)] for r in st.reshape(-1, NV)]).reshape(st.shape[:-1])


def grab_heads(cache, heads):
    return torch.stack([cache[li]["recurrent_state"][:, h].float().flatten(1) for li, h in heads], 1)  # (B, heads, 16384)


@torch.no_grad()
def stream(net, heads, L, S, n_seq, seed, fn, every=1, batch=16):
    """fn(mem (B, heads, D), state ids (B,), command number) at every command end."""
    rng = np.random.default_rng(seed)
    for _ in range(0, n_seq, batch):
        xb, _, st, cmd_of = make_batch(batch, L, S, rng)
        cuts = cuts_for(xb[0], "cmd", every)
        cmds = [cmd_of[q - 1] for q in cuts if 0 < q < xb.shape[1]]
        ids = sid(st)
        run_pieces(net, torch.from_numpy(xb).cuda(), cuts, lambda cache, n: fn(grab_heads(cache, heads), torch.from_numpy(ids[:, cmds[n] - 1]).cuda(), cmds[n]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--state-heads", nargs="+", required=True)
    p.add_argument("--every", type=int, nargs="+", default=[1, 8])
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 64])
    p.add_argument("--long", type=int, default=512)
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    heads = [tuple(int(z) for z in h.split(":")) for h in a.state_heads]
    H, D = len(heads), 128 * 128

    # prototypes
    sums, cnt = torch.zeros(H, 120, D, device="cuda"), torch.zeros(120, device="cuda")
    tot, tot2, n_all = torch.zeros(H, D, device="cuda"), torch.zeros(H, device="cuda"), 0

    def acc(mem, ids, c):
        global n_all
        sums.index_add_(1, ids, mem.transpose(0, 1))
        cnt.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float))
        tot.add_(mem.sum(0))
        tot2.add_(mem.pow(2).sum((0, 2)))
        n_all += len(ids)
    stream(net, heads, 64, 8, 256, 61, acc)
    proto = sums / cnt.clamp(min=1)[None, :, None]
    var = tot2 / n_all - (tot / n_all).pow(2).sum(1)  # total in-range variance per head
    print(f"prototypes from {n_all} command ends; states seen {int((cnt > 0).sum())}, fewest samples {int(cnt.min())}", flush=True)

    def measure(L, n_seq, seed, label):
        nb = L // 64
        d_true, d_near, hit, joint, n = [torch.zeros(nb, H) for _ in range(3)] + [torch.zeros(nb), torch.zeros(nb)]

        def fn(mem, ids, c):
            b = (c - 1) // 64
            d = torch.stack([torch.cdist(mem[:, h], proto[h]).pow(2) for h in range(H)], 1)  # (B, H, 120)
            d_true[b] += (d.gather(2, ids[:, None, None].expand(-1, H, 1)).squeeze(2) / var).sum(0).cpu()
            d_near[b] += (d.min(2).values / var).sum(0).cpu()
            hit[b] += (d.argmin(2) == ids[:, None]).float().sum(0).cpu()
            joint[b] += ((d / var[None, :, None]).sum(1).argmin(1) == ids).float().sum().cpu()
            n[b] += len(ids)
        stream(net, heads, L, 8, n_seq, seed, fn)
        print(f"-- {label}: per block of 64 commands")
        for h, (li, hh) in enumerate(heads):
            print(f"L{li}H{hh}  distance to true prototype / variance: " + " ".join(f"{v:.3f}" for v in (d_true[:, h] / n).tolist())
                  + "  | to nearest: " + " ".join(f"{v:.3f}" for v in (d_near[:, h] / n).tolist())
                  + "  | nearest is the true state: " + " ".join(f"{v:.3f}" for v in (hit[:, h] / n).tolist()), flush=True)
        print("all heads together, nearest is the true state: " + " ".join(f"{v:.3f}" for v in (joint / n).tolist()), flush=True)

    measure(64, 64, 62, "held-out traces of the training regime (64 commands)")
    measure(a.long, 32, 63, f"long traces ({a.long} commands, spacing 8)")

    # intervention
    def snap(cache, n):
        mem = grab_heads(cache, heads)
        d = torch.stack([torch.cdist(mem[:, h], proto[h]).pow(2) / var[h] for h in range(H)], 1).sum(1)
        j = d.argmin(1)
        for h, (li, hh) in enumerate(heads):
            st = cache[li]["recurrent_state"]
            st[:, hh] = proto[h, j].view(-1, 128, 128).to(st.dtype)

    res = {}
    with torch.no_grad():
        for every in a.every:
            for L in a.lengths:
                for S in a.spacings:
                    rg, oks = np.random.default_rng(1234 + 1000 * L + S), []
                    for i in range(0, 64, 16):
                        xb, ans, _, _ = make_batch(16, L, S, rg)
                        x = torch.from_numpy(xb).cuda()
                        pred, _ = run_pieces(net, x, cuts_for(xb[0], "cmd", every), snap)
                        oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
                    ok = torch.cat(oks)
                    res[f"{every}_{L}_{S}"] = [ok.mean().item(), ok[:, -1].mean().item(), ok.all(1).float().mean().item()]
                    print(f"whole-memory snap every {every} commands  {L:5d} commands, spacing {S:3d}: mean {ok.mean():.3f}  final {ok[:, -1].mean():.3f}  all correct {ok.all(1).float().mean():.2f}", flush=True)
    with open(os.path.join(OUT, f"stage19b{a.name}_proto_s{a.seed}.json"), "w") as fh:
        json.dump(res, fh)
