"""Stage 19, step 1: interchange of memories between a long trace P and a short trace Q (no training).

P: N commands with a print after every 8th, stopped after the print that follows command N. Q: 24 commands
(training regime), unrelated state. The memories of a chosen set of heads are taken from Q, the rest from P; then the
model reads the next 8 commands of P and one print. "follows P": the answer is the value under P's true state;
"follows Q": the value under Q's state pushed through the same 8 commands.

Run (inside WSL):  python stage19_patch.py 0 --name sw --task swap --state-heads 10:6 12:6 12:7 14:6
"""
import argparse
import copy
import json
import os
import numpy as np
import torch
import stage18_official as s18
from stage18_official import NV, OUT, T_DIG, T_VAR, make_batch


def run(net, x, cache=None, piece=2048):
    preds = []
    for t in range(0, x.shape[1], piece):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(input_ids=x[:, t:t + piece], past_key_values=cache, use_cache=True)
        preds.append(out.logits.argmax(-1))
        cache = out.past_key_values
    return torch.cat(preds, 1), cache


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--state-heads", nargs="+", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[56, 120, 248, 504])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--donor", type=int, default=24)
    p.add_argument("--groups", nargs="*", default=["0-7", "8-11", "12-17"], help="layer ranges of the other heads, exchanged one at a time")
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    nl, nh = len(net.model.layers), 8
    state = torch.zeros(nl, nh, dtype=torch.bool)
    for h in a.state_heads:
        state[int(h.split(":")[0]), int(h.split(":")[1])] = True
    conds = {"none": torch.zeros_like(state), "all": torch.ones_like(state), "state heads": state, "other heads": ~state}
    for g in a.groups:
        lo, hi = (int(z) for z in g.split("-"))
        m = ~state
        m[:lo] = False
        m[hi + 1:] = False
        conds[f"other heads, layers {g}"] = m
    res = {}
    with torch.no_grad():
        for N in a.lengths:
            rng = np.random.default_rng(900 + N)
            hits = {c: [[], []] for c in conds}
            for _ in range(0, a.n, 16):
                xb, ans, st, _ = make_batch(16, N + 8, 8, rng)
                qb, _, sq, _ = make_batch(16, a.donor, 8, rng)
                x = torch.from_numpy(xb).cuda()
                cut = int(ans[-2]) + 2  # after the newline of the print that follows command N
                var = xb[:, ans[-1] - 1] - T_VAR  # the variable printed at the end
                s_cut, s_end, s_q = st[:, N - 1], st[:, N + 7], sq[:, -1]
                assert (T_DIG + s_end[np.arange(16), var] == xb[:, ans[-1]]).all()
                # the 8 commands act as new[i] = old[pi[i]]; pi from P's states, then applied to Q's state
                pi = np.stack([[int(np.where(s_cut[b] == s_end[b, i])[0][0]) for i in range(NV)] for b in range(16)])
                ans_p = torch.from_numpy(xb[:, ans[-1]])
                ans_q = torch.from_numpy(T_DIG + s_q[np.arange(16), pi[np.arange(16), var]])
                _, cp = run(net, x[:, :cut])
                _, cq = run(net, torch.from_numpy(qb).cuda())
                for c, m in conds.items():
                    cache = copy.deepcopy(cp)
                    for li in range(nl):
                        if m[li].any():
                            sel = m[li].cuda()
                            cache[li]["recurrent_state"][:, sel] = cq[li]["recurrent_state"][:, sel]
                    pred, _ = run(net, x[:, cut:], cache)
                    out = pred[:, ans[-1] - 1 - cut].cpu()
                    hits[c][0].append((out == ans_p).float())
                    hits[c][1].append((out == ans_q).float())
            for c in conds:
                fp, fq = torch.cat(hits[c][0]).mean().item(), torch.cat(hits[c][1]).mean().item()
                res[f"{N}|{c}"] = [fp, fq]
                print(f"N {N:4d}  {c:28s} ({int(conds[c].sum()):3d} heads from Q): follows P {fp:.3f}   follows Q {fq:.3f}", flush=True)
    with open(os.path.join(OUT, f"stage19{a.name}_patch_s{a.seed}.json"), "w") as fh:
        json.dump(res, fh)
