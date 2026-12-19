"""Stage 14: how do trained models use the answers that are fed back to them?

Test on saved stage-13 models, no training. After a normal prefix of P tokens the sequence continues with

    print(v)  ANSWER  print(q)  ?

where ANSWER is either the true value u of variable v (control) or a false value w (lie), and q is
  v  the same variable again:           truth u,  following the lie gives w;
  x  the variable that really holds w:  truth w,  a belief updated to a valid permutation gives u;
  y  the third variable:                truth unchanged either way.
The model's answer at "?" is classified as truth / follows-the-lie / other. A model that tracks the
state by itself answers the truth; a model that corrects its state from revealed answers follows the lie,
and if it keeps a consistent permutation it also changes its answer for x.

Run:  python stage14_reveals.py none:0,1,2,3,4 L512:0,1,2 S2048:0,1,2 lstm:0,1,2 B:0,1,2,3,4 lstmB:0,1,2
"""

import json
import os
import sys

import torch

import stage13_repl as s13
from stage13b_find import load
from stage1_eigen import OUT

N = 512


def build_a(task, P, gen):
    x, state, _, _ = task.batch(N, P, gen)
    last = x[:, -1]
    head = ((last >= task.t_pv) & (last < task.t_pv + task.n_var)) | ((last >= task.t_pr) & (last < task.t_pr + task.n_reg)) | (last == task.t_hash)
    x[:, -1] = torch.where(head, torch.full_like(last, task.t_set), last)  # no half command at the cut
    return x, state[:, -1], torch.full((N,), P, device=x.device)


def build_b(task, P, gen):
    x, st, _, _ = task.batch(N, P, gen)
    pos = torch.arange(P, device=x.device).expand(N, P)
    e = torch.where(task.is_end, pos, torch.full_like(pos, -1)).max(1).values  # last statement end
    return x, st[torch.arange(N, device=x.device), e], e + 1


@torch.no_grad()
def lie_test(net, task, P, seed):
    dev, n = task.device, task.n_var
    is_b = isinstance(task, s13.ReplTaskB)
    gen = torch.Generator(device=dev).manual_seed(140_000 + seed + P)
    x, st, cut = (build_b if is_b else build_a)(task, P, gen)
    rows = torch.arange(N, device=dev)
    v = torch.randint(0, n, (N,), device=dev, generator=gen)
    u = task.val[st, v]
    w = (u + torch.randint(1, n, (N,), device=dev, generator=gen)) % n
    xv = (task.val[st] == w[:, None]).float().argmax(1)
    yv = 3 - v - xv
    t = task.val[st, yv]
    res = {}
    for cond, ans in (("control", u), ("lie", w)):
        for qname, q, truth, alt in (("same", v, u, w), ("holder", xv, w, u), ("third", yv, t, t)):
            if is_b:
                nl = torch.zeros_like(v)
                c = lambda z: torch.full_like(v, z)
                tail = torch.stack([c(task.b_print), c(task.b_lp), task.b_var + v, c(task.b_rp), nl, task.b_dig + ans, nl,
                                    c(task.b_print), c(task.b_lp), task.b_var + q, c(task.b_rp), nl], 1)
                dig = task.b_dig
            else:
                tail = torch.stack([task.t_pv + v, task.t_av + ans, task.t_pv + q], 1)
                dig = task.t_av
            k = tail.shape[1]
            full = torch.zeros(N, P + 32, dtype=torch.long, device=dev)
            full[:, :P] = x
            idx = cut[:, None] + torch.arange(k, device=dev)
            full[rows[:, None].expand(N, k), idx] = tail
            keep = torch.arange(P + 32, device=dev)[None] < (cut + k)[:, None]
            full = torch.where(keep, full, torch.zeros_like(full) if is_b else torch.full_like(full, task.t_set))
            logits = torch.cat([net(full[i:i + 128]) for i in range(0, N, 128)])
            pred = logits[rows, cut + k - 1].argmax(-1)
            res[f"{cond}_{qname}"] = {"truth": (pred == dig + truth).float().mean().item(),
                                      "alt": (pred == dig + alt).float().mean().item() if qname != "third" else None}
    return res


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(OUT, "stage14_lie.json")
    out = {}
    if os.path.exists(path):  # keep the models evaluated earlier
        with open(path, encoding="utf-8") as fh:
            out = json.load(fh)
    for spec in sys.argv[1:]:
        variant, seeds = spec.split(":")
        for seed in map(int, seeds.split(",")):
            net, task = load(variant, seed, dev)
            task.spacings = s13.SPACINGS  # the same prefixes for every model: dense reveals
            lengths = (480, 2016) if isinstance(task, s13.ReplTaskB) else (96, 2016)
            out[f"{variant}_{seed}"] = {str(P): lie_test(net, task, P, seed) for P in lengths}
            for P in lengths:
                r = out[f"{variant}_{seed}"][str(P)]
                print(f"{variant:6s} seed {seed}  prefix {P:5d} | true answer fed: same {r['control_same']['truth']:.3f}  holder {r['control_holder']['truth']:.3f}  third {r['control_third']['truth']:.3f}"
                      f" | false answer fed: same var -> truth {r['lie_same']['truth']:.3f} / lie {r['lie_same']['alt']:.3f};  holder -> truth {r['lie_holder']['truth']:.3f} / swapped {r['lie_holder']['alt']:.3f};"
                      f"  third -> truth {r['lie_third']['truth']:.3f}", flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
