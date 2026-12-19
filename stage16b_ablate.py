"""Stage 16b: which snapped head matters? (on the saved "all" models of stage16_labelfree.py; nothing is trained)

For every snapped head: switch only its snap on, or only its snap off, and measure the variable answers on
long sequences with sparse reveals (computed from the token stream alone, no state labels).
Label-free rule tested here: the head whose snap alone gives the highest accuracy at 8192 tokens, spacing 64.
For that head the test at 32,768 tokens, spacing 512, is also run with only its snap on.

Run:  python stage16b_ablate.py [seeds ...] [--variant B]
"""

import json
import os
import sys

import torch

import stage13_repl as s13
from stage13b_find import load
from stage13d_spacing import answers
from stage15_snaptrain import DENSE, K, TrainSnap
from stage16_labelfree import MultiSnap
from stage1_eigen import OUT


def load16(which, seed, device, variant="B"):
    net, task = load(variant, seed, device)
    ck = torch.load(os.path.join(OUT, "models", f"stage16_{which}_{variant}_s{seed}.pt"), map_location=device)
    net.load_state_dict(ck["net"])
    snaps = [(li, hd, TrainSnap(net.layers[li].H, hd, sd["Ec"], sd["codes"]).to(device).eval()) for li, hd, sd in ck["snaps"]]
    corrs = [MultiSnap([s for l, _, s in snaps if l == li]) if any(l == li for l, _, _ in snaps) else None for li in range(len(net.layers))]
    net.eval()
    return net, task, corrs, snaps


@torch.no_grad()
def measure(net, task, corrs, seed, long=False):
    r = {"8192_64": answers(net, task, 8192, 64, corrs, K)["acc"]}
    task.spacings = DENSE
    ev = s13.evaluate(net, task, seed, (8192,), corrs, K)["8192"]
    r["dense_var"], r["dense_reg"] = ev["var_acc"], ev["reg_acc"]
    if long:
        a = answers(net, task, 32768, 512, corrs, K)
        r["32768_512"], r["32768_512_all_correct"] = a["acc"], a["all_correct"]
    return r


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--variant", default="B")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # seeds 0 - 4 of variant B were written to stage16b_ablate.json (first run); from stage 17 on: one file per model
    for seed in a.seeds:
        net, task, corrs, snaps = load16("all", seed, dev, a.variant)

        def setup(on):
            for i, (_, _, s) in enumerate(snaps):
                s.active = i in on

        n = len(snaps)
        setup(set(range(n)))
        res = {"all_on": measure(net, task, corrs, seed, long=True)}
        setup(set())
        res["all_off"] = measure(net, task, corrs, seed)
        for i, (li, hd, _) in enumerate(snaps):
            setup({i})
            res[f"only_L{li}H{hd}"] = measure(net, task, corrs, seed)
            setup(set(range(n)) - {i})
            res[f"without_L{li}H{hd}"] = measure(net, task, corrs, seed)
        pick = max(range(n), key=lambda i: res[f"only_L{snaps[i][0]}H{snaps[i][1]}"]["8192_64"])
        name = f"L{snaps[pick][0]}H{snaps[pick][1]}"
        setup({pick})
        res[f"only_{name}"] = measure(net, task, corrs, seed, long=True)
        res["picked"] = name
        print(f"== {a.variant} seed {seed}: picked {name}")
        for k, v in res.items():
            if k != "picked":
                print(f"   {k:16s} 8192/64 {v['8192_64']:.4f}  dense 8192 var {v['dense_var']:.4f} reg {v['dense_reg']:.4f}"
                      + (f"  32768/512 {v['32768_512']:.4f} (all correct {v['32768_512_all_correct']:.2f})" if "32768_512" in v else ""), flush=True)
        with open(os.path.join(OUT, f"stage16b_{a.variant}_s{seed}.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
