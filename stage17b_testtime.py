"""Stage 17b: snapping at test time only, with many codewords (nothing is trained).

Found by accident in the smoke run for S5: with 1024 codewords per head, the snap on the untrained model
already holds the state. Stage 13 (level B, S3) had concluded that test-time snapping fails there, but it
had used 16 - 64 codewords. This script repeats the test-time snap with different codebook sizes.

Heads and directions: every head with a direction above 10% of the model's largest movement eigenvalue
(the "all" rule of stage 16); codewords from k-means on sequences of the training length with dense reveals.

Run:  python stage17b_testtime.py B 0 1 2 --M 32 256 1024 [--nseq 96]
      python stage17b_testtime.py --summary
"""

import argparse
import json
import os

import torch

from stage13b_find import load
from stage13c_snap import fit
from stage15_snaptrain import DENSE, TrainSnap
from stage16_labelfree import MultiSnap, full_report
from stage1_eigen import OUT

PATH = os.path.join(OUT, "stage17b_testtime.json")


def read():
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def brief(d):
    return (f"in range {d['in_range']['var_acc']:.3f} | 8192 dense: var {d['dense_8192']['var_acc']:.3f} reg {d['dense_8192']['reg_acc']:.3f}"
            f" | 8192/64 {d['8192_64']['acc']:.3f} | 32768/512 {d['32768_512']['acc']:.3f} (all correct {d['32768_512']['all_correct']:.2f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", nargs="?")
    p.add_argument("seeds", nargs="*", type=int)
    p.add_argument("--M", type=int, nargs="+", default=[32, 256, 1024])
    p.add_argument("--nseq", type=int, default=96)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        for k, v in sorted(read().items(), key=lambda kv: (kv[0].split("_")[0], int(kv[0].split("_")[1][1:]), int(kv[0].split("_")[2][1:]))):
            print(f"{k:16s} {brief(v['report'])}  [{v['heads']} heads, {v['dims']} directions]")
        raise SystemExit
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in a.seeds:
        net, task = load(a.variant, seed, dev)
        if f"{a.variant}_s{seed}_M0" not in read():
            out = read()
            out[f"{a.variant}_s{seed}_M0"] = {"report": full_report(net, task, None, seed), "heads": 0, "dims": 0}
            with open(PATH, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
            print(f"{a.variant} seed {seed} no snap: {brief(out[f'{a.variant}_s{seed}_M0']['report'])}", flush=True)
        for M in a.M:
            task.spacings = DENSE
            only = {(li, hd) for li, layer in enumerate(net.layers) for hd in range(layer.H)}
            c, inf = fit(net, task, M=M, seed=seed, only=only, ref="model", nseq=a.nseq)
            corrs = []
            for li, layer in enumerate(net.layers):
                here = [TrainSnap(layer.H, hd, sp["Ec"], sp["codes"]).to(dev).eval() for hd, sp in (c[li].specs.items() if c[li] is not None else [])]
                corrs.append(MultiSnap(here).to(dev) if here else None)
            res = {"report": full_report(net, task, corrs, seed), "heads": len(inf), "dims": sum(i["control_dims"] for i in inf),
                   "codewords": [i["codewords"] for i in inf], "nseq": a.nseq}
            out = read()
            out[f"{a.variant}_s{seed}_M{M}"] = res
            with open(PATH, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
            print(f"{a.variant} seed {seed} M {M:4d}: {brief(res['report'])}", flush=True)
            del c, corrs
            torch.cuda.empty_cache()
