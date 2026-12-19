"""Stage 13: how do saved level-A models answer when prints (state reveals) are rare?

For every model: accuracy of the variable answers on 64 sequences of length 8192 and 32768 with a fixed
reveal spacing (8, 64, 512), without snapping and, for the delta models, with the test-time snap of
stage13c_snap.py (label-free head choice, 16 codewords, every 32 tokens). Level-B models are evaluated without the snap.

Run:  python stage13d_spacing.py none:0,1,2,3,4 S512:0,1,2 S2048:0,1,2 lstm:0,1,2
"""

import json
import os
import sys

import torch

import stage13_repl as s13
from stage13b_find import load
from stage13c_snap import fit
from stage1_eigen import OUT

LENGTHS, SPACINGS, B = (8192, 32768), (8, 64, 512), 64


@torch.no_grad()
def answers(net, task, L, sp, corrs=None, K=0):
    gen = torch.Generator(device=task.device).manual_seed(51_000 + sp + L)
    x, _, is_pv, _ = task.batch(B, L, gen, spacing=sp)
    sub = max(1, 131072 // L)
    pred = torch.cat([net(x[i:i + sub], corrs, K).argmax(-1) for i in range(0, B, sub)])
    ok, pv = pred[:, :-1] == x[:, 1:], is_pv[:, :-1]
    late = pv.clone()
    late[:, :L // 2] = False
    return {"acc": (ok & pv).sum().item() / pv.sum().item(), "acc_second_half": (ok & late).sum().item() / late.sum().item(),
            "all_correct": (ok | ~pv).all(1).float().mean().item(), "n_answers": int(pv.sum())}


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(OUT, "stage13d_spacing.json")
    out = {}
    if os.path.exists(path):  # keep the models evaluated earlier
        with open(path, encoding="utf-8") as fh:
            out = json.load(fh)
    for spec in sys.argv[1:]:
        variant, seeds = spec.split(":")
        for seed in map(int, seeds.split(",")):
            net, task = load(variant, seed, dev)
            is_delta = isinstance(net, s13.DeltaLM) and not isinstance(task, s13.ReplTaskB)  # no snap on level B
            corrs, info = fit(net, task, seed=seed) if is_delta else (None, [])
            res = {"heads": info}
            for L in LENGTHS:
                for sp in SPACINGS:
                    r = {"base": answers(net, task, L, sp)}
                    if is_delta:
                        r["snap"] = answers(net, task, L, sp, corrs, 32)
                    res[f"{L}_{sp}"] = r
            out[f"{variant}_{seed}"] = res
            heads = "; ".join(f"L{i['layer']}H{i['head']} {i['control_dims']}d purity {i['purity_in_range']:.2f}" for i in info)
            print(f"== {variant} seed {seed}  [{heads}]")
            for L in LENGTHS:
                print(f"   length {L:>5d}: " + "   ".join(
                    f"spacing {sp}: {res[f'{L}_{sp}']['base']['acc']:.4f}" + (f" -> {res[f'{L}_{sp}']['snap']['acc']:.4f}" if is_delta else "")
                    + f" (all correct {res[f'{L}_{sp}']['base']['all_correct']:.2f}" + (f" -> {res[f'{L}_{sp}']['snap']['all_correct']:.2f}" if is_delta else "") + ")"
                    for sp in SPACINGS), flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
