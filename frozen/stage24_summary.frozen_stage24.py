"""Stage 24: snapping (final configuration of stage 22) on 2048 and 4096 commands, next to the control of stage 23
(longer training; perm: the version with learning rate 1e-4) and the model without snapping. Rule in README.

    python stage24_summary.py --seeds 9 10 11 12
"""
import argparse
import os

from stage22_choose import PART, load, position, OUT

CELLS = [(L, S) for L in (2048, 4096) for S in (1, 8, 32, 64)]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[9, 10, 11, 12])
    a = p.parse_args()
    tally = {"models": 0, "success_2048": 0, "success_4096": 0, "cells": 0, "cells_final_0.95": 0, "cells_snap_above_control": 0, "criteria_same_as_stage22": 0}
    for name, task in (("sw", "swap"), ("ad", "perm")):
        for s in a.seeds:
            at, _ = position(name, s)
            b = f"stage19d{name}_thr0.25{PART[at]}_K1024"
            two = bool(load(f"{b}_v3_format_s{s}.json")["heads2"])
            f = f"{b}_v3blong_union_K1024_s{s}.json" if two else f"{b}_v3long_selected_K1024_s{s}.json"
            if not os.path.exists(os.path.join(OUT, f)):
                print(f"== {task} seed {s}: no table yet")
                continue
            snap = load(f)
            ctl = load(f"stage18{name}{'L2' if name == 'ad' else 'L'}_eval_s{s}.json")
            old = load(f"{b}_v3b_criteria_s{s}.json" if two else f"{b}_v2_criteria_s{s}.json")["criteria"]
            new = load(f"{b}_v3blong_criteria_s{s}.json" if two else f"{b}_v3long_criteria_s{s}.json")["criteria"]
            # runs are not bit-identical (GPU arithmetic), so the criteria of the two runs are compared with a tolerance
            diff = max(abs(x - y) for c in old for k in old[c] for x, y in zip(old[c][k], new[c][k]))
            same = diff < 0.005
            tally["models"] += 1
            tally["criteria_same_as_stage22"] += same
            print(f"== {task} seed {s}: snapped {' | '.join(snap['groups'])}, position {at}; criteria as in stage 22: {'yes' if same else 'NO'} (largest difference {diff:.4f})")
            row = lambda fn: "  ".join(f"{L}_{S} {fn(L, S)}" for L, S in CELLS)
            print("   snap     mean/final  " + row(lambda L, S: f"{snap[f'{L}_{S}'][0]:.3f}/{snap[f'{L}_{S}'][1]:.3f}"))
            print("   control  mean/final  " + row(lambda L, S: f"{ctl[f'base_{L}_{S}']['mean']:.3f}/{ctl[f'base_{L}_{S}']['final']:.3f}"))
            ok = {L: all(snap[f"{L}_{S}"][1] >= 0.95 for S in (1, 8, 32, 64)) for L in (2048, 4096)}
            print(f"   all four cells of 2048 commands at 0.95 or more: {'yes' if ok[2048] else 'NO'};  all eight cells: {'yes' if ok[2048] and ok[4096] else 'NO'}")
            tally["success_2048"] += ok[2048]
            tally["success_4096"] += ok[2048] and ok[4096]
            tally["cells"] += len(CELLS)
            tally["cells_final_0.95"] += sum(snap[f"{L}_{S}"][1] >= 0.95 for L, S in CELLS)
            tally["cells_snap_above_control"] += sum(snap[f"{L}_{S}"][1] > ctl[f"base_{L}_{S}"]["final"] for L, S in CELLS)
    print("\n", tally)
