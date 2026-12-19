"""Stage 23: the control "longer training" next to the same models without and with snapping (rule in README, written before the run).

    python stage23_summary.py --seeds 9 10 11 12
    python stage23_summary.py --tag L2 --names ad        # the control with the lower learning rate (stage 23b)

A control that did not reach the target still gets its table when the table exists (made afterwards); the counts
are over the models with a table, "control_learned" over all models.
"""
import argparse
import os

from stage22_choose import PART, load, position, OUT

CELLS = [(L, S) for L in (64, 256, 512, 1024) for S in (1, 8, 64)]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[9, 10, 11, 12])
    p.add_argument("--tag", default="L")
    p.add_argument("--names", nargs="+", default=["sw", "ad"])
    a = p.parse_args()
    T = a.tag
    tally = {"models": 0, "control_learned": 0, "with_table": 0, "learned_and_success_12": 0, "control_success_12": 0, "snap_success_12": 0, "control_1024_32_below_0.95": 0,
             "control_4096_32_below_0.5": 0, "control_512_32_at_least_0.95": 0, "control_better_than_base_1024_8_mean": 0}
    for name, task in ((n, {"sw": "swap", "ad": "perm"}[n]) for n in a.names):
        for s in a.seeds:
            if not os.path.exists(os.path.join(OUT, f"stage18{name}{T}_train_s{s}.json")):
                print(f"== {task} seed {s}: no control yet")
                continue
            tr = load(f"stage18{name}{T}_train_s{s}.json")
            base = load(f"stage18{name}_eval_s{s}.json")
            tally["models"] += 1
            print(f"== {task} seed {s}: added stages ended after {tr['steps_per_stage']} steps, {tr['train_seconds']} s" + ("  FAILED to reach the target" if tr["failed"] else ""))
            tally["control_learned"] += not tr["failed"]
            if not os.path.exists(os.path.join(OUT, f"stage18{name}{T}_eval_s{s}.json")):
                print("   no table")
                continue
            tally["with_table"] += 1
            ctl = load(f"stage18{name}{T}_eval_s{s}.json")
            at, _ = position(name, s)
            b = f"stage19d{name}_thr0.25{PART[at]}_K1024"
            fmt = load(f"{b}_v3_format_s{s}.json")
            snap = load(f"{b}_v3b_union_K1024_s{s}.json") if fmt["heads2"] else load(f"{b}_v2_selected_K1024_s{s}.json")
            row = lambda f: "  ".join(f"{L}_{S} {f(L, S):.3f}" for L, S in CELLS)
            print("   12 cells, final:   base     " + row(lambda L, S: base[f"base_{L}_{S}"]["final"]))
            print("                      snap     " + row(lambda L, S: snap[f"{L}_{S}"][1]))
            print("                      control  " + row(lambda L, S: ctl[f"base_{L}_{S}"]["final"]))
            ok_c = all(ctl[f"base_{L}_{S}"]["final"] >= 0.95 for L, S in CELLS)
            ok_s = all(snap[f"{L}_{S}"][1] >= 0.95 for L, S in CELLS)
            for S in (1, 8, 16, 32, 64):
                print(f"   control, spacing {S:2d}, mean/final:  " + "  ".join(f"{L} {ctl[f'base_{L}_{S}']['mean']:.3f}/{ctl[f'base_{L}_{S}']['final']:.3f}"
                                                                              for L in (64, 128, 256, 512, 1024, 2048, 4096) if f"base_{L}_{S}" in ctl))
            print(f"   control passes the 12 cells: {'YES' if ok_c else 'no'}   (snap: {'yes' if ok_s else 'NO'})")
            tally["control_success_12"] += ok_c
            tally["learned_and_success_12"] += ok_c and not tr["failed"]
            tally["snap_success_12"] += ok_s
            tally["control_1024_32_below_0.95"] += ctl["base_1024_32"]["final"] < 0.95
            tally["control_4096_32_below_0.5"] += ctl["base_4096_32"]["final"] < 0.5
            tally["control_512_32_at_least_0.95"] += ctl["base_512_32"]["final"] >= 0.95
            tally["control_better_than_base_1024_8_mean"] += ctl["base_1024_8"]["mean"] > base["base_1024_8"]["mean"]
    print("\n", tally)
