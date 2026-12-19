"""Stage 21: applies the frozen selection rule of pipeline v2 to the result files and prints the report.

For every model, stage19d_groups.py was run twice with the same heads (greedy selection, done once), 1024 joint codewords
from 512 in-range traces, criterion A on 256 in-range traces:
  after the '=' of every command  -> results/stage19d{name}_thr0.25_eq_K1024_v2_{criteria,selected_K1024}_s{seed}.json
  after its newline               -> results/stage19d{name}_thr0.25_K1024_v2_{criteria,selected_K1024}_s{seed}.json
Rule (written into README before any of these models was looked at):
  the position with the higher mean of criterion A is used; on a tie, the newline;
  alarm when that mean is below 0.999.
The table of the position that was not chosen is printed too (it is not part of the result).

    python stage21_summary.py --seeds 5 6 7 8
"""
import argparse
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
POS = [("cmd", "", "newline"), ("eq", "_eq", "'='")]  # order = preference on a tie


def load(f):
    with open(os.path.join(OUT, f)) as fh:
        return json.load(fh)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8])
    p.add_argument("--tag", default="_v2")
    a = p.parse_args()
    tally = {"learned": 0, "collapses": 0, "success": 0, "alarm": 0, "no_alarm_success": 0, "no_alarm": 0}
    for name, task in (("sw", "swap"), ("ad", "perm")):
        for s in a.seeds:
            ev = load(f"stage18{name}_eval_s{s}.json")
            learned = ev["base_64_8"]["final"] >= 0.95
            collapses = ev["base_1024_8"]["final"] < 0.5
            runs = {}
            for at, part, _ in POS:
                c = load(f"stage19d{name}_thr0.25{part}_K1024{a.tag}_criteria_s{s}.json")
                g = load(f"stage19d{name}_thr0.25{part}_K1024{a.tag}_selected_K1024_s{s}.json")
                runs[at] = (c, g)
            heads = runs["cmd"][0]["groups"][0]
            assert heads == runs["eq"][0]["groups"][0]
            amean = {at: runs[at][0]["criteria"]["group 0"]["A"][0] for at in runs}
            chosen = max(POS, key=lambda q: amean[q[0]])[0]  # max keeps the first of equal values: the newline
            alarm = amean[chosen] < 0.999
            cells = {k: v for k, v in runs[chosen][1].items() if k != "groups"}
            success = all(v[1] >= 0.95 for v in cells.values())
            sel = runs["eq"][0].get("select") or {}
            print(f"== {task} seed {s}: learned {'yes' if learned else 'NO'} (64/8 final {ev['base_64_8']['final']:.3f}); "
                  f"no snap at 1024/8 final {ev['base_1024_8']['final']:.3f} ({'collapses' if collapses else 'does NOT collapse'})")
            print(f"   heads {heads}  (greedy order {' '.join(sel.get('order', []))}, agreement with a transplant of all heads {sel.get('agreement', float('nan')):.3f})")
            print("   criterion A mean: " + ", ".join(f"{lab} {amean[at]:.4f}" for at, _, lab in POS)
                  + f"  -> chosen: {dict((q[0], q[2]) for q in POS)[chosen]}; {'ALARM' if alarm else 'no alarm'}")
            for at, _, lab in POS:
                g = runs[at][1]
                worst = min(v[1] for k, v in g.items() if k != "groups")
                print(f"   {'*' if at == chosen else ' '} {lab:8s} " + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in g.items() if k != "groups") + f"   lowest final {worst:.3f}")
            print(f"   pipeline {'SUCCESS' if success else 'fails'}" + ("" if learned else "  (model not learned: not counted)"))
            if learned:
                tally["learned"] += 1
                tally["collapses"] += collapses
                tally["success"] += success
                tally["alarm"] += alarm
                tally["no_alarm"] += not alarm
                tally["no_alarm_success"] += success and not alarm
    print("\nlearned models:", tally)
