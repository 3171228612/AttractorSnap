"""Stage 22: report of pipeline v3 from the result files (rule frozen in README before the new models were looked at).

Per model:
  state heads (greedy), 1024 joint codewords, snap after '=' and after the newline; the position with the higher mean of
  criterion A (256 in-range traces) is used, on a tie the newline                                   -> files ..._v2_...
  format check at that position (1024 commands, a print after every 1, 8, 64; the model's own answers fed back): share
  of the answer positions where a digit is printed; below 0.999 -> search for a second group       -> files ..._v3_format_...
  with a second group: both groups snapped; criterion A, format check and the table again           -> files ..._v3b_...
Alarm: criterion A of the final configuration below 0.999, or a format check of the final configuration below 0.999.
Success: all 12 cells of the final configuration have a final accuracy of at least 0.95.

    python stage22_summary.py --seeds 9 10 11 12
"""
import argparse
import os

from stage22_choose import PART, load, position, OUT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[9, 10, 11, 12])
    a = p.parse_args()
    tally = {"models": 0, "learned": 0, "collapses": 0, "success": 0, "success_state_only": 0, "second_group": 0, "alarm": 0, "no_alarm": 0, "no_alarm_success": 0}
    cells = lambda g: {k: v for k, v in g.items() if k != "groups"}
    for name, task in (("sw", "swap"), ("ad", "perm")):
        for s in a.seeds:
            ev = load(f"stage18{name}_eval_s{s}.json")
            learned = ev["base_64_8"]["final"] >= 0.95
            collapses = ev["base_1024_8"]["final"] < 0.5
            at, amean = position(name, s)
            base = f"stage19d{name}_thr0.25{PART[at]}_K1024"
            c2 = load(f"{base}_v2_criteria_s{s}.json")
            g_state = cells(load(f"{base}_v2_selected_K1024_s{s}.json"))
            fmt = load(f"{base}_v3_format_s{s}.json")
            chk = {S: fmt["check"][S]["digit"] for S in ("1", "8", "64")}
            heads2 = fmt["heads2"]
            a_final, chk_final, g_final = amean[at], chk, g_state
            if heads2:
                cb = load(f"{base}_v3b_criteria_s{s}.json")
                a_final = cb["criteria"]["union"]["A"][0]
                chk_final = {S: load(f"{base}_v3b_format_s{s}.json")["check"][S]["digit"] for S in ("1", "8", "64")}
                g_final = cells(load(f"{base}_v3b_union_K1024_s{s}.json"))
            alarm = a_final < 0.999 or min(chk_final.values()) < 0.999
            ok = lambda g: all(v[1] >= 0.95 for v in g.values())
            low = lambda g: min(v[1] for v in g.values())
            sel = load(f"stage19d{name}_thr0.25_eq_K1024_v2_criteria_s{s}.json").get("select") or {}  # the heads are chosen in the '=' run
            print(f"== {task} seed {s}: learned {'yes' if learned else 'NO'} (64/8 final {ev['base_64_8']['final']:.3f}); no snap at 1024/8 final {ev['base_1024_8']['final']:.3f}"
                  f" ({'collapses' if collapses else 'does NOT collapse'})")
            print(f"   state heads {c2['groups'][0]} (agreement with a transplant of all heads {sel.get('agreement', float('nan')):.3f}); "
                  f"criterion A newline {amean['cmd']:.4f}, '=' {amean['eq']:.4f} -> {'newline' if at == 'cmd' else chr(39) + '=' + chr(39)}")
            print(f"   format check, state heads only: digits at 1/8/64 = {chk['1']:.4f} / {chk['8']:.4f} / {chk['64']:.4f}; second group: {' + '.join(heads2) or 'none'}")
            print("   state heads only:  " + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in g_state.items()) + f"   lowest final {low(g_state):.3f}")
            if heads2:
                print(f"   both groups: criterion A {a_final:.4f}; format check digits {chk_final['1']:.4f} / {chk_final['8']:.4f} / {chk_final['64']:.4f}")
                print("   both groups:       " + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in g_final.items()) + f"   lowest final {low(g_final):.3f}")
            print(f"   {'ALARM' if alarm else 'no alarm'}; pipeline {'SUCCESS' if ok(g_final) and learned else 'fails'}" + ("" if learned else "  (model not learned: not counted as a success)"))
            tally["models"] += 1
            tally["learned"] += learned
            tally["collapses"] += collapses
            tally["success"] += ok(g_final) and learned
            tally["success_state_only"] += ok(g_state) and learned
            tally["second_group"] += bool(heads2)
            tally["alarm"] += alarm
            tally["no_alarm"] += not alarm
            tally["no_alarm_success"] += (not alarm) and ok(g_final) and learned
    print("\n", tally)
