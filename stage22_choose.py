"""Stage 22: the two decisions of pipeline v3 that are taken between runs, from the result files (no labels).

    python stage22_choose.py position sw 9        -> cmd or eq: the snap position with the higher mean of criterion A (tie: cmd)
    python stage22_choose.py heads2file sw 9 cmd  -> the ..._format_ file of that position if it lists a second group, else nothing
"""
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PART = {"cmd": "", "eq": "_eq"}


def load(f):
    with open(os.path.join(OUT, f)) as fh:
        return json.load(fh)


def position(name, seed, tag="_v2"):
    amean = {at: load(f"stage19d{name}_thr0.25{PART[at]}_K1024{tag}_criteria_s{seed}.json")["criteria"]["group 0"]["A"][0] for at in ("cmd", "eq")}
    return max(("cmd", "eq"), key=lambda at: amean[at]), amean  # max keeps the first of equal values: cmd


if __name__ == "__main__":
    what, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if what == "position":
        print(position(name, seed)[0])
    elif what == "heads2file":
        f = f"stage19d{name}_thr0.25{PART[sys.argv[4]]}_K1024_v3_format_s{seed}.json"
        if load(f)["heads2"]:
            print(f)
