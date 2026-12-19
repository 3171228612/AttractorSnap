"""Stage 17: does the label-free pipeline of stage 16 replicate? Runs the frozen pipeline on new models,
one step after another in a single GPU process, skipping steps whose result file exists.

  1. base model            stage13_repl.py --level B --run <variant>:<seed>   (3000 steps, length 512, dense reveals)
  2. all heads snapped     stage16_labelfree.py all <seed>                    (2000 steps)
  3. pick the head         stage16b_ablate.py <seed>                          (no training; 8192 tokens, spacing 64)
  4. that head alone       stage16_labelfree.py <l>:<h> <seed> --ref model    (2000 steps, from the model of step 1)
  5. control               stage15_snaptrain.py ctrl_sparse <seed>            (2000 steps, no snap)

If the base model has not learned the task (variable answers below 0.99 in range), steps 2 - 5 are skipped.

Run:  python stage17_robust.py 5 6 7 [--variant B] [--n-var 3]
      python stage17_robust.py --summary 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import json
import os
import subprocess
import sys

from stage1_eigen import OUT


def js(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def step(name, cmd):
    if js(name) is None:
        print("   run:", " ".join(cmd), flush=True)
        subprocess.run([sys.executable] + cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return js(name)


def pipeline(v, seed, n_var, base_steps, extra=(), curric=False, base_only=False):
    base = step(f"stage13_{v}_s{seed}.json", ["stage13_repl.py", "--level", "B", "--run", f"{v}:{seed}", "--n-var", str(n_var),
                                              "--train-len", "512", "--batch", "64", "--steps", str(base_steps)] + (["--curric"] if curric else []))
    if base_only:
        return
    if base["eval"]["512"]["var_acc"] < 0.99:
        print(f"{v} seed {seed}: base model did not learn (in range {base['eval']['512']['var_acc']:.4f})", flush=True)
        return
    step(f"stage16_all_{v}_s{seed}.json", ["stage16_labelfree.py", "all", str(seed), "--variant", v, *extra])
    ab = step(f"stage16b_{v}_s{seed}.json", ["stage16b_ablate.py", str(seed), "--variant", v])
    li, hd = ab["picked"][1], ab["picked"][3]
    step(f"stage16_{li}_{hd}m_{v}_s{seed}.json", ["stage16_labelfree.py", f"{li}:{hd}", str(seed), "--ref", "model", "--variant", v, *extra])
    step(f"stage15_ctrl_sparse_{v}_s{seed}.json", ["stage15_snaptrain.py", "ctrl_sparse", str(seed), "--variant", v])


def row(v, seed):
    base = js(f"stage13_{v}_s{seed}.json")
    if base is None:
        return f"{v} seed {seed}: no base model"
    s = f"{v} seed {seed}: base in range {base['eval']['512']['var_acc']:.4f}"
    ab = js(f"stage16b_{v}_s{seed}.json")
    if ab is None and v == "B":  # seeds 0 - 4 of the first run
        ab = (js("stage16b_ablate.json") or {}).get(str(seed))
    if ab is None:
        return s
    only = sorted(((val["8192_64"], k[5:]) for k, val in ab.items() if k.startswith("only_")), reverse=True)
    s += f" | picked {ab['picked']} ({only[0][0]:.3f}, next {only[1][0]:.3f}, all off {ab['all_off']['8192_64']:.3f})"
    allr = js(f"stage16_all_{v}_s{seed}.json")
    if allr:
        s += f" | all heads: {allr['after']['32768_512']['acc']:.4f}, reg {allr['after']['dense_8192']['reg_acc']:.4f}"
    li, hd = ab["picked"][1], ab["picked"][3]
    one = js(f"stage16_{li}_{hd}m_{v}_s{seed}.json")
    if one:
        a = one["after"]
        s += (f" | one head ({one['heads'][0]['control_dims']}d): before {one['before']['32768_512']['acc']:.4f} -> {a['32768_512']['acc']:.4f}"
              f" (all correct {a['32768_512']['all_correct']:.2f}), 8192/64 {a['8192_64']['acc']:.4f}, in range {a['in_range']['var_acc']:.4f},"
              f" reg 8192 {a['dense_8192']['reg_acc']:.4f}, snap off {one['after_snap_switched_off']['32768_512']['acc']:.4f},"
              f" ends {one['purity_after_training'][0]['ends']}")
    ctrl = js(f"stage15_ctrl_sparse_{v}_s{seed}.json")
    if ctrl:
        s += f" | ctrl_sparse {ctrl['after']['32768_512']['acc']:.4f}"
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--variant", default="B")
    p.add_argument("--n-var", type=int, default=3)
    p.add_argument("--base-steps", type=int, default=3000)
    p.add_argument("--M", type=int, help="codewords per snapped head (default 32)")
    p.add_argument("--nseq", type=int, help="sequences used to fit directions and codewords")
    p.add_argument("--curric", action="store_true", help="length curriculum for the base model")
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    for seed in a.seeds:
        if not a.summary:
            extra = (["--M", str(a.M)] if a.M else []) + (["--nseq", str(a.nseq)] if a.nseq else [])
            pipeline(a.variant, seed, a.n_var, a.base_steps, extra, a.curric, a.base_only)
        print(row(a.variant, seed), flush=True)
