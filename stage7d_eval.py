"""Stage 7d: extra evaluation of saved stage-7 models (no training).

For every saved snap model of the given variants:
  - length 65,536 (16 sequences): fraction fully correct and accuracy over the last 8192 tokens
  - other snap intervals at test time (length 2048, 128 sequences): 8, 16, 32, 64, 128, 256
For the GRU baselines of stage 7c: length 65,536 only.

Run:  python stage7d_eval.py a5_o32 a5_z32 a5g_k32 ...      -> results/stage7d_{name}.json
      python stage7d_eval.py --gru a5                        -> results/stage7d_a5_gru7c.json
      python stage7d_eval.py --summary
"""

import glob
import json
import os
import sys

import torch

import stage7_a5 as s7
import stage7b_obs as s7b
from stage1_eigen import OUT

TEST_K = [8, 16, 32, 64, 128, 256]


@torch.no_grad()
def eval_variant(name, device):
    group, variant = name.split("_")
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "models", f"stage7_{name}_s[0-9].pt"))):
        seed = int(path[-4])
        ck = torch.load(path, map_location=device)
        a = ck["args"]
        task = s7.Task(group, a["tokens"], device)
        net = s7.GroupNet(task.n_tok, task.n_state, n_h=a["n_h"], d_k=a["d_k"], d_v=a["d_k"], width=a["width"]).to(device)
        net.load_state_dict(ck["net"])
        net.eval()
        if variant[0] in "oz":
            s7b.ZERO_REST = variant[0] == "z"
            corr = s7b.ObsSnap("hop", net.A.d_v, net.A.d_k, a["M"]).to(device)
        else:
            corr = s7.Snap("hop", net.A.d_v, net.A.d_k, a["M"]).to(device)
        corr.load_state_dict(ck["corr"])
        corr.active = True
        K = int(variant[1:])
        gen = torch.Generator(device=device).manual_seed(70_000 + seed)
        x, ys = task.batch(16, 65536, gen)
        c = s7.forward(net, corr, x, K)[0].argmax(-1) == ys
        row = {"name": name, "seed": seed, "train_k": K,
               "len65536": {"perfect": c.all(1).float().mean().item(), "errors_per_seq": (~c).sum(1).float().mean().item(),
                            "acc_last_8192": c[:, -8192:].float().mean().item()}, "test_k": {}}
        x, ys = task.batch(128, 2048, gen)
        for kt in TEST_K:
            c = s7.forward(net, corr, x, kt)[0].argmax(-1) == ys
            row["test_k"][str(kt)] = {"perfect": c.all(1).float().mean().item(), "acc": c.float().mean().item()}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, f"stage7d_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


@torch.no_grad()
def eval_gru(group, device):
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "models", f"stage7c_{group}_gru_s[0-9].pt"))):
        seed = int(path[-4])
        ck = torch.load(path, map_location=device)
        task = s7.Task(group, s7.PRESETS[group]["tokens"], device)
        net = s7.GRUNet(task.n_tok, task.n_state, ck["args"]["hidden"]).to(device)
        net.load_state_dict(ck["net"])
        net.eval()
        gen = torch.Generator(device=device).manual_seed(70_000 + seed)
        x, ys = task.batch(16, 65536, gen)
        c = net(x).argmax(-1) == ys
        rows.append({"name": f"{group}_gru7c", "seed": seed,
                     "len65536": {"perfect": c.all(1).float().mean().item(),
                                  "errors_per_seq": (~c).sum(1).float().mean().item(),
                                  "acc_last_8192": c[:, -8192:].float().mean().item()}})
        print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(OUT, f"stage7d_{group}_gru7c.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


def summary():
    lines = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage7d_*.json"))):
        with open(f, encoding="utf-8") as fh:
            rows = json.load(fh)
        if not rows:
            continue
        s = (f"{rows[0]['name']:10s} n={len(rows)}  length 65536: fully correct "
             + " ".join(f"{r['len65536']['perfect']:.2f}" for r in rows) + "; wrong tokens per sequence "
             + " ".join(f"{r['len65536']['errors_per_seq']:.1f}" for r in rows))
        if "test_k" in rows[0]:
            s += "\n           test interval -> seeds fully correct (>= 0.99) / mean fully correct, length 2048:  " + "  ".join(
                f"{k}: {sum(r['test_k'][str(k)]['perfect'] >= 0.99 for r in rows)}/{len(rows)} "
                f"{sum(r['test_k'][str(k)]['perfect'] for r in rows) / len(rows):.2f}" for k in TEST_K)
        lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage7d_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "--summary" in sys.argv:
        summary()
    elif "--gru" in sys.argv:
        eval_gru(sys.argv[sys.argv.index("--gru") + 1], device)
    else:
        for n in sys.argv[1:]:
            eval_variant(n, device)
