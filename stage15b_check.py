"""Stage 15, checks on the saved models of stage15_snaptrain.py (nothing is trained here).

  1. registers and variable answers on long sequences with dense reveals (does the snap damage the content memory?)
  2. codeword purity at statement ends only, and inside statements (uses labels; diagnosis)
  3. how well the chosen codeword at a statement end predicts the state when codewords are mapped to states

Run:  python stage15b_check.py snap_sparse:0,2,3,4 snap_dense:0,2,3,4 ctrl_sparse:0,2,3,4
"""

import json
import os
import sys

import torch

import stage13_repl as s13
from stage13b_find import load
from stage15_snaptrain import K, DENSE, TrainSnap
from stage1_eigen import OUT


def load15(mode, seed, device, variant="B"):
    net, task = load(variant, seed, device)
    ck = torch.load(os.path.join(OUT, "models", f"stage15_{mode}_{variant}_s{seed}.pt"), map_location=device)
    net.load_state_dict(ck["net"])
    corrs, snap = None, None
    if ck["snap"] is not None:
        li, hd = ck["head"]
        snap = TrainSnap(net.layers[li].H, hd, ck["snap"]["Ec"], ck["snap"]["codes"]).to(device)
        snap.eval()
        corrs = [snap if i == li else None for i in range(len(net.layers))]
    net.eval()
    return net, task, corrs, snap


@torch.no_grad()
def purity_split(net, task, corrs, snap):
    gen = torch.Generator(device=task.device).manual_seed(4321)
    task.spacings = DENSE
    x, st, _, _ = task.batch(64, 2048, gen)
    snap.log = []
    net(x, corrs, K)
    j = torch.stack(snap.log, 1)
    snap.log = None
    pos = torch.arange(K - 1, x.shape[1], K, device=task.device)[:j.shape[1]]
    y, e = st[:, pos], task.is_end[:, pos]
    out = {}
    for name, m in (("ends", e), ("inside", ~e)):
        cnt = torch.zeros(snap.codes.shape[0], task.G, device=task.device)
        cnt.index_put_((j[m], y[m]), torch.ones(int(m.sum()), device=task.device), accumulate=True)
        out[name] = [round((cnt.max(1).values.sum() / cnt.sum()).item(), 4), int(m.sum()), int((cnt.sum(1) > 0).sum())]
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(OUT, "stage15b_check.json")
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            out = json.load(fh)
    for spec in sys.argv[1:]:
        mode, seeds = spec.split(":")
        for seed in map(int, seeds.split(",")):
            net, task, corrs, snap = load15(mode, seed, dev)
            task.spacings = DENSE
            ev = s13.evaluate(net, task, seed, (8192, 32768), corrs, K if corrs else 0)
            res = {"dense": {L: {k: ev[L][k] for k in ("var_acc", "reg_acc", "seq_all_var_correct")} for L in ev}}
            s = f"{mode:11s} seed {seed}  dense reveals: " + "  ".join(
                f"{L}: var {v['var_acc']:.4f} reg {v['reg_acc']:.4f} all-correct {v['seq_all_var_correct']:.2f}" for L, v in res["dense"].items())
            if snap is not None:
                res["purity"] = purity_split(net, task, corrs, snap)
                s += f"\n{'':20s}purity at statement ends {res['purity']['ends']}, inside statements {res['purity']['inside']}  [purity, snaps, codewords used]"
            out[f"{mode}_{seed}"] = res
            print(s, flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
