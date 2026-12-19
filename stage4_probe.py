"""Follow-up probes on the saved stage-4 models (python stage4_probe.py SEED).

1. Is the drop in query accuracy at length 8192 caused by snapping? Evaluate the split model on the
   same data with the snap switched on and off, and the none model, by position in the sequence.
2. Does a perturbation persist in a model without attractors? Push block A 35 % of the way towards
   the next count's mean state after token 40 and score the count on tokens 129-512.
"""

import json
import os
import sys

import torch

from stage1_eigen import OUT
from stage3_attractors import Corrector
from stage4_mixed import MixedNet, make_batch, run


def load(variant, seed, device):
    ck = torch.load(os.path.join(OUT, "models", f"stage4_{variant}_s{seed}.pt"), map_location=device)
    net = MixedNet(sym=(variant == "split_sym")).to(device)
    net.load_state_dict(ck["net"])
    net.eval()
    corr = None
    if ck["corr"] is not None:
        corr = Corrector("hop", 16, 32 if variant == "full" else 16, 8).to(device)
        corr.load_state_dict(ck["corr"])
        corr.active = True
    return net, corr


@torch.no_grad()
def main():
    seed = int(sys.argv[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"seed": seed}
    gen = torch.Generator(device=device).manual_seed(77_000 + seed)
    x, yc, yv, dist = make_batch(64, 8192, device, gen)
    xp, ycp, _, _ = make_batch(512, 512, device, gen)
    quarters = [(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)]
    for variant, snap in [("none", False), ("split", True), ("split", False)]:
        net, corr = load(variant, seed, device)
        if corr is not None:
            corr.active = snap
        cl, vl, _, _ = run(net, corr, variant, x)
        ok = vl.argmax(-1) == yv
        m = yv >= 0
        tag = variant + ("" if variant == "none" else ("_snap_on" if snap else "_snap_off"))
        out[tag] = {"query_by_position": {f"{a + 1}-{b}": (ok[:, a:b] & m[:, a:b]).sum().item() / m[:, a:b].sum().item()
                                          for a, b in quarters},
                    "count_perfect": (cl.argmax(-1) == yc).all(1).float().mean().item()}
        if variant == "none" or snap:
            cl0, _, _, SA = run(net, corr, variant, xp, grab=39)
            c40 = ycp[:, 39]
            mu = torch.stack([SA[c40 == c].mean(0) for c in range(3)])
            cl1, _, _, _ = run(net, corr, variant, xp, perturb=(39, 0.35 * (mu[(c40 + 1) % 3] - mu[c40])))
            out[tag]["count_129_512_clean"] = (cl0.argmax(-1) == ycp)[:, 128:].float().mean().item()
            out[tag]["count_129_512_pushed_0.35"] = (cl1.argmax(-1) == ycp)[:, 128:].float().mean().item()
    with open(os.path.join(OUT, f"stage4_probe_s{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
