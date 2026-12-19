"""Stage 18e: does anything in the official model grow with the length of the trace? (no labels)

The collapse on long traces follows the number of tokens, and the control part of the state head stays inside the
range seen in training (stage18c). So the question is whether some other memories leave that range. For every head:
the Frobenius norm of the memory at the end of every permutation command, on traces of 512 commands (spacing 8),
averaged per block of 64 commands. The first block is inside the training regime.

Run (inside WSL):  python stage18e_norm.py 0 --name sw --task swap
"""
import argparse
import numpy as np
import torch
import stage18_official as s18
from stage18_official import make_batch
from stage18b_snap import cuts_for, run_pieces

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--L", type=int, default=512)
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    nl = len(net.model.layers)
    rng, out = np.random.default_rng(31), []
    with torch.no_grad():
        for _ in range(2):
            xb = make_batch(8, a.L, 8, rng)[0]
            cur = []
            run_pieces(net, torch.from_numpy(xb).cuda(), cuts_for(xb[0], "cmd", 1),
                       lambda cache, n: cur.append(torch.stack([cache[li]["recurrent_state"].float().flatten(2).norm(dim=-1) for li in range(nl)], 1).cpu()))
            out.append(torch.stack(cur, 1))  # (B, cuts, layers, heads)
    N = torch.cat(out)[:, :a.L]
    nb = a.L // 64
    blocks = torch.stack([N[:, i * 64:(i + 1) * 64].mean((0, 1)) for i in range(nb)])  # (blocks, layers, heads)
    ratio = blocks[-1] / blocks[0].clamp(min=1e-6)
    order = ratio.flatten().argsort(descending=True)
    print(f"memory norm per block of 64 commands ({a.L} commands); heads sorted by last block / first block")
    print(f"heads with ratio > 1.5: {(ratio > 1.5).sum().item()}, > 1.2: {(ratio > 1.2).sum().item()}, < 0.8: {(ratio < 0.8).sum().item()} of {ratio.numel()}")
    for idx in order[:12].tolist() + order[-4:].tolist():
        li, h = divmod(idx, ratio.shape[1])
        print(f"L{li}H{h} ratio {ratio[li, h]:.2f} | " + " ".join(f"{v:.2f}" for v in blocks[:, li, h].tolist()), flush=True)
    print("per layer, median ratio: " + " ".join(f"{v:.2f}" for v in ratio.median(1).values.tolist()))
