"""Stage 18d: probe of the WHOLE memory of every head of the official model (uses labels; diagnosis).

stage18c found that the control part chosen by the movement spectrum does not hold the state linearly (best head
0.45). Here the whole memory S (128 x 128) of each of the 144 heads, at the end of every permutation command, is
reduced by one fixed random projection to 512 numbers, and a ridge probe to the five variable values is fitted on
traces of the training regime (64 commands, spacing 8). Tested on traces of 256 commands, per block of 64 commands
(the first block is inside the training regime, so it is the held-out in-range accuracy).

Run (inside WSL):  python stage18d_probe.py 0 --name ad
"""
import argparse
import numpy as np
import torch
import stage18_official as s18
from stage18_official import NV, make_batch
from stage18b_snap import cuts_for, run_pieces


@torch.no_grad()
def gather(net, R, L, S, n_seq, seed, batch=16):
    rng, feats, labs = np.random.default_rng(seed), [], []
    nl = len(net.model.layers)
    for _ in range(0, n_seq, batch):
        xb, _, st, cmd_of = make_batch(batch, L, S, rng)
        x = torch.from_numpy(xb).cuda()
        cuts = cuts_for(xb[0], "cmd", 1)
        cur = []

        def grab(cache, n):
            cur.append(torch.stack([cache[li]["recurrent_state"].float().flatten(2) @ R for li in range(nl)], 1).half().cpu())
        run_pieces(net, x, cuts, grab)
        feats.append(torch.stack(cur, 1))  # (B, n_cuts, layers, heads, 512)
        c = np.array([cmd_of[q - 1] for q in cuts if 0 < q < x.shape[1]])
        labs.append(torch.from_numpy(st[:, c - 1]))  # (B, n_cuts, 5): value index held by each variable
    return torch.cat(feats), torch.cat(labs)


def probe(Xtr, Ytr, Xte):
    Xtr, Xte = Xtr.cuda().double(), Xte.cuda().double()
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-8)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    G = Xtr.T @ Xtr
    W = torch.linalg.solve(G + 1e-2 * G.diagonal().mean() * torch.eye(len(G), device="cuda", dtype=torch.double), Xtr.T @ Ytr.cuda().double())
    return (Xte @ W).view(-1, NV, NV).argmax(-1).cpu()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    g = torch.Generator(device="cuda").manual_seed(0)
    R = torch.randn(128 * 128, 512, device="cuda", generator=g) / 128
    Ftr, Ltr = gather(net, R, 64, 8, 128, 21)
    Fte, Lte = gather(net, R, 256, 8, 32, 22)
    ntr, nte = Ftr.shape[0] * Ftr.shape[1], Fte.shape[0]
    Ytr = torch.nn.functional.one_hot(Ltr.reshape(-1, NV), NV).flatten(1).float()
    vte = Lte.reshape(-1, NV)
    rows = []
    for li in range(Ftr.shape[2]):
        for h in range(Ftr.shape[3]):
            pred = probe(Ftr[:, :, li, h].reshape(ntr, -1).float(), Ytr, Fte[:, :, li, h].reshape(-1, 512).float())
            ok = (pred == vte)
            full = ok.all(1).float().view(nte, 256)
            var = ok.float().mean(1).view(nte, 256)
            rows.append((full[:, :64].mean().item(), li, h, [full[:, i * 64:(i + 1) * 64].mean().item() for i in range(4)],
                         [var[:, i * 64:(i + 1) * 64].mean().item() for i in range(4)], ok.float().view(nte, 256, NV)[:, :64].mean((0, 1)).tolist()))
    rows.sort(reverse=True)
    print("head | all five variables right, commands 1-64 (in range), 65-128, 129-192, 193-256 | per variable, same blocks | per variable a..e in range")
    for r in rows[:24]:
        print(f"L{r[1]}H{r[2]} | " + " ".join(f"{v:.3f}" for v in r[3]) + " | " + " ".join(f"{v:.3f}" for v in r[4]) + " | " + " ".join(f"{v:.2f}" for v in r[5]), flush=True)
    top = [(r[1], r[2]) for r in rows[:8]]
    for k in (2, 4, 8):
        Xtr = torch.cat([Ftr[:, :, li, h].reshape(ntr, -1).float() for li, h in top[:k]], 1)
        Xte = torch.cat([Fte[:, :, li, h].reshape(-1, 512).float() for li, h in top[:k]], 1)
        full = (probe(Xtr, Ytr, Xte) == vte).all(1).float().view(nte, 256)
        print(f"top {k} heads together | " + " ".join(f"{full[:, i * 64:(i + 1) * 64].mean().item():.3f}" for i in range(4)), flush=True)
