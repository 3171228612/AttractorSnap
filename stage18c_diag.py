"""Stage 18c: where is the state in the official model, and what happens to it on long traces? (uses labels; diagnosis)

For every head chosen by the movement spectrum, at the end of every permutation command:
  - a ridge probe from the control part E_c^T S to the values of the five variables, fitted on traces of the
    training regime (64 commands, spacing 8) and tested on traces of 256 commands, per block of 64 commands;
  - the distance of the control part to the nearest codeword (fitted in range), as a fraction of the in-range
    variance, per block of 64 commands (no labels needed for this one).

Run (inside WSL):  python stage18c_diag.py 0 --name ad
"""
import argparse
import torch
import stage18_official as s18
from stage18_official import NV
from stage18b_snap import collect, fit


def onehot(lab):
    vals = torch.stack([(lab // NV ** i) % NV for i in range(NV)], 1)  # (n, 5) value index of each variable
    return vals, torch.nn.functional.one_hot(vals, NV).flatten(1).float()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--M", type=int, default=1024)
    p.add_argument("--mem", type=float, default=0.3)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    specs, ev = fit(net, "cmd", 1, a.M, 384)
    tr, ytr = collect(net, specs, "cmd", 1, L=64, S=8, n_seq=256, seed=11, with_labels=True)
    te, yte = collect(net, specs, "cmd", 1, L=256, S=8, n_seq=48, seed=12, with_labels=True)
    vtr, Ytr = onehot(ytr)
    vte, _ = onehot(yte)
    nb = 256 // 64
    rows = []
    for key, sp in specs.items():
        X = tr[key].flatten(1).cuda().double()
        mu, sd = X.mean(0), X.std(0).clamp(min=1e-8)
        X = (X - mu) / sd
        G = X.T @ X
        W = torch.linalg.solve(G + 1e-3 * G.diagonal().mean() * torch.eye(len(G), device="cuda", dtype=torch.double), X.T @ Ytr.cuda().double())
        pred = (X @ W).view(-1, NV, NV).argmax(-1).cpu()
        acc_tr = (pred == vtr).all(1).float().mean().item()
        Xt = ((te[key].flatten(1).cuda().double() - mu) / sd)
        ok = ((Xt @ W).view(-1, NV, NV).argmax(-1).cpu() == vte).all(1).float().view(48, 256)
        var = (tr[key].flatten(1) - tr[key].flatten(1).mean(0)).pow(2).sum(1).mean().item()
        d = torch.cdist(te[key].flatten(1).cuda(), sp["codes"]).min(1).values.pow(2).cpu().view(48, 256) / var
        rows.append((acc_tr, key, sp["dims"], [ok[:, i * 64:(i + 1) * 64].mean().item() for i in range(nb)],
                     [d[:, i * 64:(i + 1) * 64].mean().item() for i in range(nb)], sp["quant_ratio"]))
    rows.sort(reverse=True)
    print("head, control dims | probe (all five variables right): in range (fit) | on 256-command traces, commands 1-64, 65-128, 129-192, 193-256"
          " | distance to nearest codeword / in-range variance, same four blocks")
    for acc_tr, key, dims, accs, ds, q in rows:
        print(f"L{key[0]}H{key[1]} {dims}d | {acc_tr:.3f} | " + " ".join(f"{v:.3f}" for v in accs) + " | " + " ".join(f"{v:.3f}" for v in ds), flush=True)
