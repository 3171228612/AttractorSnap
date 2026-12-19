"""Stage 13, step 2: where does a trained level-A model keep the variable state, and does the
"moved but not erased" criterion of stage 10 find that place without labels?

For every layer and head of a saved stage-13 model, on sequences of the training length:
  * the transition matrix T_t of every token (it depends on the context, so it is sampled, not tabulated);
  * the movement spectrum  W = mean_t P_t (T_t - I)^T (T_t - I) P_t   (P_t: directions token t keeps);
  * the erasure spectrum   R = mean_t (I - T_t^T T_t)^2;
  * a linear probe (uses the true state, for diagnosis only): ridge regression from the head's memory
    to the 6 states, fitted on half of the sequences, tested on the other half; the same probe on the
    memory restricted to the control directions found by the criterion, and on its complement.

Run:  python stage13b_find.py [--variant none] [--seeds 0 1 2 3 4]
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F

import stage13_repl as s13
from stage1_eigen import OUT


def load(variant, seed, device):
    st = torch.load(os.path.join(OUT, "models", f"stage13_{variant}_s{seed}.pt"), map_location=device)
    a = st["args"]
    task = s13.make_task(a, device)
    net = s13.make_net(a, task, device)
    net.train_len = a["train_len"]
    net.load_state_dict(st["net"])
    net.eval()
    return net, task


@torch.no_grad()
def capture(net, x):
    """Token loop through the model. Per layer: T (B, H, L, dk, dk) and the memory after every token
    S (B, H, L, dv, dk)."""
    h, out = net.emb(x), []
    B, L = x.shape
    for layer in net.layers:
        k, v, beta, q = layer.params(h)
        H, nh, dk = layer.H, layer.nh, layer.dk
        eye = torch.eye(dk, device=x.device)
        S = k.new_zeros(B * H, dk, dk)
        Ts, Ss, reads = [], [], []
        for t in range(L):
            T = eye.expand(B * H, dk, dk)
            for i in range(nh):
                kt = k[:, t, i]
                Hm = eye - beta[:, t, i, None, None] * kt[:, :, None] * kt[:, None, :]
                S = S @ Hm + beta[:, t, i, None, None] * v[:, t, i][:, :, None] * kt[:, None, :]
                T = T @ Hm
            Ts.append(T)
            Ss.append(S)
            reads.append(torch.einsum("bvk,bk->bv", S, q[:, t]))
        r = torch.stack(reads, 1)
        h = h + layer.Wo(r.view(B, H, L, dk).transpose(1, 2).reshape(B, L, H * dk))
        h = h + layer.mlp(layer.n2(h))
        out.append({"T": torch.stack(Ts, 1).view(B, H, L, dk, dk), "S": torch.stack(Ss, 1).view(B, H, L, dk, dk)})
    return out


def spectra(T):
    """T (N, dk, dk). Returns the movement eigen-decomposition (descending) and the erasure eigenvalues."""
    dk = T.shape[-1]
    eye = torch.eye(dk, device=T.device)
    Wsum, Rsum = torch.zeros(dk, dk, device=T.device), torch.zeros(dk, dk, device=T.device)
    for o in range(0, len(T), 8192):  # the batched eigen-solver has a limit on the batch size
        Tb = T[o:o + 8192]
        TtT = Tb.transpose(1, 2) @ Tb
        lam, U = torch.linalg.eigh(TtT)
        P = (U * (lam > 0.5).float()[:, None, :]) @ U.transpose(1, 2)
        Mv = (Tb - eye) @ P
        Wsum += (Mv.transpose(1, 2) @ Mv).sum(0)
        D = eye - TtT
        Rsum += (D @ D).sum(0)
    w_ev, w_vec = torch.linalg.eigh(Wsum / len(T))
    r_ev = torch.linalg.eigvalsh(Rsum / len(T))
    return w_ev.flip(0), w_vec.flip(1), r_ev


def probe(X, y, G, split):
    """Ridge regression to one-hot states; accuracy on the held-out rows."""
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1).double()
    Y = F.one_hot(y, G).double()
    A, Yt = X[:split], Y[:split]
    W = torch.linalg.solve(A.T @ A + 1e-3 * torch.eye(A.shape[1], device=X.device, dtype=torch.float64), A.T @ Yt)
    return ((X[split:] @ W).argmax(1) == y[split:]).float().mean().item()


@torch.no_grad()
def analyse(variant, seed, device):
    net, task = load(variant, seed, device)
    L = net.train_len
    B = 128 * 128 // L
    gen = torch.Generator(device=device).manual_seed(777)
    x, state, _, _ = task.batch(B, L, gen)
    caps = capture(net, x)
    # skip the first tokens, where few states have been visited; the probe looks at statement ends only
    sel = (torch.arange(L, device=device) >= 16)[None] & task.is_end
    y = state[sel]
    split = len(y) // 2
    rows = []
    for li, cap in enumerate(caps):
        H, dk = cap["T"].shape[1], cap["T"].shape[-1]
        for hd in range(H):
            T = cap["T"][:, hd].reshape(-1, dk, dk)
            w_ev, w_vec, r_ev = spectra(T)
            rel = (w_ev / w_ev[0].clamp(min=1e-12)).tolist()
            rc = max(1, int((w_ev > 0.1 * w_ev[0]).sum()))
            Ec = w_vec[:, :rc]
            S = cap["S"][:, hd][sel]
            SE = S @ Ec
            rest = S - SE @ Ec.T
            rows.append({"layer": li, "head": hd, "move_top": w_ev[0].item(), "move_rel": [round(z, 3) for z in rel[:10]],
                         "control_dims": rc, "erasure_top": [round(z, 4) for z in r_ev.flip(0)[:6].tolist()],
                         "n_erasure_below_1e-3": int((r_ev < 1e-3).sum()),
                         "probe_full": probe(S.flatten(1), y, task.G, split),
                         "probe_control": probe(SE.flatten(1), y, task.G, split),
                         "probe_rest": probe(rest.flatten(1), y, task.G, split),
                         "memory_norm": S.flatten(1).norm(dim=1).mean().item(),
                         "control_norm": SE.flatten(1).norm(dim=1).mean().item()})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="none")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--device")
    a = p.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    allr = {}
    for s in a.seeds:
        rows = analyse(a.variant, s, dev)
        allr[s] = rows
        print(f"== seed {s}")
        for r in rows:
            print(f"  layer {r['layer']} head {r['head']}: move top {r['move_top']:.3f}  rel {r['move_rel'][:8]}  control dims {r['control_dims']}"
                  f"  |  probe: whole memory {r['probe_full']:.3f}, control part {r['probe_control']:.3f}, rest {r['probe_rest']:.3f}"
                  f"  |  norm {r['memory_norm']:.1f} (control {r['control_norm']:.1f})", flush=True)
    with open(os.path.join(OUT, f"stage13b_{a.variant}.json"), "w", encoding="utf-8") as fh:
        json.dump(allr, fh, indent=1)
