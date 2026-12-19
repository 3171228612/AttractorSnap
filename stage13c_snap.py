"""Stage 13, step 3: snapping at test time only, on the saved no-snap models of stage13_repl.py.

Nothing is retrained. For each model:
  1. heads are chosen by the movement spectrum of stage13b_find.py (largest eigenvalue at least half of
     the largest over all heads of the model); the control directions E_c are the eigenvectors above 10%;
  2. on sequences of the training length, the control part S E_c of the chosen head is collected;
     its value-side principal directions F (99% of the variance) define the coordinates for the decision;
     k-means with 16 codewords in those coordinates; each codeword stores the mean of S E_c of its cluster;
  3. at test time, every K tokens, S <- S + (codeword - S E_c) E_c^T in the chosen head (nearest codeword).
The other heads and the second layer are left alone.

--mode head (added after the first results, see README): the decision is the same, but the whole memory
of the chosen head is replaced by the mean memory of the codeword's cluster (the "z" variant of stage 7b),
not only its control part.

--filter: snap a head only if its quantisation error is below 5% of the total variance. Kept for the
record only: it wrongly excludes heads that work (seed 3), see README. The default snaps every head
chosen by the movement spectrum.

--clip: additionally, in every head of every layer, the energy of the memory along each key-side
principal direction is scaled back to its maximum over the training length whenever it exceeds it.

Run:  python stage13c_snap.py [--seeds 0 1 2 3 4] [--K 32] [--long] [--clip] [--mode head]
"""

import argparse
import json
import os

import torch
import torch.nn as nn

import stage13_repl as s13
from stage13b_find import capture, load, spectra
from stage1_eigen import OUT
from stage3_attractors import kmeans


class HeadSnap(nn.Module):
    """Applied to the folded state (B * H, dv, dk) of one layer at chunk boundaries."""

    def __init__(self, H, specs, clip=None):
        super().__init__()
        self.clip = clip  # None or (U (H, dk, dk), emax (H, dk))
        self.H, self.specs = H, specs  # specs: head -> dict(Ec, F, codes, feats, full)
        self.whole = False  # True: replace the whole memory of the head by the cluster mean
        self.log = None  # optional list collecting (head, chosen codeword) per call

    def forward(self, S):
        BH, dv, dk = S.shape
        S = S.view(BH // self.H, self.H, dv, dk).clone()
        for hd, sp in self.specs.items():
            SE = S[:, hd] @ sp["Ec"]
            j = torch.cdist((sp["F"].T @ SE).flatten(1), sp["feats"]).argmin(1)
            if self.whole:
                S[:, hd] = sp["full"][j]
            else:
                S[:, hd] = S[:, hd] + (sp["codes"][j] - SE) @ sp["Ec"].T
            if self.log is not None:
                self.log.append((hd, j))
        if self.clip is not None:
            U, emax = self.clip
            Z = S @ U  # (B, H, dv, dk): columns are the components along the principal directions
            e = Z.pow(2).sum(2)
            S = (Z * torch.sqrt(emax / e.clamp(min=1e-12)).clamp(max=1.0)[:, :, None, :]) @ U.transpose(1, 2)
        return S.view(BH, dv, dk)


@torch.no_grad()
def fit(net, task, M=16, seed=0, mode="control", all_heads=True, clip=False, only=None, ref="head", nseq=None):
    """ref="model" (stage 16): control directions are those above 10% of the largest eigenvalue of the whole model,
    and a head without such a direction is skipped; ref="head": above 10% of the head's own largest eigenvalue."""
    L = net.train_len
    B = nseq or (256 if L <= 128 else 128 * 128 // L)
    gen = torch.Generator(device=task.device).manual_seed(999)
    x, state, _, _ = task.batch(B, L, gen)
    ends = task.is_end
    caps = capture(net, x)
    tops = [[spectra(cap["T"][:, hd].reshape(-1, cap["T"].shape[-1], cap["T"].shape[-1]))[:2] for hd in range(cap["T"].shape[1])]
            for cap in caps]
    best = max(w[0].item() for layer in tops for w, _ in layer)
    corrs, info = [], []
    keep = torch.arange(L, device=task.device) >= 16
    for li, cap in enumerate(caps):
        specs = {}
        for hd, (w_ev, w_vec) in enumerate(tops[li]):
            if (li, hd) not in only if only is not None else w_ev[0].item() < 0.5 * best:
                continue
            rc = int((w_ev > 0.1 * (best if ref == "model" else w_ev[0])).sum())
            if rc == 0 and ref == "model":
                continue
            rc = max(1, rc)
            Ec = w_vec[:, :rc]
            Sall = cap["S"][:, hd][:, keep].reshape(-1, cap["S"].shape[-2], cap["S"].shape[-1])
            SE = Sall @ Ec
            # value-side principal directions of the control content
            C = torch.einsum("nvr,nwr->vw", SE - SE.mean(0), SE - SE.mean(0)) / len(SE)
            ev, vec = torch.linalg.eigh(C)
            ev, vec = ev.flip(0), vec.flip(1)
            nf = int((ev.cumsum(0) / ev.sum() < 0.99).sum()) + 1
            Fv = vec[:, :nf]
            X = (Fv.T @ SE).flatten(1)
            cent = kmeans(X, M, seed=seed)
            asg = torch.cdist(X, cent).argmin(1)
            used = [m for m in range(M) if (asg == m).any()]
            codes = torch.stack([SE[asg == m].mean(0) for m in used])
            full = torch.stack([Sall[asg == m].mean(0) for m in used])
            feats = (Fv.T @ codes).flatten(1)
            quant = (torch.cdist(X, feats).min(1).values ** 2).mean()
            ratio = (quant / (X - X.mean(0)).pow(2).sum(1).mean()).item()
            y, e = state[:, keep].reshape(-1), ends[:, keep].reshape(-1)  # purity is measured at statement ends
            cnt = torch.zeros(len(used), task.G, device=task.device)
            cnt.index_put_((torch.cdist(X, feats).argmin(1)[e], y[e]), torch.ones(int(e.sum()), device=task.device), accumulate=True)
            use = all_heads or ratio < 0.05
            if use:
                specs[hd] = {"Ec": Ec, "F": Fv, "codes": codes, "feats": feats, "full": full, "code_state": cnt.argmax(1)}
            info.append({"layer": li, "head": hd, "move_top": w_ev[0].item(), "control_dims": rc, "value_dims": nf,
                         "codewords": len(used), "purity_in_range": (cnt.max(1).values.sum() / cnt.sum()).item(),
                         "quant_ratio": ratio, "used": use})
        cl = None
        if clip:
            Sk = cap["S"][:, :, keep]  # (B, H, L', dv, dk)
            U = torch.linalg.eigh(torch.einsum("bhlvk,bhlvj->hkj", Sk, Sk))[1]
            cl = (U, torch.einsum("bhlvk,hkj->bhlvj", Sk, U).pow(2).sum(3).amax((0, 2)))
        corrs.append(HeadSnap(cap["T"].shape[1], specs, cl) if specs or cl else None)
        if corrs[-1] is not None:
            corrs[-1].whole = mode == "head"
    return corrs, info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="none")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--spacing", type=int, help="test with this reveal spacing (training uses 1, 2, 4, 8)")
    p.add_argument("--long", action="store_true", help="also length 32768")
    p.add_argument("--mode", default="control", choices=["control", "head"])
    p.add_argument("--filter", action="store_true")
    p.add_argument("--heads", nargs="+", help="seed:layer:head ..., snap exactly these heads (chosen with labels; diagnosis only)")
    p.add_argument("--clip", action="store_true")
    p.add_argument("--device")
    a = p.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lengths = None
    out = {}
    for s in a.seeds:
        net, task = load(a.variant, s, dev)
        lengths = (s13.EVAL_LENGTHS_B if isinstance(task, s13.ReplTaskB) else s13.EVAL_LENGTHS + ((32768,) if a.long else ()))
        only = None
        if a.heads:
            only = {(int(z.split(":")[1]), int(z.split(":")[2])) for z in a.heads if int(z.split(":")[0]) == s}
        corrs, info = fit(net, task, M=a.M, seed=s, mode=a.mode, all_heads=not a.filter, clip=a.clip, only=only)
        base = s13.evaluate(net, task, s, lengths, spacing=a.spacing)
        snap = s13.evaluate(net, task, s, lengths, corrs, a.K, spacing=a.spacing)
        out[s] = {"heads": info, "base": base, "snap": snap}
        print(f"== seed {s}: snapped heads " + "; ".join(
            f"layer {i['layer']} head {i['head']} ({i['control_dims']} control dims, {i['value_dims']} value dims, "
            f"{i['codewords']} codewords, purity {i['purity_in_range']:.3f}, quant ratio {i['quant_ratio']:.4f}, "
            f"{'used' if i['used'] else 'skipped'})" for i in info))
        for L in map(str, lengths):
            b, n = base[L], snap[L]
            print(f"   length {L:>5s}: variable answers {b['var_acc']:.4f} -> {n['var_acc']:.4f}   all correct {b['seq_all_var_correct']:.2f} -> "
                  f"{n['seq_all_var_correct']:.2f}   horizon {b['horizon']} -> {n['horizon']}   last window {b['var_acc_last_window']:.3f} -> "
                  f"{n['var_acc_last_window']:.3f}   registers {b['reg_acc']:.3f} -> {n['reg_acc']:.3f}", flush=True)
    with open(os.path.join(OUT, f"stage13c_{a.variant}_{a.mode}{'_clip' if a.clip else ''}{'_filter' if a.filter else ''}{'_oracle' if a.heads else ''}{f'_sp{a.spacing}' if a.spacing else ''}_M{a.M}_K{a.K}{'_long' if a.long else ''}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
