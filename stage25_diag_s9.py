"""Suppl-3: Post-hoc failure diagnosis of swap seed 9 at 2048 and 4096 commands (Stage 24 failure cells)."""
import itertools
import json
import os
import numpy as np
import torch

import stage18_official as s18
import stage18b_snap as s18b
import fla_compat as fc
from stage19b_proto import sid
from stage25_common import OUT25, cut_list, parse_heads, stage22_config


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(0.55)
    s18.set_task("swap")
    at, h1, _, _ = stage22_config("sw", 9)
    heads = parse_heads(h1)
    net = fc.load_official(9, name="sw")

    # Fit joint codebook and also collect label purity table (post-hoc diagnostic only)
    H, D, K = len(heads), 128 * 128, 1024
    R = torch.randn(D, 512, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) / 128.0

    def mem_of(cache):
        return torch.stack([cache[li]["recurrent_state"][:, h].float().flatten(1) for li, h in heads], 1)

    feats = []
    rng = np.random.default_rng(61)
    for _ in range(0, 512, 64):
        xb = np.concatenate([s18.make_batch(16, 64, 8, rng)[0] for _ in range(4)], 0)
        s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cut_list(xb[0], at, 1), lambda cache, n: feats.append((mem_of(cache) @ R).half().cpu()))
    F_all = torch.cat(feats, 0)
    del feats
    scale = torch.stack([(F_all[:, i].float() - F_all[:, i].float().mean(0)).pow(2).sum(1).mean().sqrt() for i in range(H)])
    X = torch.cat([F_all[:, i].float() / scale[i] for i in range(H)], 1).cuda()
    C = s18b.kmeans(X, K, iters=30, seed=0)
    jc = torch.cat([C, torch.full((K - len(C), C.shape[1]), 1e6, device="cuda")])
    del F_all, X
    scale = scale.cuda()

    def assign(m):
        f = (m @ R) / scale[None, :, None]
        return torch.cdist(f.flatten(1), jc).argmin(1)

    sums = torch.zeros(H, K, D, device="cuda")
    cnt = torch.zeros(K, device="cuda")
    tabs = torch.zeros(K, 120)
    rng = np.random.default_rng(61)
    for _ in range(0, 512, 64):
        batches = [s18.make_batch(16, 64, 8, rng) for _ in range(4)]
        xb = np.concatenate([b[0] for b in batches], 0)
        st = np.concatenate([b[2] for b in batches], 0)
        cmd_of = batches[0][3]
        cuts = cut_list(xb[0], at, 1)
        cmds = [cmd_of[q - 1] for q in cuts if 0 < q < xb.shape[1]]
        ids = sid(np.concatenate([np.tile(np.arange(s18.NV), (64, 1, 1)), st], 1))

        def acc(cache, n):
            m = mem_of(cache)
            j = assign(m)
            for k in range(H):
                sums[k].index_add_(0, j, m[:, k])
            cnt.index_add_(0, j, torch.ones(len(j), device="cuda"))
            tabs.index_put_((j.cpu(), torch.from_numpy(ids[:, cmds[n]])), torch.ones(len(j)), accumulate=True)

        s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cuts, acc)

    code = (sums / cnt.clamp(min=1)[None, :, None]).half()
    cw_state = tabs.argmax(1).numpy()
    fit_purity = (tabs.max(1).values.sum() / tabs.sum()).item()
    print(f"sw_s9 fit purity={fit_purity:.4f}, used_codewords={int((tabs.sum(1) > 0).sum())}", flush=True)

    ALLP = np.array(list(itertools.permutations(range(s18.NV))))
    tn = {s18.BOS: "BOS", s18.T_PROMPT: ">>>", s18.T_EQ: "=", s18.T_COMMA: ",", s18.T_PRINT: "print", s18.T_LP: "(", s18.T_RP: ")", s18.T_QUOTE: "quote", s18.T_NL: "newline"}
    tn.update({s18.T_VAR + i: f"var_{chr(97+i)}" for i in range(s18.NV)})
    tn.update({s18.T_DIG + i: f"digit_{i+1}" for i in range(s18.NV)})

    out = {"heads": h1, "position": at, "fit_purity": fit_purity, "cells": {}}
    for L, S in ((2048, 1), (4096, 1), (4096, 8), (4096, 32)):
        rg = np.random.default_rng(1234 + 1000 * L + S)
        sok, aok, dig, st_at_ans, wtok = [], [], [], [], []
        batches = [s18.make_batch(16, L, S, rg) for _ in range(4)]
        xb = np.concatenate([b[0] for b in batches], 0)
        ans = batches[0][1]
        st = np.concatenate([b[2] for b in batches], 0)
        cmd_of = batches[0][3]
        x = torch.from_numpy(xb).cuda()
        cuts = cut_list(xb[0], at, 1)
        valid = [q for q in cuts if 0 < q < xb.shape[1]]
        cmds = [int(cmd_of[q - 1]) for q in valid]
        ids = sid(np.concatenate([np.tile(np.arange(s18.NV), (64, 1, 1)), st], 1))
        rec = []

        def snap(cache, n):
            j = assign(mem_of(cache))
            rec.append(j.cpu())
            for k, (li, hh) in enumerate(heads):
                stt = cache[li]["recurrent_state"]
                stt[:, hh] = code[k, j].view(-1, 128, 128).to(stt.dtype)

        pred, _ = s18b.run_pieces(net, x, cuts, snap)
        pred = pred.cpu().numpy()
        dec = cw_state[torch.stack(rec, 1).numpy()]
        ok_s = dec == ids[:, cmds]
        ni = np.searchsorted(valid, ans - 1, side="right") - 1
        pv = pred[:, ans - 1]
        sok.append(ok_s)
        st_at_ans.append(ok_s[:, ni])
        aok.append(pv == xb[:, ans])
        dig.append((pv >= s18.T_DIG) & (pv < s18.T_DIG + s18.NV))
        wtok.append(pv[pv != xb[:, ans]])

        sok, aok, dig, sa = (np.concatenate(v) for v in (sok, aok, dig, st_at_ans))
        n_ans = aok.size
        n_wrong = int((~aok).sum())
        state_ok_wrong = int((sa & ~aok).sum())
        wrong_digits = float(dig[~aok].mean()) if n_wrong else None
        wt = np.bincount(np.concatenate(wtok), minlength=s18.V) if n_wrong else np.zeros(s18.V, dtype=np.int64)
        top_tokens = {tn.get(int(k), str(int(k))): int(wt[k]) for k in np.argsort(-wt)[:6] if wt[k]}
        out["cells"][f"{L}_{S}"] = {
            "answers": int(n_ans),
            "answer_mean": float(aok.mean()),
            "answer_final": float(aok[:, -1].mean()),
            "state_ok_snaps": float(sok.mean()),
            "state_ok_at_answers": float(sa.mean()),
            "wrong_total": n_wrong,
            "wrong_with_state_ok": state_ok_wrong,
            "wrong_digits_fraction": wrong_digits,
            "wrong_nondigit_fraction": (1.0 - wrong_digits) if wrong_digits is not None else None,
            "wrong_tokens": top_tokens,
        }
        print(
            f"diag sw_s9 {L}_{S}: mean={aok.mean():.3f} final={aok[:,-1].mean():.3f} state_ok={sa.mean():.4f} "
            f"wrong={n_wrong}/{n_ans} (state_ok={state_ok_wrong}) nondigit_frac={out['cells'][f'{L}_{S}']['wrong_nondigit_fraction']} tokens={top_tokens}",
            flush=True,
        )

    out_path = os.path.join(OUT25, "diag_sw_s9.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("Suppl-3 complete ->", out_path, flush=True)


if __name__ == "__main__":
    main()
