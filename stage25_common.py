"""Shared helpers for Stage 25 INS supplementary experiments (pure PyTorch via fla_compat)."""
import json
import os
import time
import numpy as np
import torch

import stage18_official as s18
import stage18b_snap as s18b
import fla_compat as fc
from stage22_choose import PART, load as load_res, position

OUT25 = os.path.join(s18.OUT, "stage25_ins")
os.makedirs(OUT25, exist_ok=True)


def stage22_config(name: str, seed: int):
    """Return exact frozen Stage 22 (position, state_heads, heads2) for a held-out model."""
    at, amean = position(name, seed)
    b = f"stage19d{name}_thr0.25{PART[at]}_K1024"
    crit = load_res(f"{b}_v2_criteria_s{seed}.json")
    fmt = load_res(f"{b}_v3_format_s{seed}.json")
    state_heads = crit["heads"]
    heads2 = fmt["heads2"]
    return at, state_heads, heads2, amean


def parse_heads(hlist):
    return [(int(h[1:].split("H")[0]), int(h.split("H")[1])) for h in hlist]


def cut_list(x_row, at: str, every: int = 1):
    """Snap positions (exclusive token indices) every `every` commands at `cmd` or `eq`."""
    ends = s18b.command_ends(x_row)
    selected_ends = ends[every - 1 :: every]
    if at == "cmd":
        return [e + 1 for e in selected_ends]
    toks = x_row.tolist()
    return [toks.index(s18.T_EQ, e - s18.CMD_LEN + 1, e) + 1 for e in selected_ends]


@torch.no_grad()
def fit_joint_codebook(net, head_groups, at: str, K: int = 1024, fit_seqs: int = 512, batch: int = 64):
    """Reproduce stage19d_groups.py joint whole-memory k-means codebook fitting for given head groups."""
    all_heads = sorted({h for g in head_groups for h in g})
    head_idx = {h: i for i, h in enumerate(all_heads)}
    groups = [[head_idx[h] for h in g] for g in head_groups]
    H, D = len(all_heads), 128 * 128
    R = torch.randn(D, 512, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) / 128.0

    def mem_of(cache, idx):
        return torch.stack([cache[all_heads[i][0]]["recurrent_state"][:, all_heads[i][1]].float().flatten(1) for i in idx], 1)

    feats = []
    rng = np.random.default_rng(61)
    n_sub = max(1, batch // 16)
    for _ in range(0, fit_seqs, batch):
        xb = np.concatenate([s18.make_batch(16, 64, 8, rng)[0] for _ in range(n_sub)], 0)
        cuts = cut_list(xb[0], at, every=1)
        s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cuts, lambda cache, n: feats.append((mem_of(cache, range(H)) @ R).half().cpu()))
    F_all = torch.cat(feats, 0)  # (N, H, 512)
    del feats
    scale = torch.stack([(F_all[:, h].float() - F_all[:, h].float().mean(0)).pow(2).sum(1).mean().sqrt() for h in range(H)])

    jc = []
    for g, idx in enumerate(groups):
        X = torch.cat([F_all[:, h].float() / scale[h] for h in idx], 1).cuda()
        C = s18b.kmeans(X, K, iters=30, seed=0)
        jc.append(torch.cat([C, torch.full((K - len(C), C.shape[1]), 1e6, device="cuda")]))
        del X
    del F_all
    scale = scale.cuda()

    def assign(g, m):
        f = (m @ R) / scale[groups[g]][None, :, None]
        return torch.cdist(f.flatten(1), jc[g]).argmin(1)

    flat = [i for idx in groups for i in idx]
    off = np.cumsum([0] + [len(idx) for idx in groups])
    sums = [torch.zeros(len(idx), K, D, device="cuda") for idx in groups]
    cnt = [torch.zeros(K, device="cuda") for _ in groups]

    rng = np.random.default_rng(61)
    for _ in range(0, fit_seqs, batch):
        xb = np.concatenate([s18.make_batch(16, 64, 8, rng)[0] for _ in range(n_sub)], 0)
        cuts = cut_list(xb[0], at, every=1)

        def acc(cache, n):
            m = mem_of(cache, flat)
            for g in range(len(groups)):
                mg = m[:, off[g] : off[g + 1]]
                j = assign(g, mg)
                for k in range(mg.shape[1]):
                    sums[g][k].index_add_(0, j, mg[:, k])
                cnt[g].index_add_(0, j, torch.ones(len(j), device="cuda"))

        s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cuts, acc)

    code = [(sums[g] / cnt[g].clamp(min=1)[None, :, None]).half() for g in range(len(groups))]
    del sums, cnt

    def snapper(cache, n):
        for g, idx in enumerate(groups):
            j = assign(g, mem_of(cache, idx))
            for k, i in enumerate(idx):
                st = cache[all_heads[i][0]]["recurrent_state"]
                st[:, all_heads[i][1]] = code[g][k, j].view(-1, 128, 128).to(st.dtype)

    return snapper


@torch.no_grad()
def eval_timed(net, L: int, S: int, at: str, every, snap_fn=None, n_seq: int = 64, batch: int = 16, seed0: int = 1234, warmup: bool = False):
    """Evaluate accuracy and GPU wall-clock runtime (excluding batch generation)."""
    if warmup:
        xb_w = s18.make_batch(min(batch, n_seq), min(L, 128), min(S, 8), np.random.default_rng(0))[0]
        xw = torch.from_numpy(xb_w).cuda()
        if snap_fn is None:
            s18.run_chunked(net, xw, piece=2048)
        else:
            s18b.run_pieces(net, xw, cut_list(xb_w[0], at, every), snap_fn)
        torch.cuda.synchronize()

    rg = np.random.default_rng(seed0 + 1000 * L + S)
    oks = []
    tot_tokens = 0
    total_time = 0.0
    n_cuts = None
    for i in range(0, n_seq, batch):
        bs = min(batch, n_seq - i)
        if bs > 16 and bs % 16 == 0:
            sub = [s18.make_batch(16, L, S, rg) for _ in range(bs // 16)]
            xb = np.concatenate([b[0] for b in sub], 0)
            ans = sub[0][1]
        else:
            xb, ans, _, _ = s18.make_batch(bs, L, S, rg)
        x = torch.from_numpy(xb).cuda()
        tot_tokens += x.numel()
        cuts = cut_list(xb[0], at, every) if snap_fn is not None else None
        if n_cuts is None and cuts is not None:
            n_cuts = len([c for c in cuts if 0 < c < x.shape[1]])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if snap_fn is None:
            pred = s18.run_chunked(net, x, piece=2048)
        else:
            pred, _ = s18b.run_pieces(net, x, cuts, snap_fn)
        torch.cuda.synchronize()
        total_time += time.perf_counter() - t0
        oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())

    ok = torch.cat(oks, 0)
    return {
        "mean": ok.mean().item(),
        "final": ok[:, -1].mean().item(),
        "all_correct": ok.all(1).float().mean().item(),
        "seconds": total_time,
        "ms_per_trace": 1000.0 * total_time / n_seq,
        "tokens_per_sec": tot_tokens / total_time,
        "cuts": n_cuts or 0,
    }
