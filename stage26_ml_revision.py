"""Stage 26 lightweight GPU experiments for the Machine Learning (Springer) revision.

Runs in one unified per-model pass (no duplicate model loads or duplicate L=4096 none runs) and saves
incrementally per model to results/stage26_ml/:
  - base_ultra_s9_12.json : Exp-A unsnapped Base on all 8 models at L in {2048, 4096}, S in {8, 64}
  - sparse_4096_s9_12.json: Exp-B sparse snapping (every in {8, 16}) on all 8 models at L=4096, S in {8, 64}
  - k_sensitivity.json    : Exp-C K in {128,256,512,1024,2048} on 4 models + sw_s9 K=2048 mitigation test
"""
import json
import os
import time
import numpy as np
import torch

import stage18_official as s18
import stage18b_snap as s18b
import fla_compat as fc
from stage19b_proto import sid
from stage25_common import cut_list, eval_timed, parse_heads, stage22_config

OUT26 = os.path.join(s18.OUT, "stage26_ml")
os.makedirs(OUT26, exist_ok=True)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def load_or_empty(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return default


@torch.no_grad()
def fit_codebook_with_stats(net, head_groups, at: str, K: int, fit_seqs: int = 512, batch: int = 64, F_cached=None, scale_cached=None, tabs_collect=True):
    """Fit joint k-means codebook(s) with RMS scaling and return (snap_fn, fit_seconds, stats, F_all, scale)."""
    t0 = time.perf_counter()
    all_heads = sorted({h for g in head_groups for h in g})
    head_idx = {h: i for i, h in enumerate(all_heads)}
    groups = [[head_idx[h] for h in g] for g in head_groups]
    H, D = len(all_heads), 128 * 128
    R = torch.randn(D, 512, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) / 128.0

    def mem_of(cache, idx):
        return torch.stack([cache[all_heads[i][0]]["recurrent_state"][:, all_heads[i][1]].float().flatten(1) for i in idx], 1)

    if F_cached is None or scale_cached is None:
        feats = []
        rng = np.random.default_rng(61)
        n_sub = max(1, batch // 16)
        for _ in range(0, fit_seqs, batch):
            xb = np.concatenate([s18.make_batch(16, 64, 8, rng)[0] for _ in range(n_sub)], 0)
            cuts = cut_list(xb[0], at, every=1)
            s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cuts, lambda cache, n: feats.append((mem_of(cache, range(H)) @ R).half().cpu()))
        F_all = torch.cat(feats, 0)
        del feats
        scale = torch.stack([(F_all[:, h].float() - F_all[:, h].float().mean(0)).pow(2).sum(1).mean().sqrt() for h in range(H)])
    else:
        F_all, scale = F_cached, scale_cached

    jc = []
    for idx in groups:
        X = torch.cat([F_all[:, h].float() / scale[h] for h in idx], 1).cuda()
        C = s18b.kmeans(X, K, iters=30, seed=0)
        jc.append(torch.cat([C, torch.full((K - len(C), C.shape[1]), 1e6, device="cuda")]))
        del X
    scale_gpu = scale.cuda()

    def assign(g, m):
        f = (m @ R) / scale_gpu[groups[g]][None, :, None]
        return torch.cdist(f.flatten(1), jc[g]).argmin(1)

    flat = [i for idx in groups for i in idx]
    off = np.cumsum([0] + [len(idx) for idx in groups])
    sums = [torch.zeros(len(idx), K, D, device="cuda") for idx in groups]
    cnt = [torch.zeros(K, device="cuda") for _ in groups]
    tabs = torch.zeros(K, 120) if tabs_collect else None
    prev_label = int(at == "eq")

    rng = np.random.default_rng(61)
    n_sub = max(1, batch // 16)
    for _ in range(0, fit_seqs, batch):
        batches = [s18.make_batch(16, 64, 8, rng) for _ in range(n_sub)]
        xb = np.concatenate([b[0] for b in batches], 0)
        st = np.concatenate([b[2] for b in batches], 0)
        cmd_of = batches[0][3]
        cuts = cut_list(xb[0], at, every=1)
        cmds = [cmd_of[q - 1] - prev_label for q in cuts if 0 < q < xb.shape[1]]
        ids = sid(np.concatenate([np.tile(np.arange(s18.NV), (len(xb), 1, 1)), st], 1)) if tabs_collect else None

        def acc(cache, n):
            m = mem_of(cache, flat)
            for g in range(len(groups)):
                mg = m[:, off[g] : off[g + 1]]
                j = assign(g, mg)
                for k in range(mg.shape[1]):
                    sums[g][k].index_add_(0, j, mg[:, k])
                cnt[g].index_add_(0, j, torch.ones(len(j), device="cuda"))
                if tabs_collect and g == 0:
                    tabs.index_put_((j.cpu(), torch.from_numpy(ids[:, cmds[n]])), torch.ones(len(j)), accumulate=True)

        s18b.run_pieces(net, torch.from_numpy(xb).cuda(), cuts, acc)

    code = [(sums[g] / cnt[g].clamp(min=1)[None, :, None]).half() for g in range(len(groups))]
    used_g0 = int((cnt[0] > 0).sum().item())
    del sums, cnt
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - t0

    purity = float((tabs.max(1).values.sum() / tabs.sum()).item()) if tabs_collect else None

    def snapper(cache, n):
        for g, idx in enumerate(groups):
            j = assign(g, mem_of(cache, idx))
            for k, i in enumerate(idx):
                st_t = cache[all_heads[i][0]]["recurrent_state"]
                st_t[:, all_heads[i][1]] = code[g][k, j].view(-1, 128, 128).to(st_t.dtype)

    stats = {"K": K, "fit_seqs": fit_seqs, "fit_seconds": fit_seconds, "used_codewords": used_g0, "fit_purity": purity}
    return snapper, stats, F_all, scale


def main():
    torch.cuda.set_per_process_memory_fraction(0.55)
    p_a = os.path.join(OUT26, "base_ultra_s9_12.json")
    p_b = os.path.join(OUT26, "sparse_4096_s9_12.json")
    p_c = os.path.join(OUT26, "k_sensitivity.json")

    res_a = load_or_empty(p_a, {"models": {}})
    res_b = load_or_empty(p_b, {"models": {}})
    res_c = load_or_empty(p_c, {"k_sweep": {}, "sw_s9_mitigation": {}})

    k_sweep_targets = {"sw_s9", "sw_s10", "ad_s9", "ad_s10"}

    for name, task in (("sw", "swap"), ("ad", "perm")):
        s18.set_task(task)
        for seed in (9, 10, 11, 12):
            mkey = f"{name}_s{seed}"
            at, h1, h2, _ = stage22_config(name, seed)
            head_groups = [parse_heads(h1)] + ([parse_heads(h2)] if h2 else [])

            need_a = mkey not in res_a["models"]
            need_b = mkey not in res_b["models"]
            need_c_sweep = (mkey in k_sweep_targets) and (mkey not in res_c["k_sweep"])
            need_c_mit = (mkey == "sw_s9") and (len(res_c["sw_s9_mitigation"]) < 2)
            if not (need_a or need_b or need_c_sweep or need_c_mit):
                print(f"[skip] {mkey} all Stage 26 tasks complete", flush=True)
                continue

            net = fc.load_official(seed, name=name)

            # Shared L=4096 none baseline for both Exp-A and Exp-B (n_seq=32, batch=8)
            entry_a = res_a["models"].get(mkey, {"task": task, "seed": seed, "cells": {}})
            entry_b = res_b["models"].get(mkey, {"task": task, "seed": seed, "position": at, "eval_batch": 8, "n_seq": 32, "spacings": {}})

            if need_a or need_b:
                for S in (8, 64):
                    if str(S) not in entry_b["spacings"] or "none" not in entry_b["spacings"][str(S)]:
                        r_none_4k = eval_timed(net, 4096, S, at, 1, snap_fn=None, n_seq=32, batch=8, warmup=(S == 8))
                        entry_b["spacings"].setdefault(str(S), {})["none"] = r_none_4k
                        entry_a["cells"][f"4096_{S}"] = r_none_4k
                        print(f"[Exp-A/B none] {mkey} 4096_{S}: final={r_none_4k['final']:.3f} ({r_none_4k['seconds']:.1f}s)", flush=True)
                if need_a:
                    for S in (8, 64):
                        ck = f"2048_{S}"
                        if ck not in entry_a["cells"]:
                            try:
                                r2 = eval_timed(net, 2048, S, at, 1, snap_fn=None, n_seq=64, batch=16, warmup=False)
                            except torch.cuda.OutOfMemoryError:
                                torch.cuda.empty_cache()
                                r2 = eval_timed(net, 2048, S, at, 1, snap_fn=None, n_seq=64, batch=8, warmup=False)
                            entry_a["cells"][ck] = r2
                            print(f"[Exp-A base] {mkey} {ck}: final={r2['final']:.3f} ({r2['seconds']:.1f}s)", flush=True)
                    res_a["models"][mkey] = entry_a
                    save_json(p_a, res_a)

            if need_b:
                snap_1024, fit_stats, _, _ = fit_codebook_with_stats(net, head_groups, at, K=1024, fit_seqs=512, batch=64, tabs_collect=False)
                entry_b["fit_seconds"] = fit_stats["fit_seconds"]
                for S in (8, 64):
                    r_none_4k = entry_b["spacings"][str(S)]["none"]
                    for ev in (8, 16):
                        if str(ev) in entry_b["spacings"][str(S)]:
                            continue
                        r_sp = eval_timed(net, 4096, S, at, ev, snap_fn=snap_1024, n_seq=32, batch=8, warmup=(S == 8 and ev == 8))
                        r_sp["slowdown_vs_none"] = r_sp["seconds"] / r_none_4k["seconds"]
                        entry_b["spacings"][str(S)][str(ev)] = r_sp
                        print(f"[Exp-B 4096] {mkey} S={S:2d} every={ev:2d}: mean={r_sp['mean']:.3f} final={r_sp['final']:.3f} all={r_sp['all_correct']:.2f} ({r_sp['seconds']:.1f}s, {r_sp['slowdown_vs_none']:.2f}x)", flush=True)
                res_b["models"][mkey] = entry_b
                save_json(p_b, res_b)
                del snap_1024
                torch.cuda.empty_cache()

            if need_c_sweep:
                F_cached, scale_cached = None, None
                k_res = {}
                for K in (128, 256, 512, 1024, 2048):
                    snap_k, st_k, F_cached, scale_cached = fit_codebook_with_stats(
                        net, head_groups, at, K=K, fit_seqs=512, batch=64, F_cached=F_cached, scale_cached=scale_cached, tabs_collect=True
                    )
                    r_k = eval_timed(net, 1024, 8, at, 8, snap_fn=snap_k, n_seq=64, batch=32, warmup=(K == 128))
                    k_res[str(K)] = {**st_k, "1024_8_every8": r_k}
                    print(f"[Exp-C K-sweep] {mkey} K={K:4d}: purity={st_k['fit_purity']:.4f} used={st_k['used_codewords']:4d} | 1024_8 ev8 final={r_k['final']:.3f} all={r_k['all_correct']:.2f}", flush=True)
                    del snap_k
                    torch.cuda.empty_cache()
                res_c["k_sweep"][mkey] = k_res
                save_json(p_c, res_c)
                del F_cached, scale_cached

            if need_c_mit:
                for label, K_val, fseq in (("K2048_fit512", 2048, 512), ("K2048_fit1024", 2048, 1024)):
                    if label in res_c["sw_s9_mitigation"]:
                        continue
                    snap_m, st_m, _, _ = fit_codebook_with_stats(net, head_groups, at, K=K_val, fit_seqs=fseq, batch=64, tabs_collect=True)
                    mit_cells = {}
                    for L_m, S_m, ev_m, ns_m, bs_m in (
                        (2048, 1, 1, 32, 16),
                        (2048, 1, 8, 32, 16),
                        (4096, 8, 1, 16, 8),
                        (4096, 8, 8, 32, 8),
                    ):
                        r_m = eval_timed(net, L_m, S_m, at, ev_m, snap_fn=snap_m, n_seq=ns_m, batch=bs_m, warmup=False)
                        mit_cells[f"{L_m}_{S_m}_ev{ev_m}"] = r_m
                        print(f"[Exp-C mit {label}] sw_s9 {L_m}_{S_m} ev={ev_m}: mean={r_m['mean']:.3f} final={r_m['final']:.3f} all={r_m['all_correct']:.2f}", flush=True)
                    res_c["sw_s9_mitigation"][label] = {**st_m, "cells": mit_cells}
                    save_json(p_c, res_c)
                    del snap_m
                    torch.cuda.empty_cache()

            del net
            torch.cuda.empty_cache()

    print("Stage 26 complete ->", OUT26, flush=True)


if __name__ == "__main__":
    main()
