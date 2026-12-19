"""Suppl-2: Unified ablation study on all 8 held-out models (sw and ad, seeds 9..12).

Evaluates on L=64 (S=8) and L=1024 (S in {1, 8, 64}):
  - norm_clip (Frobenius cap q=0.95)
  - random_heads (same count as state heads, excluding state heads, joint K=1024 at selected position)
  - per_head_indep (independent K=1024 per state head; for >=2 state heads)
  - wrong_position (state heads snapped at opposite position: eq for swap, cmd for perm; cross-checked from stage22)
Combines with existing base (no snap), state_only (v2), and full_v3 (stage22) into ablations_s9_12.json.
"""
import json
import os
import numpy as np
import torch

import stage18_official as s18
import stage18b_snap as s18b
import fla_compat as fc
from stage22_choose import PART, load as load_res
from stage25_common import OUT25, cut_list, eval_timed, fit_joint_codebook, parse_heads, stage22_config


def load_existing_variants(name: str, seed: int):
    at, h1, h2, _ = stage22_config(name, seed)
    opp = "eq" if at == "cmd" else "cmd"
    base_eval = load_res(f"stage18{name}_eval_s{seed}.json")
    v2_sel = load_res(f"stage19d{name}_thr0.25{PART[at]}_K1024_v2_selected_K1024_s{seed}.json")
    opp_sel = load_res(f"stage19d{name}_thr0.25{PART[opp]}_K1024_v2_selected_K1024_s{seed}.json")
    if h2:
        v3_sel = load_res(f"stage19d{name}_thr0.25{PART[at]}_K1024_v3b_union_K1024_s{seed}.json")
    else:
        v3_sel = v2_sel

    def pick_cells(d, prefix=""):
        out = {}
        for L, S in ((64, 8), (1024, 1), (1024, 8), (1024, 64)):
            k = f"{prefix}{L}_{S}"
            v = d[k]
            if isinstance(v, dict):
                out[f"{L}_{S}"] = {"mean": v["mean"], "final": v["final"], "all_correct": v["all_correct"]}
            else:
                out[f"{L}_{S}"] = {"mean": v[0], "final": v[1], "all_correct": v[2]}
        return out

    return {
        "base": pick_cells(base_eval, "base_"),
        "wrong_position": pick_cells(opp_sel),
        "state_only": pick_cells(v2_sel),
        "full_v3": pick_cells(v3_sel),
    }


@torch.no_grad()
def fit_norm_clip(net, q: float = 0.95):
    nl = len(net.model.layers)
    rng, seen = np.random.default_rng(41), []
    for _ in range(4):
        xb = s18.make_batch(16, 64, 8, rng)[0]
        s18b.run_pieces(
            net,
            torch.from_numpy(xb).cuda(),
            cut_list(xb[0], "cmd", 1),
            lambda cache, n: seen.append(torch.stack([cache[li]["recurrent_state"].float().flatten(2).norm(dim=-1) for li in range(nl)], 1)),
        )
    cap = torch.quantile(torch.cat(seen, 0), q, dim=0)

    def clip_fn(cache, n):
        norms = torch.stack([cache[li]["recurrent_state"].float().flatten(2).norm(dim=-1) for li in range(nl)], 1)
        f = (cap / norms.clamp(min=1e-8)).clamp(max=1.0)
        for li in range(nl):
            st = cache[li]["recurrent_state"]
            st.mul_(f[:, li, :, None, None].to(st.dtype))

    return clip_fn


def eval_cells(net, at: str, snap_fn, n_seq: int = 64, batch: int = 32):
    out = {}
    for L, S in ((64, 8), (1024, 8)):
        r = eval_timed(net, L, S, at, 1, snap_fn=snap_fn, n_seq=n_seq, batch=batch, warmup=False)
        out[f"{L}_{S}"] = {"mean": r["mean"], "final": r["final"], "all_correct": r["all_correct"]}
    return out


def main():
    torch.cuda.set_per_process_memory_fraction(0.55)
    out_path = os.path.join(OUT25, "ablations_s9_12.json")
    results = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            results = json.load(fh)

    for name, task in (("sw", "swap"), ("ad", "perm")):
        s18.set_task(task)
        for seed in (9, 10, 11, 12):
            mkey = f"{name}_s{seed}"
            at, h1, h2, _ = stage22_config(name, seed)
            h1_parsed = parse_heads(h1)

            entry = results.get(mkey, load_existing_variants(name, seed))
            entry["meta"] = {"task": task, "seed": seed, "position": at, "state_heads": h1, "format_heads": h2}

            need = [k for k in ("norm_clip", "random_heads") if k not in entry]
            if len(h1_parsed) >= 2 and "per_head_indep" not in entry:
                need.append("per_head_indep")
            if not need:
                print(f"[skip] {mkey} ablations complete", flush=True)
                continue

            net = fc.load_official(seed, name=name)

            if "norm_clip" not in entry:
                clip_fn = fit_norm_clip(net, q=0.95)
                entry["norm_clip"] = eval_cells(net, "cmd", clip_fn)
                print(f"{mkey} norm_clip 1024_8={entry['norm_clip']['1024_8']['final']:.3f}", flush=True)

            if "random_heads" not in entry:
                pool = [(li, h) for li in range(18) for h in range(8) if (li, h) not in h1_parsed]
                rrng = np.random.default_rng(10_000 + seed + (0 if name == "sw" else 100))
                pick_idx = sorted(rrng.choice(len(pool), size=len(h1_parsed), replace=False).tolist())
                rand_heads = [pool[i] for i in pick_idx]
                rand_fn = fit_joint_codebook(net, [rand_heads], at, K=1024, fit_seqs=512, batch=64)
                entry["random_heads"] = eval_cells(net, at, rand_fn)
                entry["random_heads"]["picked"] = [f"L{li}H{h}" for li, h in rand_heads]
                print(f"{mkey} random_heads ({entry['random_heads']['picked']}) 1024_8={entry['random_heads']['1024_8']['final']:.3f}", flush=True)

            if len(h1_parsed) >= 2 and "per_head_indep" not in entry:
                indep_fn = fit_joint_codebook(net, [[h] for h in h1_parsed], at, K=1024, fit_seqs=512, batch=64)
                entry["per_head_indep"] = eval_cells(net, at, indep_fn)
                print(f"{mkey} per_head_indep 1024_8={entry['per_head_indep']['1024_8']['final']:.3f}", flush=True)
            elif len(h1_parsed) == 1:
                entry["per_head_indep"] = entry["state_only"]

            results[mkey] = entry
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)

            del net
            torch.cuda.empty_cache()

    print("Suppl-2 complete ->", out_path, flush=True)


if __name__ == "__main__":
    main()
