"""Suppl-1: Temporal sparsity sweep (every in {1, 2, 4, 8, 16, 32, 64, inf}) & inference wall-clock overhead
across all 8 held-out models (sw and ad, seeds 9..12), plus L=4096 timing check on seed 10."""
import json
import os
import time
import torch

import stage18_official as s18
import fla_compat as fc
from stage25_common import OUT25, eval_timed, fit_joint_codebook, parse_heads, stage22_config


def main():
    torch.cuda.set_per_process_memory_fraction(0.55)
    out_path = os.path.join(OUT25, "sparse_timing.json")
    results = {"models": {}, "L4096_timing": {}}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            results = json.load(fh)

    intervals = [1, 2, 4, 8, 16, 32, 64]

    for name, task in (("sw", "swap"), ("ad", "perm")):
        s18.set_task(task)
        for seed in (9, 10, 11, 12):
            mkey = f"{name}_s{seed}"
            if mkey in results["models"] and len(results["models"][mkey].get("intervals", {})) == len(intervals) and "none" in results["models"][mkey]:
                print(f"[skip] {mkey} already done", flush=True)
                continue

            at, h1, h2, _ = stage22_config(name, seed)
            head_groups = [parse_heads(h1)] + ([parse_heads(h2)] if h2 else [])
            net = fc.load_official(seed, name=name)

            t_fit0 = time.perf_counter()
            snap_fn = fit_joint_codebook(net, head_groups, at, K=1024, fit_seqs=512, batch=64)
            torch.cuda.synchronize()
            fit_secs = time.perf_counter() - t_fit0

            # Uniform batch=32 (or fallback 16 if OOM) for apples-to-apples latency comparison
            eval_batch = 32
            try:
                r_none = eval_timed(net, 1024, 8, at, 1, snap_fn=None, n_seq=64, batch=eval_batch, warmup=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                eval_batch = 16
                r_none = eval_timed(net, 1024, 8, at, 1, snap_fn=None, n_seq=64, batch=eval_batch, warmup=True)
            print(f"{mkey} ({at}, batch={eval_batch}, h1={'+'.join(h1)}, h2={'+'.join(h2) if h2 else 'none'}) fit={fit_secs:.1f}s | none: final={r_none['final']:.3f} {r_none['seconds']:.2f}s", flush=True)

            # Pure snap kernel overhead timing (measure 128 snap calls on cached state)
            xb_tmp = s18.make_batch(eval_batch, 64, 8, __import__("numpy").random.default_rng(7))[0]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out_tmp = net(input_ids=torch.from_numpy(xb_tmp).cuda(), use_cache=True)
            cache_tmp = out_tmp.past_key_values
            snap_fn(cache_tmp, 0)
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            for _ in range(128):
                snap_fn(cache_tmp, 0)
            torch.cuda.synchronize()
            snap_ms_per_call = 1000.0 * (time.perf_counter() - ts0) / 128.0
            del out_tmp, cache_tmp
            torch.cuda.empty_cache()

            entry = {
                "task": task,
                "seed": seed,
                "position": at,
                "eval_batch": eval_batch,
                "state_heads": h1,
                "format_heads": h2,
                "fit_seconds": fit_secs,
                "snap_ms_per_call": snap_ms_per_call,
                "none": r_none,
                "intervals": {},
            }

            for ev in intervals:
                r = eval_timed(net, 1024, 8, at, ev, snap_fn=snap_fn, n_seq=64, batch=eval_batch, warmup=(ev == intervals[0]))
                r["slowdown_vs_none"] = r["seconds"] / r_none["seconds"]
                entry["intervals"][str(ev)] = r
                print(
                    f"  every={ev:2d} (cuts={r['cuts']:4d}): mean={r['mean']:.3f} final={r['final']:.3f} all={r['all_correct']:.2f} "
                    f"time={r['seconds']:.2f}s ({r['slowdown_vs_none']:.2f}x)",
                    flush=True,
                )

            results["models"][mkey] = entry
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)

            if seed == 10:
                l4_res = {}
                r4_none = eval_timed(net, 4096, 8, at, 1, snap_fn=None, n_seq=16, batch=8, warmup=True)
                l4_res["none"] = r4_none
                for ev in (1, 8, 16, 32):
                    r4 = eval_timed(net, 4096, 8, at, ev, snap_fn=snap_fn, n_seq=16, batch=8, warmup=False)
                    r4["slowdown_vs_none"] = r4["seconds"] / r4_none["seconds"]
                    l4_res[str(ev)] = r4
                    print(f"  L=4096 {mkey} every={ev:2d}: final={r4['final']:.3f} time={r4['seconds']:.2f}s ({r4['slowdown_vs_none']:.2f}x)", flush=True)
                results["L4096_timing"][mkey] = l4_res
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2)

            del net, snap_fn
            torch.cuda.empty_cache()

    print("Suppl-1 complete ->", out_path, flush=True)


if __name__ == "__main__":
    main()
