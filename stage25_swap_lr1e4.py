"""Suppl-4: Learning-rate sensitivity check for swap longer-training control (lr=1e-4) using fla_compat.py.

First benchmarks 10 steps on seed 9 to compute wall-clock time; runs 4 seeds if total <= 90 min,
else runs 2 seeds (9, 10) or 1 seed (9) so execution stays strictly time-boxed.
Saves under results/stage25_ins/stage25swL2_*_s{s}.json (never modifies stage18swL_*).
"""
import argparse
import json
import os
import time
import numpy as np
import torch

import stage18_official as s18
import fla_compat as fc
from stage25_common import OUT25


def train_more_compat(seed: int, lr: float = 1e-4, stages=((128, 16), (256, 32)), samples: int = 15000, max_mult: int = 8, target: float = 0.98, check_every: int = 100):
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    net = fc.load_official(seed, name="sw")
    net.grad_ckpt = True
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    per_stage = samples // 36
    warm = max(1, int(0.05 * per_stage * 4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))

    log, step, stage, in_stage, used, secs, failed = [], 0, 0, 0, [], [], False
    t0 = time.time()
    while stage < len(stages):
        L, S = stages[stage]
        tokens = s18.make_batch(1, L, S, np.random.default_rng(0))[0].shape[1]
        bs = next(b for b in (3, 2, 1) if b * tokens <= 6000 or b == 1)
        accum = 36 // bs
        if in_stage == 0:
            print(f"stage ({L}, {S}): {tokens} tokens/trace, {bs} x {accum} accum", flush=True)
        net.train()
        for _ in range(accum):
            x = torch.from_numpy(s18.make_batch(bs, L, S, rng)[0]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(input_ids=x, labels=x)
            (out.loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        in_stage += 1
        done = False
        if in_stage % check_every == 0 or in_stage == per_stage * max_mult:
            acc = s18.evaluate(net, L, S, n_seq=64, batch=16, seed=70_000 + step)
            el = time.time() - t0
            log.append([step, L, S, round(out.loss.item(), 4), round(acc["mean"], 4), round(acc["final"], 4), round(el)])
            print(f"  step {step} ({L}, {S}, {in_stage}) loss={out.loss.item():.4f} mean={acc['mean']:.3f} final={acc['final']:.3f} {el:.0f}s", flush=True)
            done = in_stage >= per_stage and acc["mean"] >= target
            if not done and in_stage >= per_stage * max_mult:
                done = failed = True
        if done:
            used.append(in_stage)
            secs.append(round(time.time() - t0))
            print(f"  stage ({L}, {S}) ended after {in_stage} steps (failed={failed})", flush=True)
            stage, in_stage = stage + 1, 0
            if failed:
                break

    train_info = {"seed": seed, "lr": lr, "stages": list(stages), "train_seconds": round(time.time() - t0), "steps_per_stage": used, "seconds_at_stage_end": secs, "failed": failed, "log": log}
    with open(os.path.join(OUT25, f"stage25swL2_train_s{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump(train_info, fh, indent=2)

    net.eval()
    eval_res = {}
    for L in (64, 128, 256, 512, 1024, 2048, 4096):
        for S in (1, 8, 16, 32, 64):
            if S > L:
                continue
            r = s18.evaluate(net, L, S, n_seq=64, batch=16)
            eval_res[f"base_{L}_{S}"] = r
    passes_12 = all(eval_res[f"base_{L}_{S}"]["final"] >= 0.95 for L in (64, 256, 512, 1024) for S in (1, 8, 64))
    eval_res["passes_12_cells"] = passes_12
    with open(os.path.join(OUT25, f"stage25swL2_eval_s{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump(eval_res, fh, indent=2)
    print(f"seed {seed} done in {train_info['train_seconds']}s | passes_12_cells={passes_12} | 1024_8={eval_res['base_1024_8']['final']:.3f} | 4096_32={eval_res['base_4096_32']['final']:.3f}", flush=True)
    return train_info, eval_res


def benchmark_speed():
    net = fc.load_official(9, name="sw")
    net.grad_ckpt = True
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    rng = np.random.default_rng(1009)
    times = []
    for L, S in ((128, 16), (256, 32)):
        tokens = s18.make_batch(1, L, S, np.random.default_rng(0))[0].shape[1]
        bs = next(b for b in (3, 2, 1) if b * tokens <= 6000 or b == 1)
        accum = 36 // bs
        net.train()
        # warmup 1 step
        for _ in range(accum):
            x = torch.from_numpy(s18.make_batch(bs, L, S, rng)[0]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(input_ids=x, labels=x)
            (out.loss / accum).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            for _ in range(accum):
                x = torch.from_numpy(s18.make_batch(bs, L, S, rng)[0]).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = net(input_ids=x, labels=x)
                (out.loss / accum).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        sec_per_step = (time.perf_counter() - t0) / 5.0
        times.append(sec_per_step)
        print(f"bench ({L}, {S}): {sec_per_step:.2f}s/step (416 steps ≈ {416 * sec_per_step / 60:.1f} min)", flush=True)
    del net, opt
    torch.cuda.empty_cache()
    est_per_seed_min = 416 * sum(times) / 60.0 + 3.0
    print(f"Estimated time per seed (~500 steps/stage): {est_per_seed_min * 500 / 416:.1f} min", flush=True)
    return est_per_seed_min * 500 / 416


def main():
    torch.cuda.set_per_process_memory_fraction(0.55)
    s18.set_task("swap")
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    a = p.parse_args()
    if a.seeds is not None:
        seeds = a.seeds
    else:
        est_min = benchmark_speed()
        if est_min * 4 <= 90.0:
            seeds = [9, 10, 11, 12]
        elif est_min * 2 <= 90.0:
            seeds = [9, 10]
        else:
            seeds = [9]
        print(f"Auto-selected seeds for <=90 min budget: {seeds}", flush=True)
    for s in seeds:
        if os.path.exists(os.path.join(OUT25, f"stage25swL2_eval_s{s}.json")):
            print(f"[skip] seed {s} already exists", flush=True)
            continue
        train_more_compat(s)


if __name__ == "__main__":
    main()
