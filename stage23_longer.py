"""Stage 23: control "longer training" (inside WSL, like stage18_official.py).

A model that finished the curriculum (8, 1), (16, 2), (32, 4), (64, 8) is trained further on longer stages, by default
(128, 16) and (256, 32): the same doubling as the paper's curriculum, again 8 prints per trace. Rule for every stage as
in stage18_official.py with --max-mult: at least 15,000 // 36 = 416 optimizer steps of 36 traces, then until the answers
on 64 fresh traces of that stage reach 0.98 (checked every 100 steps), at most max_mult times 416 steps.

Differences from the first four stages, all forced by this being a continuation:
  the optimizer starts fresh (the finished runs kept only the weights), with the same 83 warm-up steps to the peak
  learning rate 5e-4, which then stays constant;
  36 traces per optimizer step as before, but split as bs x accum with bs = the largest of 3, 2, 1 for which
  bs * (tokens of one trace) <= 6000, so that a step fits next to another job on the 16 GB card.

The result is saved under the name <name>L: results/models/stage18<name>L_s<seed>.pt, stage18<name>L_train_s<seed>.json,
and the no-snap table stage18<name>L_eval_s<seed>.json (keys base_<commands>_<spacing>).

    python stage23_longer.py 9 --name sw --task swap
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import stage18_official as o


def train_more(seed, name, tag, stages, samples=15000, max_mult=8, target=0.98, check_every=100, ckpt_every=50, device="cuda", warm=None, lr=5e-4):
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    net = o.load(seed, device, name)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    per_stage = samples // 36
    warm = warm or max(1, int(0.05 * per_stage * 4))  # the number of warm-up steps of the first four stages (83)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    ck_path = os.path.join(o.OUT, "models", f"stage18{name}{tag}_ckpt_s{seed}.pt")
    log, step, spent, stage, in_stage, used, secs, failed = [], 0, 0.0, 0, 0, [], [], False
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        log, step, spent, stage, in_stage, used, secs = ck["log"], ck["step"], ck["spent"], ck["stage"], ck["in_stage"], ck["used"], ck["secs"]
        print(f"resumed at step {step} (stage {stage}, {in_stage} steps in it)", flush=True)
    t0 = time.time()
    print(f"continuing stage18{name}_s{seed}: stages {stages}, {per_stage} optimizer steps per stage, at most {per_stage * max_mult}, {warm} warm-up steps", flush=True)
    while stage < len(stages):
        L, S = stages[stage]
        tokens = o.make_batch(1, L, S, np.random.default_rng(0))[0].shape[1]
        bs = next(b for b in (3, 2, 1) if b * tokens <= 6000 or b == 1)
        accum = 36 // bs
        if in_stage == 0:
            print(f"stage ({L}, {S}): {tokens} tokens per trace, {bs} traces x {accum} accumulation steps", flush=True)
        net.train()
        for _ in range(accum):
            x = torch.from_numpy(o.make_batch(bs, L, S, rng)[0]).to(device)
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
            acc = o.evaluate(net, L, S, n_seq=64, batch=8, seed=70_000 + step)
            el = spent + time.time() - t0
            log.append([step, L, S, round(out.loss.item(), 4), round(acc["mean"], 4), round(acc["final"], 4), round(el)])
            print(f"step {step}  ({L} commands, spacing {S}, {in_stage} steps in this stage)  loss {out.loss.item():.4f}  "
                  f"answers {acc['mean']:.3f} (last {acc['final']:.3f})  {el:.0f}s", flush=True)
            done = in_stage >= per_stage and acc["mean"] >= target
            if not done and in_stage >= per_stage * max_mult:
                done = failed = True
        if done:
            used.append(in_stage)
            secs.append(round(spent + time.time() - t0))
            print(f"stage ({L}, {S}) ended after {in_stage} steps ({in_stage * 36} traces)" + (" WITHOUT reaching the target" if failed else ""), flush=True)
            stage, in_stage = stage + 1, 0
            if failed:
                break
        if step % ckpt_every == 0 and stage < len(stages):
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "log": log, "step": step, "spent": spent + time.time() - t0, "stage": stage, "in_stage": in_stage, "used": used, "secs": secs},
                       ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    torch.save(net.state_dict(), os.path.join(o.OUT, "models", f"stage18{name}{tag}_s{seed}.pt"))
    with open(os.path.join(o.OUT, f"stage18{name}{tag}_train_s{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "from": f"stage18{name}_s{seed}.pt", "stages": stages, "train_seconds": round(spent + time.time() - t0),
                   "steps_per_stage": used, "seconds_at_stage_end": secs, "failed": failed, "max_mult": max_mult, "lr": lr, "log": log}, fh)
    if os.path.exists(ck_path):
        os.remove(ck_path)
    return net.eval(), failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="sw")
    p.add_argument("--task", default="swap", choices=["perm", "swap"])
    p.add_argument("--tag", default="L", help="appended to the name in the result files")
    p.add_argument("--stages", type=int, nargs="+", default=[128, 16, 256, 32], help="commands and print spacing of each added stage")
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 2048, 4096])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    p.add_argument("--samples", type=int, default=15000)
    p.add_argument("--max-mult", type=int, default=8)
    p.add_argument("--target", type=float, default=0.98)
    p.add_argument("--check-every", type=int, default=100)
    p.add_argument("--warm", type=int, help="warm-up steps (only for short test runs; default: as in the first four stages)")
    p.add_argument("--lr", type=float, default=5e-4, help="peak learning rate of the added stages (stage 23: 5e-4, as in the first four stages)")
    p.add_argument("--mem", type=float, default=0.4, help="cap on this process's share of GPU memory")
    a = p.parse_args()
    o.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    stages = [(a.stages[i], a.stages[i + 1]) for i in range(0, len(a.stages), 2)]
    if os.path.exists(os.path.join(o.OUT, "models", f"stage18{a.name}{a.tag}_s{a.seed}.pt")):
        net, failed = o.load(a.seed, name=a.name + a.tag), False  # training finished earlier; only the table is (re)done
    else:
        net, failed = train_more(a.seed, a.name, a.tag, stages, a.samples, a.max_mult, a.target, a.check_every, warm=a.warm, lr=a.lr)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB", flush=True)
    if not failed:
        o.eval_grid(net, a.seed, a.lengths, a.spacings, name=a.name + a.tag)
