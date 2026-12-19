"""Stage 7c: a fair attempt at the GRU baseline on A5.

In stage 7 the GRU got the same budget as the linear memory (6000 steps on length <= 32, then 4000
on length 128, lr 3e-3) and did not learn A5 even inside the training range: the loss blew up when
the length jumped from 32 to 128. That says nothing about what a GRU can do. Here it gets a budget
of its own: more steps, a smaller learning rate and a gradual length curriculum (2, 4, ..., 128).

Run:  python stage7c_gru.py --run a5_gru:0 [--hidden 256] [--steps 40000] [--lr 1e-3]
Result: results/stage7c_a5_gru_s0.json
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import stage7_a5 as s7
from stage1_eigen import OUT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--tag", default="", help="suffix for the result file (non-default budgets)")
    args = p.parse_args()
    name, seed = args.run.split(":")
    group, seed = name.split("_")[0], int(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = s7.Task(group, s7.PRESETS[group]["tokens"], device)
    torch.manual_seed(seed)
    net = s7.GRUNet(task.n_tok, task.n_state, args.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    sched = s7.lr_schedule(opt, args.steps)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(args.steps):
        # length doubles 2 -> 128 over the first 60% of training, then stays at 128
        L = min(128, 2 ** (1 + int(7 * step / (0.6 * args.steps))))
        x, ys = task.batch(args.batch, L, gen)
        logits = net(x)
        loss = F.cross_entropy(logits.reshape(-1, task.n_state), ys.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            acc = (logits.argmax(-1) == ys).float().mean().item()
            log.append([step, L, round(loss.item(), 5), round(acc, 4)])
            print(f"step {step} len {L}: CE {loss.item():.4f} acc {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
    res = {"group": group, "variant": "gru", "seed": seed, "hidden": args.hidden, "steps": args.steps, "lr": args.lr,
           "params": sum(q.numel() for q in net.parameters()), "train_seconds": round(time.time() - t0, 1),
           "train_log": log}
    net.eval()
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    with torch.no_grad():
        for L, B, tag in [(2048, 256, "len_a"), (8192, 64, "len_b")]:
            x, ys = task.batch(B, L, gen)
            c = net(x).argmax(-1) == ys
            res[tag] = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                        "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                                      for a, b in [(0, 128), (128, 512), (512, L)]}}
    torch.save({"net": net.state_dict(), "args": vars(args)}, os.path.join(OUT, "models", f"stage7c_{name}{args.tag}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage7c_{name}{args.tag}_s{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "train_log"}), flush=True)


if __name__ == "__main__":
    main()
