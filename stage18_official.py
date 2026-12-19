"""Stage 18: the setting of Siems, Grazzi et al. (arXiv 2602.14814) with the official DeltaNet implementation
(flash-linear-attention), run inside WSL (venv ~/fwc_venv).

Task: Python REPL traces of full permutations of 5 variables (S5) with print statements that reveal one variable,
next-token prediction on every token:

    >>> a = 1          (5 lines, a..e = 1..5)
    >>> a, b, c, d, e = c, a, e, b, d
    >>> print('b', b)
    b 1

Model and training as in their appendix A.1: 18 layers, d 512, 8 heads of 128, negative eigenvalues allowed
(beta in [0, 2]), AdamW, peak lr 5e-4, cosine decay to 0.2 of the peak, 5% warm-up, batch 3 with 12 accumulation
steps, bf16; curriculum of 15,000 traces each at (commands, reveal spacing) = (8, 1), (16, 2), (32, 4), (64, 8).

Not stated in the paper and chosen here: word-level vocabulary of 21 tokens (their model has about 265M
parameters, which implies a large tokenizer; this one has 80.6M), a print after every S-th command of a uniformly
chosen variable, the right-hand side is a uniformly random permutation, weight decay 0.01, gradient clipping 1.0,
one cosine schedule over the whole run.

Run (inside WSL):  python stage18_official.py --train 0
                   python stage18_official.py --eval 0 [--lengths 32 64 128 ...] [--spacings 1 8 16]
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NV = 5
PAD, BOS, EOS = 0, 1, 2
T_PROMPT = 3
T_VAR = 4  # a..e
T_DIG = T_VAR + NV  # 1..5
T_COMMA, T_EQ, T_PRINT, T_LP, T_RP, T_QUOTE, T_NL = range(T_DIG + NV, T_DIG + NV + 7)
V = T_NL + 1
CURRICULUM = ((8, 1), (16, 2), (32, 4), (64, 8))
CMD_LEN, PRINT_LEN = 4 * NV + 1, 13
TASK = "perm"  # "perm": full permutations (the paper's setting); "swap": elementary swaps  >>> a, b = b, a


def set_task(task):
    global TASK, CMD_LEN
    TASK, CMD_LEN = task, (4 * NV + 1 if task == "perm" else 9)


def names():
    return ["<pad>", "<bos>", "<eos>", ">>>"] + list("abcde") + list("12345") + [",", "=", "print", "(", ")", "'", "\\n"]


def make_batch(B, L, S, rng):
    """B traces with L permutation commands and a print after every S-th command.
    Returns tokens (B, T), the positions of the answer tokens (the same for every trace), the state after every
    command (B, L, 5) as the value held by each variable, and for every token the index of the last finished command."""
    if TASK == "perm":
        perms = np.stack([np.stack([rng.permutation(NV) for _ in range(L)]) for _ in range(B)])  # new[i] = old[perm[i]]
    else:  # a swap of two distinct variables, written in either order
        si = rng.integers(0, NV, (B, L))
        sj = (si + rng.integers(1, NV, (B, L))) % NV
        perms = np.tile(np.arange(NV), (B, L, 1))
        np.put_along_axis(perms, si[..., None], sj[..., None], 2)
        np.put_along_axis(perms, sj[..., None], si[..., None], 2)
    val = np.tile(np.arange(NV), (B, 1))
    rows = [np.full((B, 1), BOS)]
    for i in range(NV):
        rows.append(np.tile(np.array([T_PROMPT, T_VAR + i, T_EQ, T_DIG + i, T_NL]), (B, 1)))
    ans_pos, states, pos, cmd_of = [], [], 1 + 5 * NV, [np.zeros(1 + 5 * NV, dtype=np.int64)]
    lhs = np.empty(2 * NV - 1, dtype=np.int64)
    lhs[0::2], lhs[1::2] = T_VAR + np.arange(NV), T_COMMA
    for c in range(L):
        p = perms[:, c]
        val = np.take_along_axis(val, p, 1)
        states.append(val.copy())
        if TASK == "perm":
            rhs = np.full((B, 2 * NV - 1), T_COMMA)
            rhs[:, 0::2] = T_VAR + p
            rows.append(np.concatenate([np.full((B, 1), T_PROMPT), np.tile(lhs, (B, 1)), np.full((B, 1), T_EQ), rhs, np.full((B, 1), T_NL)], 1))
        else:
            vi, vj = T_VAR + si[:, c], T_VAR + sj[:, c]
            rows.append(np.stack([np.full(B, T_PROMPT), vi, np.full(B, T_COMMA), vj, np.full(B, T_EQ), vj, np.full(B, T_COMMA), vi, np.full(B, T_NL)], 1))
        pos += CMD_LEN
        cmd_of.append(np.full(CMD_LEN, c + 1))
        if (c + 1) % S == 0:
            v = rng.integers(0, NV, B)
            a = val[np.arange(B), v]
            blk = np.tile(np.array([T_PROMPT, T_PRINT, T_LP, T_QUOTE, 0, T_QUOTE, T_COMMA, 0, T_RP, T_NL, 0, 0, T_NL]), (B, 1))
            blk[:, 4] = blk[:, 7] = blk[:, 10] = T_VAR + v
            blk[:, 11] = T_DIG + a
            rows.append(blk)
            ans_pos.append(pos + 11)
            pos += PRINT_LEN
            cmd_of.append(np.full(PRINT_LEN, c + 1))
    return np.concatenate(rows, 1), np.array(ans_pos), np.stack(states, 1), np.concatenate(cmd_of)


def make_net(device="cuda"):
    from fla.models import DeltaNetConfig, DeltaNetForCausalLM
    cfg = DeltaNetConfig(vocab_size=V, hidden_size=512, num_hidden_layers=18, num_heads=8, expand_k=2, expand_v=2,
                         allow_neg_eigval=True, hidden_ratio=4, max_position_embeddings=1 << 20,
                         pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS)
    return DeltaNetForCausalLM(cfg).to(device)


@torch.no_grad()
def run_chunked(net, x, piece=2048, between=None):
    """Argmax predictions for every position, computed in pieces with the cached recurrent state.
    `between(cache, t)` is called after each piece (t = tokens processed) and may edit the state in place."""
    preds, cache = [], None
    for t in range(0, x.shape[1], piece):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(input_ids=x[:, t:t + piece], past_key_values=cache, use_cache=True)
        preds.append(out.logits.argmax(-1))
        cache = out.past_key_values
        if between is not None:
            between(cache, min(t + piece, x.shape[1]))
    return torch.cat(preds, 1)


@torch.no_grad()
def evaluate(net, L, S, n_seq=64, batch=16, seed=1234, piece=2048, between_factory=None):
    """Accuracy of the answer tokens: mean over reveals, at the last reveal, per reveal, and traces fully correct."""
    rng = np.random.default_rng(seed + 1000 * L + S)
    net.eval()
    ok_all = []
    for i in range(0, n_seq, batch):
        x, ans, _, _ = make_batch(min(batch, n_seq - i), L, S, rng)
        x = torch.from_numpy(x).cuda()
        pred = run_chunked(net, x, piece, between_factory(x.shape[0]) if between_factory else None)
        ok_all.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
    ok = torch.cat(ok_all)
    return {"mean": ok.mean().item(), "final": ok[:, -1].mean().item(), "all_correct": ok.all(1).float().mean().item(),
            "per_reveal": [round(v, 4) for v in ok.mean(0).tolist()] if ok.shape[1] <= 64 else
            [round(v, 4) for v in ok.mean(0).reshape(-1)[::max(1, ok.shape[1] // 64)].tolist()],
            "tokens": int(x.shape[1]), "reveals": int(ok.shape[1])}


def train(seed, name="", device="cuda", samples=15000, bs=3, accum=12, ckpt_every=50, max_mult=1, target=0.98, check_every=100):
    """max_mult = 1: the schedule of the paper (15,000 traces per stage, one cosine schedule to 0.2 of the peak).
    max_mult > 1: every stage runs until the answers on 64 fresh traces of that stage reach `target` (checked every
    `check_every` optimizer steps, at least the paper's number of steps, at most max_mult times as many); the learning
    rate stays at its peak after the warm-up. If a stage ends at the cap without reaching the target, training stops.
    Resumes from the checkpoint if there is one (the run may be stopped whenever another job needs the GPU).
    The logits returned together with a loss are overwritten by the fused loss's in-place backward pass, so the
    answer accuracy is measured in separate evaluation passes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(device)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.01)
    per_stage = samples // (bs * accum)
    total = per_stage * len(CURRICULUM)
    warm = max(1, int(0.05 * total))
    if max_mult == 1:
        lam = lambda s: (s + 1) / warm if s < warm else 0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    else:
        lam = lambda s: min(1.0, (s + 1) / warm)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    ck_path = os.path.join(OUT, "models", f"stage18{name}_ckpt_s{seed}.pt")
    log, step, spent, stage, in_stage, used, failed = [], 0, 0.0, 0, 0, [], False
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        log, step, spent, stage, in_stage, used = ck["log"], ck["step"], ck["spent"], ck["stage"], ck["in_stage"], ck["used"]
        print(f"resumed at step {step} (stage {stage}, {in_stage} steps in it)", flush=True)
    t0 = time.time()
    print(f"parameters {n_par / 1e6:.1f}M, {per_stage} optimizer steps per stage, at most {per_stage * max_mult}", flush=True)
    while stage < len(CURRICULUM):
        L, S = CURRICULUM[stage]
        net.train()
        for _ in range(accum):
            x = torch.from_numpy(make_batch(bs, L, S, rng)[0]).to(device)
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
        if in_stage % check_every == 0 or in_stage == per_stage * max_mult or (max_mult == 1 and in_stage == per_stage):
            acc = evaluate(net, L, S, n_seq=64, seed=50_000 + step)
            el = spent + time.time() - t0
            log.append([step, L, S, round(out.loss.item(), 4), round(acc["mean"], 4), round(acc["final"], 4), round(el)])
            print(f"step {step}  ({L} commands, spacing {S}, {in_stage} steps in this stage)  loss {out.loss.item():.4f}  "
                  f"answers {acc['mean']:.3f} (last {acc['final']:.3f})  {el:.0f}s", flush=True)
            if max_mult == 1:
                done = in_stage >= per_stage
            else:
                done = in_stage >= per_stage and acc["mean"] >= target
                if not done and in_stage >= per_stage * max_mult:
                    done = failed = True
        elif max_mult == 1 and in_stage >= per_stage:
            done = True
        if done:
            used.append(in_stage)
            print(f"stage ({L}, {S}) ended after {in_stage} steps ({in_stage * bs * accum} traces)" + (" WITHOUT reaching the target" if failed else ""), flush=True)
            stage, in_stage = stage + 1, 0
            if failed:
                break
        if step % ckpt_every == 0 and stage < len(CURRICULUM):
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "log": log, "step": step, "spent": spent + time.time() - t0, "stage": stage, "in_stage": in_stage, "used": used},
                       ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    torch.save(net.state_dict(), os.path.join(OUT, "models", f"stage18{name}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage18{name}_train_s{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "parameters": n_par, "train_seconds": round(spent + time.time() - t0), "steps_per_stage": used,
                   "failed": failed, "max_mult": max_mult, "log": log}, fh)
    if os.path.exists(ck_path):
        os.remove(ck_path)
    return net, failed


def load(seed, device="cuda", name=""):
    net = make_net(device)
    net.load_state_dict(torch.load(os.path.join(OUT, "models", f"stage18{name}_s{seed}.pt"), map_location=device))
    return net.eval()


def eval_grid(net, seed, lengths, spacings, tag="base", between_factory=None, n_seq=64, name=""):
    path = os.path.join(OUT, f"stage18{name}_eval_s{seed}.json")
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            res = json.load(fh)
    for L in lengths:
        for S in spacings:
            if S > L:
                continue
            r = evaluate(net, L, S, n_seq=n_seq, between_factory=between_factory, piece=2048 if between_factory is None else 32)
            res[f"{tag}_{L}_{S}"] = r
            print(f"{tag:8s} seed {seed}  {L:5d} commands, spacing {S:3d} ({r['tokens']:6d} tokens, {r['reveals']:4d} reveals): "
                  f"mean {r['mean']:.3f}  final {r['final']:.3f}  all correct {r['all_correct']:.2f}", flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(res, fh)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int)
    p.add_argument("--eval", type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 16, 64])
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--name", default="", help="suffix of the result files (\"fix\": the paper's fixed budget)")
    p.add_argument("--max-mult", type=int, default=1, help="see train()")
    p.add_argument("--mem", type=float, default=0.4, help="cap on this process's share of GPU memory")
    a = p.parse_args()
    set_task(a.task)
    if a.check:
        rng = np.random.default_rng(0)
        x, ans, st, cmd = make_batch(2, 4, 2, rng)
        nm = names()
        print(" ".join(nm[t] for t in x[0]).replace("\\n ", "\n"))
        print("answer positions", ans, "answers", [nm[t] for t in x[0, ans]], "states", st[0].tolist(), "length", x.shape[1], len(cmd))
        # replay: interpret the token stream with a tiny interpreter and compare every printed value
        bad = 0
        for L, S in ((64, 8), (128, 1), (33, 4)):
            x, ans, st, _ = make_batch(8, L, S, rng)
            for b in range(8):
                env, toks, i = {}, x[b].tolist(), 1
                while i < len(toks):
                    assert toks[i] == T_PROMPT
                    j = toks.index(T_NL, i)
                    line = toks[i + 1:j]
                    if line[0] == T_PRINT:
                        var = line[3]
                        bad += toks[j + 1] != var or toks[j + 2] != T_DIG + env[var]
                        i = j + 4
                    elif len(line) == 3:
                        env[line[0]] = line[2] - T_DIG
                        i = j + 1
                    else:
                        old, n_lhs = dict(env), (len(line) - 1) // 4 + 1
                        for k in range(n_lhs):
                            env[line[2 * k]] = old[line[2 * n_lhs + 2 * k]]
                        i = j + 1
        print("interpreter replay mismatches:", bad)
        raise SystemExit
    torch.cuda.set_per_process_memory_fraction(a.mem)
    if a.train is not None:
        failed = False
        if os.path.exists(os.path.join(OUT, "models", f"stage18{a.name}_s{a.train}.pt")):
            net = load(a.train, name=a.name)  # training finished earlier; only the evaluation is (re)done
        else:
            net, failed = train(a.train, a.name, max_mult=a.max_mult)
        if not failed:
            eval_grid(net, a.train, a.lengths, a.spacings, name=a.name)
    elif a.eval is not None:
        eval_grid(load(a.eval, name=a.name), a.eval, a.lengths, a.spacings, name=a.name)
