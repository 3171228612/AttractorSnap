"""Stage 13, level A: state tracking in execution traces, trained with next-token prediction only.

Design: STAGE13_DESIGN.md. The task follows Siems et al. (arXiv 2602.14814): variables are swapped,
print statements reveal part of the state. Level A uses one token per command:

    init  swap_ab  print_a 2  swap_bc  # w7  set_r1_v5  print_c 1  print_r1 v5 ...

  init           a, b, c = 1, 2, 3 and all registers = v0
  swap_xy        exchange two of the n_var variables (the group S_n)
  print_x  ans   the next token is the value of x              (the only supervision of the state)
  set_ri_vj      register i <- value j (overwrite by value); print_ri  ans  reads it back
  #  w           comment, one random word

Per sequence a reveal spacing s is drawn from 1, 2, 4, 8: among swap/print commands a print has
probability 1 / (1 + s). Training is plain next-token cross-entropy on every position.

Model: n_layer layers, each with n_head delta-rule memories (d_k x d_k each, n_h Householder steps per
token, beta in [0, 2]); keys, values, betas and the read query are linear in the normalised residual
stream; the reads go back into the residual stream, then an MLP. No positional encoding. Each memory is
evaluated with the chunkwise algorithm of stage 7.

Level B (--level B) writes the same commands with several tokens each, as in Siems et al.:

    a , b , c = 1 , 2 , 3 \n   a , b = b , a \n   print ( a ) \n 2 \n   r1 = v5 \n   # w7 \n ...

--arch lstm trains an LSTM language model of similar size on the same data (control).

Run:  python stage13_repl.py --check [--level B]
      python stage13_repl.py --pilot [--seed 0] [--steps 6000]
      python stage13_repl.py --run none:0
      python stage13_repl.py --summary
"""

import argparse
import glob
import itertools
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage1_eigen import OUT

P_HASH, P_SET, P_PRINT_R = 0.08, 0.08, 0.07
SPACINGS = (1, 2, 4, 8)
EVAL_LENGTHS = (128, 512, 2048, 8192)
EVAL_LENGTHS_B = (512, 2048, 8192, 32768)


class ReplTask:
    def __init__(self, device, n_var=3, n_reg=4, n_val=8, n_word=16):
        self.device, self.n_var, self.n_reg, self.n_val, self.n_word = device, n_var, n_reg, n_val, n_word
        self.spacings = SPACINGS  # reveal spacings drawn per sequence when none is given
        perms = list(itertools.permutations(range(n_var)))  # state[i] = value held by variable i; state 0 = initial
        idx = {p: i for i, p in enumerate(perms)}
        swaps = [(i, j) for i in range(n_var) for j in range(i + 1, n_var)]
        trans = torch.zeros(len(swaps) + 1, len(perms), dtype=torch.long)
        trans[0] = torch.arange(len(perms))  # row 0: identity (used for every token that is not a swap)
        for s, (i, j) in enumerate(swaps):
            for p in perms:
                q = list(p)
                q[i], q[j] = q[j], q[i]
                trans[s + 1, idx[p]] = idx[tuple(q)]
        self.trans, self.val = trans.to(device), torch.tensor(perms).to(device)  # val[state, var]
        self.G, self.n_swap = len(perms), len(swaps)
        o = 1
        self.t_swap, o = o, o + self.n_swap
        self.t_pv, o = o, o + n_var
        self.t_av, o = o, o + n_var
        self.t_set, o = o, o + n_reg * n_val
        self.t_pr, o = o, o + n_reg
        self.t_ar, o = o, o + n_val
        self.t_hash, o = o, o + 1
        self.t_word, o = o, o + n_word
        self.V = o

    def names(self):
        v = "abcdefgh"[:self.n_var]
        out = ["init"] + [f"swap_{v[i]}{v[j]}" for i in range(self.n_var) for j in range(i + 1, self.n_var)]
        out += [f"print_{c}" for c in v] + [str(i + 1) for i in range(self.n_var)]
        out += [f"set_r{i}_v{j}" for i in range(self.n_reg) for j in range(self.n_val)]
        out += [f"print_r{i}" for i in range(self.n_reg)] + [f"v{j}" for j in range(self.n_val)] + ["#"]
        return out + [f"w{i}" for i in range(self.n_word)]

    def batch(self, B, L, gen=None, spacing=None):
        """Returns tokens x (B, L), the state after every position, and masks of the print positions
        (the answer is the next token)."""
        dev = self.device
        r = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
        ri = lambda hi, *shape: torch.randint(0, hi, shape, device=dev, generator=gen)
        s = (torch.tensor(self.spacings, device=dev)[ri(len(self.spacings), B)] if spacing is None
             else torch.full((B,), spacing, device=dev))
        u, u2 = r(B, L), r(B, L)
        # raw type per position: 0 swap, 1 print_var, 2 set, 3 print_reg, 4 hash
        typ = torch.zeros(B, L, dtype=torch.long, device=dev)
        typ[u2 < 1.0 / (1.0 + s[:, None])] = 1
        typ[u < P_HASH + P_SET + P_PRINT_R] = 3
        typ[u < P_HASH + P_SET] = 2
        typ[u < P_HASH] = 4
        typ[:, 0] = 0
        typ[:, -1] = torch.where(typ[:, -1] == 2, 2, 0)  # no two-token command at the very end
        head = (typ == 1) | (typ == 3) | (typ == 4)  # commands that take the next position too
        pos = torch.arange(L, device=dev).expand(B, L)
        last_non = torch.where(~head, pos, torch.full_like(pos, -1)).cummax(1).values
        valid = head & ((pos - last_non - 1) % 2 == 0)  # in a run of heads every second one survives
        follow = torch.zeros_like(valid)
        follow[:, 1:] = valid[:, :-1]
        swap, var, reg, val, word = ri(self.n_swap, B, L), ri(self.n_var, B, L), ri(self.n_reg, B, L), \
            ri(self.n_val, B, L), ri(self.n_word, B, L)
        is_swap = (typ == 0) & ~follow
        is_swap[:, 0] = False
        is_set = (typ == 2) & ~follow
        is_pv, is_pr, is_hash = valid & (typ == 1), valid & (typ == 3), valid & (typ == 4)
        # state after every position: running composition of the swap maps
        Fm = self.trans[torch.where(is_swap, swap + 1, torch.zeros_like(swap))]
        d = 1
        while d < L:
            Fm = torch.cat([Fm[:, :d], torch.gather(Fm[:, d:], 2, Fm[:, :-d])], 1)
            d *= 2
        state = Fm[:, :, 0]
        ans_v = self.val[state, var]
        ans_r = torch.zeros_like(val)
        for i in range(self.n_reg):
            last = torch.where(is_set & (reg == i), pos, torch.full_like(pos, -1)).cummax(1).values
            got = torch.where(last >= 0, torch.gather(val, 1, last.clamp(min=0)), torch.zeros_like(val))
            ans_r = torch.where(reg == i, got, ans_r)
        x = torch.where(is_swap, self.t_swap + swap, torch.zeros_like(swap))
        x = torch.where(is_set, self.t_set + reg * self.n_val + val, x)
        x = torch.where(is_pv, self.t_pv + var, x)
        x = torch.where(is_pr, self.t_pr + reg, x)
        x = torch.where(is_hash, torch.full_like(x, self.t_hash), x)
        prev = lambda z: torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1)
        x = torch.where(prev(is_pv), self.t_av + prev(ans_v), x)
        x = torch.where(prev(is_pr), self.t_ar + prev(ans_r), x)
        x = torch.where(prev(is_hash), self.t_word + word, x)
        self.is_end = torch.ones_like(is_pv)  # every position ends a command or an answer
        return x, state, is_pv, is_pr


class ReplTaskB(ReplTask):
    """The same commands written with several tokens each. Lengths are counted in tokens."""

    def __init__(self, device, n_var=3, n_reg=4, n_val=8, n_word=16):
        super().__init__(device, n_var, n_reg, n_val, n_word)
        o = 1  # token 0 is the newline
        self.b_var, o = o, o + n_var
        self.b_dig, o = o, o + n_var
        self.b_comma, self.b_eq, self.b_print, self.b_lp, self.b_rp, self.b_hash = range(o, o + 6)
        o += 6
        self.b_reg, o = o, o + n_reg
        self.b_val, o = o, o + n_val
        self.b_word, o = o, o + n_word
        self.V = o
        sw = [(i, j) for i in range(n_var) for j in range(i + 1, n_var)]
        self.sw_i, self.sw_j = torch.tensor([p[0] for p in sw], device=device), torch.tensor([p[1] for p in sw], device=device)

    def names(self):
        return (["\\n"] + list("abcdefgh"[:self.n_var]) + [str(i + 1) for i in range(self.n_var)] + [",", "=", "print", "(", ")", "#"]
                + [f"r{i}" for i in range(self.n_reg)] + [f"v{j}" for j in range(self.n_val)] + [f"w{i}" for i in range(self.n_word)])

    def batch(self, B, L, gen=None, spacing=None):
        dev, n = self.device, self.n_var
        r = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
        ri = lambda hi, *shape: torch.randint(0, hi, shape, device=dev, generator=gen)
        s = (torch.tensor(self.spacings, device=dev)[ri(len(self.spacings), B)] if spacing is None
             else torch.full((B,), spacing, device=dev))
        pre = 4 * n
        C = (L - pre) // 3 + 1  # enough commands to fill L tokens (the shortest command has 3 tokens)
        u, u2 = r(B, C), r(B, C)
        typ = torch.zeros(B, C, dtype=torch.long, device=dev)  # 0 swap, 1 print var, 2 set, 3 print reg, 4 comment
        typ[u2 < 1.0 / (1.0 + s[:, None])] = 1
        typ[u < P_HASH + P_SET + P_PRINT_R] = 3
        typ[u < P_HASH + P_SET] = 2
        typ[u < P_HASH] = 4
        swap, flip, var, reg, val, word = ri(self.n_swap, B, C), ri(2, B, C), ri(n, B, C), ri(self.n_reg, B, C), \
            ri(self.n_val, B, C), ri(self.n_word, B, C)
        is_swap, is_set = typ == 0, typ == 2
        Fm = self.trans[torch.where(is_swap, swap + 1, torch.zeros_like(swap))]
        d = 1
        while d < C:
            Fm = torch.cat([Fm[:, :d], torch.gather(Fm[:, d:], 2, Fm[:, :-d])], 1)
            d *= 2
        state = Fm[:, :, 0]  # state after every command
        ans_v = self.val[state, var]
        cpos = torch.arange(C, device=dev).expand(B, C)
        ans_r = torch.zeros_like(val)
        for i in range(self.n_reg):
            last = torch.where(is_set & (reg == i), cpos, torch.full_like(cpos, -1)).cummax(1).values
            got = torch.where(last >= 0, torch.gather(val, 1, last.clamp(min=0)), torch.zeros_like(val))
            ans_r = torch.where(reg == i, got, ans_r)
        xi, xj = self.sw_i[swap], self.sw_j[swap]
        p, q = torch.where(flip == 1, xj, xi), torch.where(flip == 1, xi, xj)  # written "p , q = q , p"
        c = lambda v: torch.full((B, C), v, dtype=torch.long, device=dev)
        nl, pad = c(0), c(-1)
        templates = [  # per type: 8 token columns and the length
            ([self.b_var + p, c(self.b_comma), self.b_var + q, c(self.b_eq), self.b_var + q, c(self.b_comma), self.b_var + p, nl], 8),
            ([c(self.b_print), c(self.b_lp), self.b_var + var, c(self.b_rp), nl, self.b_dig + ans_v, nl, pad], 7),
            ([self.b_reg + reg, c(self.b_eq), self.b_val + val, nl, pad, pad, pad, pad], 4),
            ([c(self.b_print), c(self.b_lp), self.b_reg + reg, c(self.b_rp), nl, self.b_val + ans_r, nl, pad], 7),
            ([c(self.b_hash), self.b_word + word, nl, pad, pad, pad, pad, pad], 3)]
        tok = torch.full((B, C, 8), -1, dtype=torch.long, device=dev)
        ln = torch.zeros(B, C, dtype=torch.long, device=dev)
        for t, (cols, n_tok) in enumerate(templates):
            m = typ == t
            tok[m] = torch.stack(cols, 2)[m]
            ln[m] = n_tok
        k8 = torch.arange(8, device=dev)
        pos = (pre + ln.cumsum(1) - ln)[:, :, None] + k8
        ok = (k8 < ln[:, :, None]) & (pos < L)
        bi = torch.arange(B, device=dev)[:, None, None].expand(B, C, 8)
        x = torch.zeros(B, L, dtype=torch.long, device=dev)
        head = []
        for i in range(n):
            head += [self.b_var + i, self.b_comma]
        head[-1] = self.b_eq
        for i in range(n):
            head += [self.b_dig + i, self.b_comma]
        head[-1] = 0
        x[:, :pre] = torch.tensor(head, device=dev)
        x[bi[ok], pos[ok]] = tok[ok]
        st = torch.zeros(B, L, dtype=torch.long, device=dev)
        st[bi[ok], pos[ok]] = state[:, :, None].expand(B, C, 8)[ok]
        mark = lambda sel: torch.zeros(B, L, dtype=torch.bool, device=dev).index_put_((bi[sel], pos[sel]), torch.tensor(True, device=dev))
        at4 = ok & (k8 == 4)
        is_pv, is_pr = mark(at4 & (typ == 1)[:, :, None]), mark(at4 & (typ == 3)[:, :, None])
        self.is_end = mark(ok & (k8 == ln[:, :, None] - 1))
        self.is_end[:, pre - 1] = True
        return x, st, is_pv, is_pr


def make_task(args, device):
    a = args if isinstance(args, dict) else vars(args)
    task = (ReplTaskB if a.get("level", "A") == "B" else ReplTask)(device, n_var=a["n_var"])
    task.spacings = tuple(a.get("spacings") or SPACINGS)
    return task


class LSTMLM(nn.Module):
    def __init__(self, V, d=128, hidden=192, n_layer=2):
        super().__init__()
        self.emb, self.rnn, self.out = nn.Embedding(V, d), nn.LSTM(d, hidden, n_layer, batch_first=True), nn.Linear(hidden, V)

    def forward(self, x, corrs=None, K=0, loop=False):
        return self.out(self.rnn(self.emb(x))[0])


def make_net(args, task, device):
    a = args if isinstance(args, dict) else vars(args)
    if a.get("arch", "delta") == "lstm":
        return LSTMLM(task.V, a["d"], n_layer=a["n_layer"]).to(device)
    return DeltaLM(task.V, a["d"], a["n_layer"], a["n_head"], a["d_k"], a["n_h"]).to(device)


def delta_read(k, v, beta, q, corr=None, K=0, block=256):
    """Delta-rule memories run chunkwise. k (B, L, nh, dk) unit keys, v (B, L, nh, dv), beta (B, L, nh),
    q (B, L, dk). Every token applies its nh steps S <- S - beta (S k - v) k^T, then reads S q.
    corr: optional map applied to the state at chunk boundaries (every K tokens). Returns (B, L, dv)."""
    B, L, nh, dk = k.shape
    dv = v.shape[-1]
    snap = corr is not None and K > 0
    chunk = K if snap else min(L, 32)
    assert L % chunk == 0
    block = max(chunk, block - block % chunk)
    m, dev = chunk * nh, k.device
    mask = (torch.arange(m, device=dev)[None] < (torch.arange(chunk, device=dev)[:, None] + 1) * nh).to(k.dtype)
    eye_m, eye_k = torch.eye(m, device=dev, dtype=k.dtype), torch.eye(dk, device=dev, dtype=k.dtype)
    S0 = k.new_zeros(B, dv, dk)
    outs = []
    for o in range(0, L, block):
        n = k[:, o:o + block].shape[1] // chunk
        Kc = k[:, o:o + block].reshape(B * n, m, dk)
        Vc = v[:, o:o + block].reshape(B * n, m, dv)
        Bc = beta[:, o:o + block].reshape(B * n, m)
        low = torch.tril(Kc @ Kc.transpose(1, 2), -1)
        M = torch.linalg.solve_triangular(eye_m + Bc[:, :, None] * low, torch.diag_embed(Bc), upper=False)
        U0, W = M @ Vc, M @ Kc
        Ac = (eye_k - W.transpose(1, 2) @ Kc).view(B, n, dk, dk)
        Bm = (U0.transpose(1, 2) @ Kc).view(B, n, dv, dk)
        Qc = q[:, o:o + block].reshape(B * n, chunk, dk)
        P = (Qc @ Kc.transpose(1, 2)) * mask
        Qeff, O0 = (Qc - P @ W).view(B, n, chunk, dk), (P @ U0).view(B, n, chunk, dv)
        starts = []
        for c in range(n):
            starts.append(S0)
            S0 = S0 @ Ac[:, c] + Bm[:, c]
            if snap and o + (c + 1) * chunk < L:
                S0 = corr(S0)
        outs.append((torch.einsum("bnck,bnvk->bncv", Qeff, torch.stack(starts, 1)) + O0).reshape(B, n * chunk, dv))
    return torch.cat(outs, 1)


def delta_read_loop(k, v, beta, q):
    """Token-by-token reference for delta_read."""
    B, L, nh, dk = k.shape
    S, outs = k.new_zeros(B, v.shape[-1], dk), []
    for t in range(L):
        for h in range(nh):
            kt = k[:, t, h]
            S = S - beta[:, t, h, None, None] * torch.einsum("bv,bk->bvk", torch.einsum("bvk,bk->bv", S, kt) - v[:, t, h], kt)
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, t]))
    return torch.stack(outs, 1)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Layer(nn.Module):
    def __init__(self, d, n_head, d_k, n_h):
        super().__init__()
        self.H, self.dk, self.nh = n_head, d_k, n_h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.Wk = nn.Linear(d, n_head * n_h * d_k, bias=False)
        self.Wv = nn.Linear(d, n_head * n_h * d_k, bias=False)
        self.Wb = nn.Linear(d, n_head * n_h)
        self.Wq = nn.Linear(d, n_head * d_k, bias=False)
        self.Wo = nn.Linear(n_head * d_k, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def params(self, x):
        """Per head, folded into the batch: k (B*H, L, nh, dk), v, beta (B*H, L, nh), q (B*H, L, dk)."""
        B, L, _ = x.shape
        z = self.n1(x)
        fold = lambda t, *tail: t.view(B, L, self.H, *tail).transpose(1, 2).reshape(B * self.H, L, *tail)
        k = F.normalize(fold(self.Wk(z), self.nh, self.dk), dim=-1)
        v = fold(self.Wv(z), self.nh, self.dk)
        beta = 2.0 * torch.sigmoid(fold(self.Wb(z), self.nh))
        q = F.normalize(fold(self.Wq(z), self.dk), dim=-1)
        return k, v, beta, q

    def forward(self, x, corr=None, K=0, loop=False):
        B, L, _ = x.shape
        k, v, beta, q = self.params(x)
        r = delta_read_loop(k, v, beta, q) if loop else delta_read(k, v, beta, q, corr, K)
        x = x + self.Wo(r.view(B, self.H, L, self.dk).transpose(1, 2).reshape(B, L, self.H * self.dk))
        return x + self.mlp(self.n2(x))


class DeltaLM(nn.Module):
    def __init__(self, V, d=128, n_layer=2, n_head=4, d_k=32, n_h=3):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.layers = nn.ModuleList([Layer(d, n_head, d_k, n_h) for _ in range(n_layer)])
        self.norm, self.out = RMSNorm(d), nn.Linear(d, V)

    def forward(self, x, corrs=None, K=0, loop=False):
        h = self.emb(x)
        for i, layer in enumerate(self.layers):
            h = layer(h, corrs[i] if corrs else None, K, loop)
        return self.out(self.norm(h))


@torch.no_grad()
def evaluate(net, task, seed, lengths=None, corrs=None, K=0, spacing=None):
    lengths = lengths or (EVAL_LENGTHS_B if isinstance(task, ReplTaskB) else EVAL_LENGTHS)
    net.eval()
    res = {}
    gen = torch.Generator(device=task.device).manual_seed(130_000 + seed)
    for L in lengths:
        B = 256 if L <= 512 else 64 if L <= 8192 else 16
        x, state, is_pv, is_pr = task.batch(B, L, gen, spacing)
        sub = max(1, 131072 // L)  # at most 131072 tokens per forward pass, to keep GPU memory low
        pred = torch.cat([net(x[i:i + sub], corrs, K).argmax(-1) for i in range(0, B, sub)])
        ok = pred[:, :-1] == x[:, 1:]
        pv, pr = is_pv[:, :-1], is_pr[:, :-1]
        okv = ok & pv
        w = min(L, 1024 if isinstance(task, ReplTaskB) else 256)  # accuracy of the variable answers per window of w tokens
        num = F.pad(okv.float(), (0, 1)).view(B, -1, w).sum((0, 2))
        den = F.pad(pv.float(), (0, 1)).view(B, -1, w).sum((0, 2))
        win = num / den.clamp(min=1)
        below = (win < 0.99).nonzero().flatten()
        res[str(L)] = {"var_acc": (okv.sum() / pv.sum()).item(), "reg_acc": ((ok & pr).sum() / pr.sum()).item(),
                       "seq_all_var_correct": (okv | ~pv).all(1).float().mean().item(),
                       "horizon": int(below[0]) * w if len(below) else L,
                       "var_acc_last_window": win[-1].item(), "var_acc_windows": [round(z, 4) for z in win.tolist()][:64]}
    return res


def train(seed, args, device, verbose=False):
    task = make_task(args, device)
    torch.manual_seed(seed)
    net = make_net(args, task, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(args.steps):
        L = args.train_len
        if args.curric:  # length 16, 32, 64, then the full length, over the first half
            L = min(args.train_len, 16 * 2 ** int(4 * step / max(1, args.steps // 2)))
        x, _, is_pv, is_pr = task.batch(args.batch, L, gen)
        logits = net(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, task.V), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps - 1:
            ok = logits[:, :-1].argmax(-1) == x[:, 1:]
            av = ((ok & is_pv[:, :-1]).sum() / is_pv[:, :-1].sum().clamp(min=1)).item()
            ar = ((ok & is_pr[:, :-1]).sum() / is_pr[:, :-1].sum().clamp(min=1)).item()
            log.append([step, L, round(loss.item(), 4), round(av, 4), round(ar, 4)])
            if verbose:
                print(f"step {step}: len {L} loss {loss.item():.4f}  var answers {av:.3f}  register answers {ar:.3f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    return net, task, log, round(time.time() - t0, 1)


def replay_b(task, toks):
    """Plain interpreter for a level-B token list; returns the number of wrong answers and of statements."""
    names = [task.names()[t] for t in toks]
    lines, cur = [], []
    for w in names:
        if w == "\\n":
            lines.append(cur)
            cur = []
        else:
            cur.append(w)
    vals, regs, bad, i = {}, {f"r{k}": "v0" for k in range(task.n_reg)}, 0, 0
    while i < len(lines):
        ln = lines[i]
        if "=" in ln and ln[0] in "abcdefgh":
            lhs, rhs = [w for w in ln[:ln.index("=")] if w != ","], [w for w in ln[ln.index("=") + 1:] if w != ","]
            new = [vals[w] if w in vals else w for w in rhs]
            for k, w in enumerate(lhs):
                vals[w] = new[k]
        elif "=" in ln:
            regs[ln[0]] = ln[2]
        elif ln[0] == "print":
            if i + 1 < len(lines):
                bad += lines[i + 1] != [vals[ln[2]] if ln[2] in vals else regs[ln[2]]]
            i += 1
        elif ln[0] != "#":
            bad += 1
        i += 1
    return bad, len(lines)


@torch.no_grad()
def check_b(device):
    task = ReplTaskB(device)
    gen = torch.Generator(device=device).manual_seed(1)
    x, st, is_pv, is_pr = task.batch(64, 512, gen)
    names = task.names()
    print(" ".join(names[i] for i in x[0, :70].tolist()))
    bad = n = 0
    for b in range(64):
        z = replay_b(task, x[b].tolist())
        bad, n = bad + z[0], n + z[1]
    # the masks point at the newline before an answer; the state label must give that answer
    bb, pp = is_pv[:, :-1].nonzero().T
    okv = x[bb, pp + 1] - task.b_dig == task.val[st[bb, pp], x[bb, pp - 2] - task.b_var]
    frac = lambda m: m.float().mean().item()
    print(f"interpreter mismatches: {bad} in {n} lines;  answers consistent with the state labels: {okv.float().mean().item():.4f};  "
          f"vocabulary {task.V};  share of positions: answers to print(var) {frac(is_pv):.3f}, print(reg) {frac(is_pr):.3f}, "
          f"statement ends {frac(task.is_end):.3f}")
    net = DeltaLM(task.V).to(device).double()
    print("model, chunkwise vs token loop, max |logit difference|:", (net(x[:4, :96]) - net(x[:4, :96], loop=True)).abs().max().item())


@torch.no_grad()
def check(device):
    torch.manual_seed(0)
    k = F.normalize(torch.randn(3, 96, 2, 8, device=device, dtype=torch.float64), dim=-1)
    v = torch.randn(3, 96, 2, 8, device=device, dtype=torch.float64)
    beta, q = 2 * torch.rand(3, 96, 2, device=device, dtype=torch.float64), torch.randn(3, 96, 8, device=device, dtype=torch.float64)
    print("chunkwise vs token loop, max |difference|:", (delta_read(k, v, beta, q) - delta_read_loop(k, v, beta, q)).abs().max().item())
    task = ReplTask(device)
    gen = torch.Generator(device=device).manual_seed(1)
    x, state, is_pv, is_pr = task.batch(64, 256, gen)
    names = task.names()
    print(" ".join(names[i] for i in x[0, :40].tolist()))
    # replay every sequence with a plain interpreter
    bad = 0
    for b in range(64):
        vals, regs, toks = list(range(task.n_var)), [0] * task.n_reg, x[b].tolist()
        t = 0
        while t < len(toks):
            n = names[toks[t]]
            if n.startswith("swap_"):
                i, j = "abcdefgh".index(n[5]), "abcdefgh".index(n[6])
                vals[i], vals[j] = vals[j], vals[i]
            elif n.startswith("set_r"):
                regs[int(n[5])] = int(n.split("_v")[1])
            elif n.startswith("print_r"):
                bad += names[toks[t + 1]] != f"v{regs[int(n[7])]}"
                t += 1
            elif n.startswith("print_"):
                bad += names[toks[t + 1]] != str(vals["abcdefgh".index(n[6])] + 1)
                t += 1
            elif n == "#":
                bad += not names[toks[t + 1]].startswith("w")
                t += 1
            elif n != "init" or t != 0:
                bad += 1
            t += 1
    frac = lambda m: m.float().mean().item()
    print(f"interpreter mismatches: {bad};  vocabulary {task.V};  share of positions: print_var {frac(is_pv):.3f}, "
          f"print_reg {frac(is_pr):.3f};  states {task.G}")
    net = DeltaLM(task.V).to(device).double()
    d = (net(x[:4, :96]) - net(x[:4, :96], loop=True)).abs().max().item()
    print("model, chunkwise vs token loop, max |logit difference|:", d, " parameters:", sum(p.numel() for p in net.parameters()))


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage13_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for v in sorted({r["variant"] for r in rows}):
        rs = sorted([r for r in rows if r["variant"] == v], key=lambda r: r["seed"])
        lines.append(f"{v}  n={len(rs)}  train len {rs[0]['train_len']}")
        for L in rs[0]["eval"]:
            if all(L in r["eval"] for r in rs):
                e = [r["eval"][L] for r in rs]
                lines.append(f"   length {L:>5s}: variable answers " + " ".join(f"{z['var_acc']:.4f}" for z in e)
                             + "   sequences all correct " + " ".join(f"{z['seq_all_var_correct']:.2f}" for z in e)
                             + "   horizon " + " ".join(f"{z['horizon']}" for z in e)
                             + "   register answers " + " ".join(f"{z['reg_acc']:.3f}" for z in e))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage13_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--run", help="variant:seed, e.g. none:0")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-var", type=int, default=3)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--d-k", type=int, default=32)
    p.add_argument("--n-h", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--curric", action="store_true")
    p.add_argument("--level", default="A", choices=["A", "B"])
    p.add_argument("--arch", default="delta", choices=["delta", "lstm"])
    p.add_argument("--eval-lengths", type=int, nargs="+")
    p.add_argument("--spacings", type=int, nargs="+", help="reveal spacings used in training (default 1 2 4 8)")
    p.add_argument("--device")
    args = p.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.check:
        return check_b(device) if args.level == "B" else check(device)
    if args.summary:
        return summary()
    variant, seed = (args.run.split(":")[0], int(args.run.split(":")[1])) if args.run else ("none", args.seed)
    net, task, log, secs = train(seed, args, device, verbose=args.pilot)
    res = {"variant": variant, "seed": seed, **{k: v for k, v in vars(args).items() if k not in ("check", "pilot", "run", "summary")},
           "train_seconds": secs, "train_log": log, "parameters": sum(q.numel() for q in net.parameters()),
           "eval": evaluate(net, task, seed, args.eval_lengths)}
    brief = {L: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "var_acc_windows"}
             for L, e in res["eval"].items()}
    print(json.dumps({"variant": variant, "seed": seed, "train_seconds": secs, "eval": brief}), flush=True)
    if args.run:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({"net": net.state_dict(), "args": vars(args)}, os.path.join(OUT, "models", f"stage13_{variant}_s{seed}.pt"))
        with open(os.path.join(OUT, f"stage13_{variant}_s{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
