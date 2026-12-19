"""Stage 8: the operation applied to the control state is RETRIEVED from content memory.

In stages 4-5 the key-value task and the state task only shared a model; they did not interact.
Here they do ("bound operations"):
  define(name i, element g)   name i now stands for group element g (overwrites)      p = 0.1
  apply(name i)               state <- state * (the element name i stands for now)    p = 0.9
The first 4 tokens define all 4 names. Output at every step: the current state (running product).
To update the state the model must first look the operation up in its content memory.

Model: two layers, both linear fast-weight memories.
  layer 1 (content)  block B: 1 delta step per token, beta in (0,1); read-out r_t
  mixing             h_t = emb_t + MLP([emb_t, r_t])       (feed-forward, so fully parallel)
  layer 2 (control)  block A: n_h Householder steps per token with keys/values/betas computed from h_t,
                     snapped every K tokens (soft Hopfield step, learned codewords)
Both layers use the chunkwise delta-rule algorithm (see stage 7); only the snaps are sequential.

Variants (name = group_variant): none, k1, k8, k32, gru (hidden 128), gru256.

Run:  python stage8_bound.py --check
      python stage8_bound.py --pilot s3 [--steps1 3000]
      python stage8_bound.py --run s3_k32:0 [--smoke]
      python stage8_bound.py --summary
"""

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage1_eigen import OUT
from stage3_attractors import kmeans
from stage4_mixed import Head
from stage5_s3 import prefix_products
from stage7_a5 import Snap, lr_schedule, make_group

SNAP_K = {"k1": 1, "k8": 8, "k16": 16, "k32": 32, "k64": 64}
ORDER = ["none", "k64", "k32", "k16", "k8", "k1", "gru", "gru256"]
# found in pilots (results/pilot8): without the hard operand bottleneck, its supervision (--aux) and the direct
# slot embedding, the control layer reached only 0.6-0.96 accuracy on length 32 after 8000 steps
PRESETS = {"s3": dict(n_h=2, d_k=16, steps1=6000, steps2=3000, M=16, curric=True, ophard=True, aux=True, direct=True),
           "a5": dict(n_h=4, d_k=32, steps1=8000, steps2=4000, M=128, curric=True, ophard=True, aux=True, direct=True)}
PRESETS["s3h"] = {**PRESETS["s3"], "n_h": 3}  # stage 11: one more Householder step, all seeds learn
N_NAME, P_DEF = 4, 0.1


class BoundTask:
    def __init__(self, group, device):
        table, _, _ = make_group(group)
        self.table, self.device, self.G = table.to(device), device, len(table)
        self.V = N_NAME * self.G + N_NAME

    def batch(self, b, L, gen=None):
        dev, G = self.device, self.G
        typ = (torch.rand(b, L, device=dev, generator=gen) < P_DEF).long()  # 1 define, 0 apply
        name = torch.randint(0, N_NAME, (b, L), device=dev, generator=gen)
        elem = torch.randint(0, G, (b, L), device=dev, generator=gen)
        n0 = min(N_NAME, L)
        typ[:, :n0] = 1
        name[:, :n0] = torch.argsort(torch.rand(b, N_NAME, device=dev, generator=gen), 1)[:, :n0]
        pos = torch.arange(L, device=dev).expand(b, L)
        applied = torch.zeros_like(elem)
        for i in range(N_NAME):
            last = torch.where((typ == 1) & (name == i), pos, torch.full_like(pos, -1)).cummax(1).values
            applied = torch.where((typ == 0) & (name == i), torch.gather(elem, 1, last.clamp(min=0)), applied)
        x = torch.where(typ == 1, name * G + elem, N_NAME * G + name)
        return x, prefix_products(applied, self.table), applied


def delta_chunkwise(k, v, beta, q, corr, K, block=256, collect=False):
    """Chunkwise delta rule with per-position parameters. k (b,L,nh,dk), v (b,L,nh,dv), beta (b,L,nh),
    q (b,L,dk). Returns read-outs S_t q_t (b,L,dv) and the codewords chosen at the snaps."""
    b, L, nh, dk = k.shape
    dv = v.shape[-1]
    snap = corr is not None and corr.active and K > 0
    chunk = K if snap else min(L, 32)
    m = chunk * nh
    assert L % chunk == 0 and block % chunk == 0, (L, chunk)
    dev = k.device
    mask = (torch.arange(m, device=dev)[None] < (torch.arange(chunk, device=dev)[:, None] + 1) * nh).float()
    eye_m, eye_k = torch.eye(m, device=dev), torch.eye(dk, device=dev)
    S0 = k.new_zeros(b, dv, dk)
    outs, codes = [], []
    for o in range(0, L, block):
        n = (min(L, o + block) - o) // chunk
        sl = slice(o, o + n * chunk)
        Kc, Vc, Bc = k[:, sl].reshape(b * n, m, dk), v[:, sl].reshape(b * n, m, dv), beta[:, sl].reshape(b * n, m)
        low = torch.tril(Kc @ Kc.transpose(1, 2), -1)
        M = torch.linalg.solve_triangular(eye_m + Bc[:, :, None] * low, torch.diag_embed(Bc), upper=False)
        U0, W = M @ Vc, M @ Kc
        Ac = (eye_k - W.transpose(1, 2) @ Kc).view(b, n, dk, dk)
        Bm = (U0.transpose(1, 2) @ Kc).view(b, n, dv, dk)
        Qc = q[:, sl].reshape(b * n, chunk, dk)
        P = (Qc @ Kc.transpose(1, 2)) * mask
        Qeff, O0 = (Qc - P @ W).view(b, n, chunk, dk), (P @ U0).view(b, n, chunk, dv)
        starts = []
        for c in range(n):
            starts.append(S0)
            S0 = S0 @ Ac[:, c] + Bm[:, c]
            if snap and o + (c + 1) * chunk < L:
                S0, _, j = corr(S0)
                if collect:
                    codes.append((o + (c + 1) * chunk - 1, j))
        outs.append((torch.einsum("bnck,bnvk->bncv", Qeff, torch.stack(starts, 1)) + O0).reshape(b, n * chunk, dv))
    return torch.cat(outs, 1), codes


def delta_seq(k, v, beta, q, corr, K, grab_every=None):
    """Reference token loop. grab_every = g: also returns the states after tokens g, 2g, ... (before snapping)."""
    b, L, nh, dk = k.shape
    snap = corr is not None and corr.active and K > 0
    S = k.new_zeros(b, v.shape[-1], dk)
    outs, grabbed = [], []
    for i in range(L):
        for h in range(nh):
            kt = k[:, i, h]
            S = S - beta[:, i, h, None, None] * torch.einsum("bv,bk->bvk", torch.einsum("bvk,bk->bv", S, kt) - v[:, i, h], kt)
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, i]))
        if grab_every and (i + 1) % grab_every == 0:
            grabbed.append(S.clone())
        if snap and (i + 1) % K == 0 and i + 1 < L:
            S, _, _ = corr(S)
    return torch.stack(outs, 1), grabbed


class BoundNet(nn.Module):
    def __init__(self, V, G, n_h=2, d_k=16, d_model=64, width=256, opsnap=False, n_slot=16, ophard=False,
                 direct=False):
        super().__init__()
        self.opsnap, self.ophard = opsnap or ophard, ophard  # ophard: one-hot slot, straight-through gradient
        # direct: the slot's embedding (initialised like a token embedding) is added to the token embedding;
        # no MLP between the retrieved operand and the control layer
        self.direct = direct
        self.slot_emb = nn.Linear(n_slot, d_model, bias=False)
        nn.init.normal_(self.slot_emb.weight, std=1.0)
        # --opsnap: the retrieved operand passes through a soft discrete bottleneck before it reaches the
        # control layer: r -> softmax over n_slot learned slots -> slot embedding. Feed-forward, so parallel.
        self.op_logit = nn.Linear(16, n_slot)
        self.op_emb = nn.Linear(n_slot, 16, bias=False)
        self.op_log_temp = nn.Parameter(torch.zeros(()))
        self.emb = nn.Embedding(V, d_model)
        self.B = Head(d_model, 1, 1.0, 16, 16)
        self.mix = nn.Sequential(nn.Linear(d_model + 16, 128), nn.GELU(), nn.Linear(128, d_model))
        self.A = Head(d_model, n_h, 2.0, d_k, d_k)
        self.trunk = nn.Sequential(nn.Linear(d_k, width), nn.GELU())
        self.out = nn.Linear(width, G)
        self.aux = nn.Linear(16, G)  # --aux only: reads the retrieved operation off layer 1

    def control_params(self, x, seq=False):
        e = self.emb(x)
        pb = self.B.params(e)
        r = delta_seq(*pb, None, 0)[0] if seq else delta_chunkwise(*pb, None, 0)[0]
        self.last_r = r
        if self.opsnap:
            self.last_op = self.op_logit(r)
            z = torch.softmax(self.last_op * self.op_log_temp.exp(), -1)
            if self.ophard:
                z = F.one_hot(z.argmax(-1), z.shape[-1]).to(z.dtype) + z - z.detach()
            if self.direct:
                return self.A.params(e + self.slot_emb(z))
            r = self.op_emb(z)
        return self.A.params(e + self.mix(torch.cat([e, r], -1)))


def forward(net, corr, x, K, collect=False, seq=False):
    pa = net.control_params(x, seq)
    if seq:
        o, codes = delta_seq(*pa, corr, K)[0], []
    else:
        o, codes = delta_chunkwise(*pa, corr, K, collect=collect)
    return net.out(net.trunk(o)), codes


def phase1_len(step, args):
    """With --curric the phase-1 length goes 8, 16, 32 over the first half of phase 1."""
    if not args.curric:
        return 32
    return min(32, 8 * 2 ** int(3 * step / max(1, args.steps1 // 2)))


@torch.no_grad()
def init_codebook(net, corr, K, task, seed):
    gen = torch.Generator(device=task.device).manual_seed(999)
    x, _, _ = task.batch(8192, 32, gen)
    step = min(K, 32)
    _, grabbed = delta_seq(*net.control_params(x), None, 0, grab_every=step)
    per = max(1024, 32768 * step // 32)
    X = torch.cat([S.flatten(1)[torch.randperm(len(x), device=task.device, generator=gen)[:per]] for S in grabbed])
    C = kmeans(X, corr.codes.shape[0], seed=seed)
    corr.codes.data.copy_(C.view_as(corr.codes))
    w = (torch.cdist(X, C).min(1).values ** 2).mean()
    d2 = torch.cdist(C, C) ** 2
    nn_ = d2.masked_fill(d2 <= 16 * w, float("inf")).min(1).values
    nn_ = nn_[torch.isfinite(nn_)]
    scale = nn_.median() if len(nn_) else d2[d2 > 0].median()
    corr.log_beta.data.fill_(math.log(10.0 / scale.item()))
    return {"quant_err": w.item(), "nn_dist2": scale.item(), "beta0": 10.0 / scale.item()}


def acc_stats(c, L):
    return {"length": L, "state_perfect": c.all(1).float().mean().item(),
            "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                          for a, b in [(0, 128), (128, 512), (512, 2048), (2048, L)] if a < b <= L}}


@torch.no_grad()
def evaluate(net, corr, K, task, seed, smoke):
    net.eval()
    res = {}
    gen = torch.Generator(device=task.device).manual_seed(50_000 + seed)
    for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if smoke else [(2048, 256, "len_a"), (8192, 64, "len_b")]:
        x, ys, _ = task.batch(B, L, gen)
        logits, codes = forward(net, corr, x, K, collect=(tag == "len_a"))
        res[tag] = acc_stats(logits.argmax(-1) == ys, L)
        if codes:
            cnt = torch.zeros(corr.codes.shape[0], task.G, device=task.device)
            for i, j in codes:
                cnt.index_put_((j, ys[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
            res["codes_used"] = int((cnt.sum(1) > 0).sum())
            res["purity_vs_state"] = (cnt.max(1).values.sum() / cnt.sum()).item()
            res["states_with_a_code"] = int((cnt.argmax(1)[cnt.sum(1) > 0]).unique().numel())
    return res


def train(group, variant, seed, args, device, pilot=False):
    task = BoundTask(group, device)
    K = SNAP_K.get(variant, 0)
    torch.manual_seed(seed)
    net = BoundNet(task.V, task.G, n_h=args.n_h, d_k=args.d_k, opsnap=args.opsnap,
                   n_slot=max(16, 2 * task.G), ophard=args.ophard, direct=args.direct).to(device)
    corr = Snap("hop", net.A.d_v, net.A.d_k, args.M).to(device) if K else None
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.steps1 + (0 if pilot else args.steps2)
    sched = lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log, info, t_phase = time.time(), [], {}, [0.0, 0.0]
    for step in range(total):
        if step == args.steps1 and corr is not None:
            info = init_codebook(net, corr, K, task, seed)
            corr.active = True
        ph = int(step >= args.steps1)
        x, ys, applied = task.batch(args.batch, args.train_len if ph else phase1_len(step, args), gen)
        ts = time.time()
        logits, _ = forward(net, corr, x, K)
        loss = F.cross_entropy(logits.reshape(-1, task.G), ys.reshape(-1))
        if args.aux:  # which element is being applied (only at apply tokens)
            tgt = torch.where(x >= N_NAME * task.G, applied, torch.full_like(applied, -100))
            aux_logits = net.last_op[..., :task.G] if net.opsnap else net.aux(net.last_r)
            loss_aux = F.cross_entropy(aux_logits.reshape(-1, task.G), tgt.reshape(-1), ignore_index=-100)
            loss = loss + loss_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            acc = (logits.argmax(-1) == ys).float().mean().item()
            log.append([step, round(loss.item(), 5), round(acc, 4)])
            if pilot or args.verbose:
                c = (logits.argmax(-1) == ys).float().mean(0)
                print(f"step {step}: loss {loss.item():.4f} acc {acc:.3f} (len {x.shape[1]}; tokens 5-8 "
                      f"{c[4:8].mean().item():.2f}, last 8 {c[-8:].mean().item():.2f})"
                      + (f" aux {loss_aux.item():.3f}" if args.aux else "") + f"  {time.time() - t0:.0f}s", flush=True)
        t_phase[ph] += time.time() - ts
    info["sec_per_step"] = [t_phase[0] / max(1, args.steps1), t_phase[1] / max(1, total - args.steps1)]
    return net, corr, log, round(time.time() - t0, 1), info, (task, K)


class GRUNet(nn.Module):
    def __init__(self, V, G, hidden):
        super().__init__()
        self.emb = nn.Embedding(V, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.out = nn.Linear(hidden, G)

    def forward(self, x):
        return self.out(self.gru(self.emb(x))[0])


def run_gru(group, variant, seed, args, device):
    task = BoundTask(group, device)
    torch.manual_seed(seed)
    net = GRUNet(task.V, task.G, 256 if variant == "gru256" else 128).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    total = args.steps1 + args.steps2
    sched = lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log = time.time(), []
    for step in range(total):
        x, ys, _ = task.batch(args.batch, phase1_len(step, args) if step < args.steps1 else args.train_len, gen)
        logits = net(x)
        loss = F.cross_entropy(logits.reshape(-1, task.G), ys.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == total - 1:
            log.append([step, round(loss.item(), 5), round((logits.argmax(-1) == ys).float().mean().item(), 4)])
    res = {"train_seconds": round(time.time() - t0, 1), "train_log": log,
           "params": sum(p.numel() for p in net.parameters())}
    net.eval()
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    with torch.no_grad():
        for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if args.smoke else [(2048, 256, "len_a"),
                                                                                         (8192, 64, "len_b")]:
            x, ys, _ = task.batch(B, L, gen)
            res[tag] = acc_stats(net(x).argmax(-1) == ys, L)
    return res, net


def check(device):
    task = BoundTask("s3", device)
    x, y, applied = task.batch(64, 200)
    bad = 0
    for b in range(64):
        bound, state = {}, 0
        for t in range(200):
            tok = x[b, t].item()
            if tok < N_NAME * task.G:
                bound[tok // task.G] = tok % task.G
            else:
                state = task.table[state, bound[tok - N_NAME * task.G]].item()
            bad += int(state != y[b, t].item())
    print(f"generator vs brute force: {bad} mismatches in {64 * 200} positions; "
          f"define fraction {(x < N_NAME * task.G).float().mean().item():.3f}")
    torch.manual_seed(0)
    net = BoundNet(task.V, task.G).to(device)
    corr = Snap("hop", 16, 16, 16).to(device)
    corr.codes.data.normal_()
    corr.active = True
    x, _, _ = task.batch(8, 256)
    with torch.no_grad():
        for K in [0, 1, 8, 32, 64]:
            a, _ = forward(net, corr, x, K)
            b, _ = forward(net, corr, x, K, seq=True)
            print(f"   K={K}: chunkwise vs token loop, max |logit difference| {(a - b).abs().max().item():.2e} "
                  f"(logit scale {b.abs().max().item():.2f})")


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage8_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for group in sorted({r["group"] for r in rows}):
        lines.append(f"== {group}: seeds fully correct at 2048 / at 8192; per-seed fraction of fully correct sequences")
        for v in ORDER:
            rs = sorted([r for r in rows if r["group"] == group and r["variant"] == v], key=lambda r: r["seed"])
            if not rs:
                continue
            a = [r["len_a"]["state_perfect"] for r in rs]
            b = [r["len_b"]["state_perfect"] for r in rs]
            s = (f"  {v:7s} n={len(rs)}  {sum(z >= 0.99 for z in a)}/{len(rs)}  {sum(z >= 0.99 for z in b)}/{len(rs)}"
                 f"   @2048: " + " ".join(f"{z:.2f}" for z in a) + "   @8192: " + " ".join(f"{z:.2f}" for z in b) +
                 "   acc 1-128: " + " ".join(f"{r['len_b']['state_acc']['1-128']:.3f}" for r in rs) +
                 "   acc 2049-8192: " + " ".join(f"{list(r['len_b']['state_acc'].values())[-1]:.3f}" for r in rs))
            if "purity_vs_state" in rs[0]:
                s += ("   purity " + " ".join(f"{r['purity_vs_state']:.3f}" for r in rs) +
                      "   codes " + " ".join(f"{r['codes_used']}({r['states_with_a_code']})" for r in rs))
            lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage8_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="group_variant:seed, e.g. s3_k32:0")
    p.add_argument("--pilot", help="group name: phase 1 only, prints the learning curve")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int)
    p.add_argument("--n-h", type=int)
    p.add_argument("--d-k", type=int)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--steps1", type=int)
    p.add_argument("--steps2", type=int)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aux", action="store_true", default=None, help="auxiliary loss: read the applied element off layer 1")
    p.add_argument("--curric", action="store_true", default=None, help="phase 1: lengths 8, 16, 32")
    p.add_argument("--opsnap", action="store_true", default=None, help="soft discrete bottleneck on the retrieved operand")
    p.add_argument("--ophard", action="store_true", default=None, help="hard (one-hot, straight-through) operand bottleneck")
    p.add_argument("--direct", action="store_true", default=None, help="slot embedding added to the token embedding, no MLP")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.summary:
        return summary()
    if args.check:
        return check(device)
    group = args.pilot or args.run.split(":")[0].split("_")[0]
    for k, v in PRESETS[group].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    for k in ("aux", "curric", "opsnap", "ophard", "direct"):
        setattr(args, k, bool(getattr(args, k)))
    if args.pilot:
        net, _, _, secs, info, _ = train(args.pilot, "none", args.seed, args, device, pilot=True)
        print(json.dumps({"seconds": secs, "sec_per_step": info["sec_per_step"]}))
        return
    name, seed = args.run.split(":")
    variant, seed = name.split("_")[1], int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    res = {"group": group, "variant": variant, "seed": seed, "M": args.M, "n_h": args.n_h, "d_k": args.d_k,
           "steps": [args.steps1, args.steps2], "lr": args.lr, "aux": args.aux, "curric": args.curric, "opsnap": args.opsnap, "ophard": args.ophard, "direct": args.direct}
    if variant.startswith("gru"):
        r, net = run_gru(group, variant, seed, args, device)
        res.update(r)
        state = {"net": net.state_dict()}
    else:
        net, corr, log, secs, info, (task, K) = train(group, variant, seed, args, device)
        res.update({"K": K, "train_seconds": secs, "train_log": log, **info})
        res.update(evaluate(net, corr, K, task, seed, args.smoke))
        state = {"net": net.state_dict(), "corr": corr.state_dict() if corr else None}
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save({**state, "args": vars(args)}, os.path.join(OUT, "models", f"stage8_{name}_s{seed}.pt"))
    out = f"stage8_{name}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"
    with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "train_log"})[:900], flush=True)


if __name__ == "__main__":
    main()
