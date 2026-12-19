"""Stage 18b: the test-time snap on the official DeltaNet (flash-linear-attention) trained by stage18_official.py.
Nothing is trained. No state labels are used, except by --diagnose.

fla convention: per layer the cached state is S [batch, heads, d_k, d_v] with the update
    S <- (I - beta k k^T) S + beta k v^T,   k L2-normalised, beta = 2 sigmoid(.) in [0, 2].
So one token moves the memory along k by the factor (1 - beta): beta near 2 reflects (moved, not erased),
beta near 1 erases. The movement matrix of stages 10 and 13, for one Householder step per token, is
    W_head = mean over tokens of  [ (1 - beta)^2 > 0.5 ] * beta^2 * k k^T.
Heads and control directions: eigenvectors of W_head whose eigenvalue is above 10% of the largest eigenvalue over
all heads of the model (the "all" rule of stage 16). Control part of the memory: E_c^T S  (r x d_v).

Codewords: k-means on the control part collected at the snap positions of traces of the training regime.
Snap positions:  --at cmd   after the newline that ends a permutation command (every --every-th command)
                 --at tok   every --every tokens, wherever that falls
At test time, at each snap position, E_c^T S is replaced by the nearest codeword.

Run (inside WSL):  python stage18b_snap.py 0 --check
                   python stage18b_snap.py 0 --at cmd --every 1 --M 1024 --lengths 64 128 256 512 --spacings 1 8 16 64
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import stage18_official as s18
from stage18_official import NV, OUT, T_NL, T_PRINT, make_batch


class Recorder:
    """Keeps, for every layer, the keys (after the short convolution) and the raw beta logits of the last forward."""

    def __init__(self, net):
        self.k, self.b, self.v, self.handles = {}, {}, {}, []
        for li, layer in enumerate(net.model.layers):
            a = layer.attn
            self.handles.append(a.k_conv1d.register_forward_hook(lambda m, i, o, li=li: self.k.__setitem__(li, o[0])))
            self.handles.append(a.v_conv1d.register_forward_hook(lambda m, i, o, li=li: self.v.__setitem__(li, o[0])))
            self.handles.append(a.b_proj.register_forward_hook(lambda m, i, o, li=li: self.b.__setitem__(li, o)))

    def get(self, li, H):
        k = self.k[li].float()
        k = F.normalize(k.view(*k.shape[:2], H, -1), dim=-1)
        return k, 2 * torch.sigmoid(self.b[li].float())  # (B, T, H, d_k), (B, T, H)

    def close(self):
        for h in self.handles:
            h.remove()


def command_ends(x_row):
    """Token indices of the newline that ends each permutation command (the layout is the same for a whole batch)."""
    toks, ends, start = x_row.tolist(), [], 1
    for i, t in enumerate(toks):
        if t == T_NL:
            if i - start == s18.CMD_LEN - 1 and toks[start + 1] != T_PRINT:
                ends.append(i)
            start = i + 1
    return ends  # the 5 initial assignments have 5 tokens, so they are not in the list


def cuts_for(x_row, at, every):
    if at == "cmd":
        return [e + 1 for e in command_ends(x_row)[every - 1::every]]
    return list(range(every, len(x_row), every))


@torch.no_grad()
def run_pieces(net, x, cuts, fn=None):
    """Forward in pieces ending at `cuts` (exclusive token indices); fn(cache, n) is called after cut number n."""
    preds, cache, prev = [], None, 0
    ends = [c for c in cuts if 0 < c < x.shape[1]] + [x.shape[1]]
    for n, c in enumerate(ends):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(input_ids=x[:, prev:c], past_key_values=cache, use_cache=True)
        preds.append(out.logits.argmax(-1))
        cache, prev = out.past_key_values, c
        if fn is not None and n < len(ends) - 1:
            fn(cache, n)
    return torch.cat(preds, 1), cache


@torch.no_grad()
def movement(net, L=64, S=8, n_seq=96, batch=16, seed=777):
    """W per (layer, head), and the share of tokens with beta above 1.7."""
    rec, rng = Recorder(net), np.random.default_rng(seed)
    nl, H = len(net.model.layers), net.config.num_heads
    W, hi, n = None, torch.zeros(nl, H, device="cuda"), 0
    for _ in range(0, n_seq, batch):
        x = torch.from_numpy(make_batch(batch, L, S, rng)[0]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            net(input_ids=x)
        for li in range(nl):
            k, beta = rec.get(li, H)
            w = beta.pow(2) * ((1 - beta).pow(2) > 0.5)
            kw = (k * w.sqrt()[..., None]).flatten(0, 1).transpose(0, 1)  # (H, B * T, d_k)
            if W is None:
                W = torch.zeros(nl, H, k.shape[-1], k.shape[-1], device="cuda")
            W[li] += kw.transpose(1, 2) @ kw
            hi[li] += (beta > 1.7).float().sum((0, 1))
        n += x.shape[0] * x.shape[1]
    rec.close()
    return W / n, hi / n


def choose(W, thr=0.1):
    ev, vec = torch.linalg.eigh(W.double())
    ev, vec = ev.flip(-1), vec.flip(-1)
    best = ev[..., 0].max().item()
    specs = {}
    for li in range(W.shape[0]):
        for h in range(W.shape[1]):
            r = int((ev[li, h] > thr * best).sum())
            if r > 0:
                specs[(li, h)] = {"Ec": vec[li, h, :, :r].float(), "top": ev[li, h, 0].item(), "dims": r}
    return specs, ev


@torch.no_grad()
def collect(net, specs, at, every, L=64, S=8, n_seq=384, batch=16, seed=778, with_labels=False):
    """Control parts E_c^T S of the chosen heads at the snap positions of training-regime traces."""
    rng, data, labels = np.random.default_rng(seed), {key: [] for key in specs}, []
    for _ in range(0, n_seq, batch):
        xb, _, st, cmd_of = make_batch(batch, L, S, rng)
        x = torch.from_numpy(xb).cuda()
        cuts = cuts_for(xb[0], at, every)

        cur = {key: [] for key in specs}

        def grab(cache, n):
            for (li, h), sp in specs.items():
                Sh = cache[li]["recurrent_state"][:, h].float()
                cur[(li, h)].append(torch.einsum("kr,bkv->brv", sp["Ec"], Sh).cpu())
        run_pieces(net, x, cuts, grab)
        for key in specs:
            data[key].append(torch.stack(cur[key], 1))  # (B, n_cuts, r, d_v)
        if with_labels:  # state after the last finished command at each cut (as an index 0..119)
            c = np.array([cmd_of[q - 1] for q in cuts if 0 < q < x.shape[1]])
            sv = np.concatenate([np.tile(np.arange(NV), (batch, 1, 1)), st], 1)[:, c]  # (B, n_cuts, 5)
            labels.append(torch.from_numpy((sv * (NV ** np.arange(NV))).sum(-1)))
    out = {key: torch.cat(v, 0).flatten(0, 1) for key, v in data.items()}  # (traces * n_cuts, r, d_v), trace-major
    return (out, torch.cat(labels).reshape(-1)) if with_labels else out


def kmeans(X, M, iters=40, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randint(len(X), (1,), device=X.device, generator=g)]
    d = torch.cdist(X, C).squeeze(1) ** 2
    for _ in range(min(M, len(X)) - 1):  # k-means++
        if d.sum() <= 0:
            break
        C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=g)]])
        d = torch.minimum(d, torch.cdist(X, C[-1:]).squeeze(1) ** 2)
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        S = torch.zeros_like(C).index_add_(0, a, X)
        n = torch.zeros(len(C), device=X.device).index_add_(0, a, torch.ones(len(X), device=X.device))
        C = torch.where(n[:, None] > 0, S / n.clamp(min=1)[:, None], C)
    a = torch.cdist(X, C).argmin(1)
    return C[torch.unique(a)]


def fit(net, at="cmd", every=1, M=1024, n_seq=384, thr=0.1, seed=0, only=None):
    W, hi = movement(net)
    specs, ev = choose(W, thr)
    if only is not None:  # restrict to given (layer, head) pairs
        specs = {key: sp for key, sp in specs.items() if key in only}
    data = collect(net, specs, at, every, n_seq=n_seq)
    for key, sp in specs.items():
        X = data[key].cuda()
        sp["shape"] = X.shape[1:]
        sp["codes"] = kmeans(X.flatten(1), M, seed=seed)
        d = torch.cdist(X.flatten(1), sp["codes"]).min(1).values.pow(2).mean()
        sp["quant_ratio"] = (d / (X - X.mean(0)).flatten(1).pow(2).sum(1).mean()).item()
        sp["beta_high"] = hi[key[0], key[1]].item()
    return specs, ev


def snapper(specs, log=None):
    def fn(cache, n):
        for (li, h), sp in specs.items():
            st = cache[li]["recurrent_state"]
            Sh = st[:, h].float()
            C = torch.einsum("kr,bkv->brv", sp["Ec"], Sh)
            j = torch.cdist(C.flatten(1), sp["codes"]).argmin(1)
            new = sp["codes"][j].view_as(C)
            st[:, h] = (Sh + torch.einsum("kr,brv->bkv", sp["Ec"], new - C)).to(st.dtype)
            if log is not None:
                log.setdefault((li, h), []).append(j.cpu())
    return fn


@torch.no_grad()
def evaluate(net, L, S, specs=None, at="cmd", every=1, n_seq=64, batch=16, seed=1234):
    rng = np.random.default_rng(seed + 1000 * L + S)  # the same traces as stage18_official.evaluate
    oks = []
    for i in range(0, n_seq, batch):
        xb, ans, _, _ = make_batch(min(batch, n_seq - i), L, S, rng)
        x = torch.from_numpy(xb).cuda()
        if specs is None:
            pred = s18.run_chunked(net, x)
        else:
            pred, _ = run_pieces(net, x, cuts_for(xb[0], at, every), snapper(specs))
        oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
    ok = torch.cat(oks)
    return {"mean": ok.mean().item(), "final": ok[:, -1].mean().item(), "all_correct": ok.all(1).float().mean().item(),
            "tokens": int(x.shape[1]), "reveals": int(ok.shape[1])}


@torch.no_grad()
def check(net):
    """(1) pieces with an untouched cache give the same predictions as one pass; (2) the recurrence rebuilt from the
    hooked keys, values and betas reproduces the cached state of the layer."""
    rng = np.random.default_rng(5)
    xb = make_batch(4, 16, 2, rng)[0]
    x = torch.from_numpy(xb).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        full = net(input_ids=x).logits.argmax(-1)
    for at, every in (("cmd", 1), ("tok", 32)):
        pred, cache = run_pieces(net, x, cuts_for(xb[0], at, every))
        print(f"pieces ({at}, every {every}): agreement with one pass {(pred == full).float().mean().item():.4f}, {len(cuts_for(xb[0], at, every))} cuts")
    rec, H = Recorder(net), net.config.num_heads
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(input_ids=x, use_cache=True)
    for li in (0, 8, 17):
        k, beta = rec.get(li, H)
        v = rec.v[li].float().view(*k.shape[:3], -1)
        S = torch.zeros(x.shape[0], H, k.shape[-1], v.shape[-1], device="cuda")
        for t in range(x.shape[1]):
            kt, vt, bt = k[:, t], v[:, t], beta[:, t]
            S = S + torch.einsum("bhk,bhv->bhkv", kt, bt[..., None] * (vt - torch.einsum("bhkv,bhk->bhv", S, kt)))
        ref = out.past_key_values[li]["recurrent_state"].float()
        print(f"layer {li}: rebuilt state vs cached state, relative error {((S - ref).norm() / ref.norm()).item():.2e}")
    rec.close()

    def zero(cache, n):  # an edit of the cached state must change what the model does next
        for li in range(len(net.model.layers)):
            cache[li]["recurrent_state"].zero_()
    pred, _ = run_pieces(net, x, cuts_for(xb[0], "cmd", 1), zero)
    print(f"states zeroed at every cut: agreement with one pass {(pred == full).float().mean().item():.4f} (must be below 1)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--spectrum", action="store_true", help="only print the movement spectrum per head")
    p.add_argument("--at", default="cmd", choices=["cmd", "tok"])
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--M", type=int, default=1024)
    p.add_argument("--fit-seqs", type=int, default=384)
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 16, 64])
    p.add_argument("--n-seq", type=int, default=64)
    p.add_argument("--heads", nargs="+", help="layer:head ..., snap only these heads (their directions still come from the movement spectrum)")
    p.add_argument("--diagnose", action="store_true", help="codeword purity against the true state (uses labels)")
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--mem", type=float, default=0.4)
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    if a.check:
        check(net)
        raise SystemExit
    if a.spectrum:
        W, hi = movement(net)
        specs, ev = choose(W)
        best = ev[..., 0].max().item()
        print(f"largest eigenvalue {best:.4f}; heads with a direction above 10%: {len(specs)} of {ev.shape[0] * ev.shape[1]}")
        for li in range(ev.shape[0]):
            print(f"layer {li:2d}: " + "  ".join(f"{ev[li, h, 0].item() / best:.2f}/{int((ev[li, h] > 0.1 * best).sum())}d/{hi[li, h].item():.2f}" for h in range(ev.shape[1])))
        raise SystemExit
    only = {tuple(int(z) for z in h.split(":")) for h in a.heads} if a.heads else None
    specs, ev = fit(net, a.at, a.every, a.M, a.fit_seqs, only=only)
    tag = f"{a.at}{a.every}_M{a.M}" + ("_" + "+".join(h.replace(":", ".") for h in a.heads) if a.heads else "")
    print(f"{tag}: {len(specs)} heads snapped: " + "; ".join(
        f"L{li}H{h} {sp['dims']}d {len(sp['codes'])}cw q{sp['quant_ratio']:.3f}" for (li, h), sp in specs.items()), flush=True)
    if a.diagnose:
        data, lab = collect(net, specs, a.at, a.every, n_seq=96, seed=4321, with_labels=True)
        for key, sp in specs.items():
            j = torch.cdist(data[key].cuda().flatten(1), sp["codes"]).argmin(1).cpu()
            cnt = torch.zeros(len(sp["codes"]), NV ** NV)
            cnt.index_put_((j, lab), torch.ones(len(j)), accumulate=True)
            print(f"   L{key[0]}H{key[1]}: purity {(cnt.max(1).values.sum() / cnt.sum()).item():.3f}, {int((cnt.sum(1) > 0).sum())} codewords used, {int((cnt.sum(0) > 0).sum())} states seen")
    path = os.path.join(OUT, f"stage18b{a.name}_snap_s{a.seed}.json")
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            res = json.load(fh)
    res[f"{tag}_heads"] = [[li, h, sp["dims"], len(sp["codes"]), sp["quant_ratio"]] for (li, h), sp in specs.items()]
    for L in a.lengths:
        for S in a.spacings:
            if S > L:
                continue
            r = evaluate(net, L, S, specs, a.at, a.every, n_seq=a.n_seq)
            res[f"{tag}_{L}_{S}"] = r
            print(f"{tag:14s} {L:5d} commands, spacing {S:3d}: mean {r['mean']:.3f}  final {r['final']:.3f}  all correct {r['all_correct']:.2f}", flush=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(res, fh)
