"""Stage 10: state tracking that is not a group (some tokens overwrite or merge states), one memory block.

Stage 9 called a key direction "control" when no token erases it and later read-outs can see it. That fits
groups only, because every group operation is invertible. Here the state tokens also include operations
that are not invertible, mixed with the same key-value content as stage 9 (8 keys, 8 values):

  z7c   counter mod 7 (tokens +0 .. +6) and one "clear" token (state <- 0)
  s3a   S3 (6 element tokens) and 6 "assign" tokens (state <- c); 4 Householder steps per token, the others 2
  s3m   S3 and one "merge" token (state g <- the smaller of g and g*(1 2): 6 states -> 3)
  s3, a5   groups only, as stages 9 / 9b (same random numbers as stage 9b in phase 1)
  s3c   as s3, with the length curriculum 2 -> 32 in phase 1 (added in stage 11)
  s3h   as s3, with 3 Householder steps per token (added in stage 11)

A special token replaces a state token with probability 0.05 in training. Tests use that rate ("train")
and a rate of 0.0005 ("rare", about 4 special tokens in 8192), because frequent overwrites clean the
state by themselves.

Variants:
  none   no snapping
  c32    stage 9 criterion (conserved and observable), snap every 32 tokens
  r32, r8, r64   new criterion: control = directions that some token moves without erasing them.
         For each token, P = projector on the directions it keeps (eigenvalue of T^T T above 0.5);
         W = sum_tok P (T - I)^T (T - I) P; control = eigenvectors of W above 10% of the largest.
         Junk = conserved (stage 9 erasure rule), outside control, and not observable: set to zero.

Run:  python stage10_nongroup.py --pilot s3a [--seed 0] [--n-h 4]
      python stage10_nongroup.py --run s3a_r32:0 [--smoke]
      python stage10_nongroup.py --summary
"""

import argparse
import glob
import json
import os
import time

import torch
import torch.nn.functional as F

import stage7_a5 as s7
import stage9b_groups as s9
from stage1_eigen import OUT
from stage3_attractors import kmeans
from stage4_mixed import N_KEY, N_VAL, P_QUERY, P_WRITE, query_stats

SMALL = dict(n_h=2, d_k=32, steps1=2000, steps2=3000, M=16, curric=False)
PRESETS = {"s3": SMALL, "s3c": {**SMALL, "curric": True}, "s3h": {**SMALL, "n_h": 3}, "z7c": SMALL, "s3a": {**SMALL, "n_h": 4}, "s3m": SMALL,
           "a5": dict(n_h=4, d_k=48, steps1=8000, steps2=4000, M=128, curric=True)}
P_SPECIAL = 0.05
RATES = {"train": P_SPECIAL, "rare": 0.0005}
SNAP_K = {"c32": 32, "r32": 32, "r8": 8, "r64": 64}
ORDER = ["none", "c32", "r64", "r32", "r8"]


class AutoTask:
    """State tokens = group elements (state <- state * g) followed by special maps on the state set."""

    def __init__(self, name, device):
        if name.startswith("z"):
            n = int(name[1])
            table = (torch.arange(n)[:, None] + torch.arange(n)[None]) % n
        else:
            table = s7.make_group(name)[0]
        G = len(table)
        special = []
        if name == "z7c":
            special = [torch.zeros(G, dtype=torch.long)]
        elif name == "s3a":
            special = [torch.full((G,), c, dtype=torch.long) for c in range(G)]
        elif name == "s3m":
            special = [torch.minimum(torch.arange(G), table[:, 1])]
        self.name, self.device, self.G, self.n_special = name, device, G, len(special)
        self.n_st = G + len(special)
        self.trans = torch.stack([table[:, g] for g in range(G)] + special).to(device)  # (n_st, G): old state -> new
        self.V = self.n_st + N_KEY * N_VAL + N_KEY

    def features(self):
        n = self.n_st
        f = torch.zeros(self.V, 3 + n + N_KEY + N_VAL)
        for g in range(n):
            f[g, 0], f[g, 3 + g] = 1, 1
        for i in range(N_KEY):
            for j in range(N_VAL):
                t = n + N_VAL * i + j
                f[t, 1], f[t, 3 + n + i], f[t, 3 + n + N_KEY + j] = 1, 1, 1
            t = n + N_KEY * N_VAL + i
            f[t, 2], f[t, 3 + n + i] = 1, 1
        return f

    def batch(self, batch, length, gen=None, init_writes=True, p_special=P_SPECIAL):
        device, G, n = self.device, self.G, self.n_st
        u = torch.rand(batch, length, device=device, generator=gen)
        typ = torch.zeros(batch, length, dtype=torch.long, device=device)  # 0 state token, 1 write, 2 query
        key = torch.randint(0, N_KEY, (batch, length), device=device, generator=gen)
        val = torch.randint(0, N_VAL, (batch, length), device=device, generator=gen)
        g = torch.randint(0, G, (batch, length), device=device, generator=gen)
        typ[u < P_WRITE + P_QUERY] = 2
        typ[u < P_WRITE] = 1
        if init_writes:
            n0 = min(N_KEY, length)
            typ[:, :n0] = 1
            key[:, :n0] = torch.argsort(torch.rand(batch, N_KEY, device=device, generator=gen), 1)[:, :n0]
        if self.n_special:
            u2 = torch.rand(batch, length, device=device, generator=gen)
            sp = torch.randint(0, self.n_special, (batch, length), device=device, generator=gen)
            g = torch.where(u2 < p_special, G + sp, g)
        x = torch.where(typ == 0, g, torch.where(typ == 1, n + N_VAL * key + val, n + N_KEY * N_VAL + key))
        # running composition of the token maps (token 0 is the identity), by parallel prefix
        Fm = self.trans[torch.where(typ == 0, g, torch.zeros_like(g))]
        d = 1
        while d < length:
            Fm = torch.cat([Fm[:, :d], torch.gather(Fm[:, d:], 2, Fm[:, :-d])], 1)
            d *= 2
        y_state = Fm[:, :, 0]
        pos = torch.arange(length, device=device).expand(batch, length)
        y_val = torch.full_like(x, -100)
        dist = torch.full_like(x, -1)
        for i in range(N_KEY):
            last = torch.where((typ == 1) & (key == i), pos, torch.full_like(pos, -1)).cummax(1).values
            q = (typ == 2) & (key == i) & (last >= 0)
            y_val = torch.where(q, torch.gather(val, 1, last.clamp(min=0)), y_val)
            dist = torch.where(q, pos - last, dist)
        return x, y_state, y_val, dist


def obs_gramian(net, task, gen):
    """Key-side observability with continuations drawn from the task (as stage 9)."""
    T, _, q = net.token_maps()
    xw = task.batch(4096, 8 + 33, gen)[0][:, 8:]
    cur = q[xw[:, 0]]
    vecs = [cur]
    for i in range(1, 33):
        cur = torch.einsum("bij,bj->bi", T[xw[:, i]], cur)
        vecs.append(cur)
    V = torch.cat(vecs)
    return V.T @ V / len(V)


def value_basis(net, task, gen):
    with torch.no_grad():
        x = task.batch(512, 48, gen)[0]
        _, R = s9.states_seq(net, x, 48)
        R = R[:, 32:].reshape(-1, net.A.d_v)
    with torch.enable_grad():
        J = torch.func.vmap(torch.func.jacrev(lambda r: torch.cat(net.heads(r), -1)))(R)
    g_ev, g_vec = torch.linalg.eigh(torch.einsum("nci,ncj->ij", J, J).detach() / len(R))
    g_ev, g_vec = g_ev.flip(0), g_vec.flip(1)
    rv = max(1, int((g_ev > 0.1 * g_ev[0]).sum()))
    return g_vec[:, :rv], [round(z, 5) for z in (g_ev / g_ev[0]).tolist()]


def decompose_rot(net, task, seed=123):
    """Control = moved but not erased; junk = conserved, outside control, unobservable."""
    device = task.device
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        T, _, _ = net.token_maps()
        dk = net.A.d_k
        eye = torch.eye(dk, device=device)
        TtT = T.transpose(1, 2) @ T
        D = eye - TtT
        r_ev, r_vec = torch.linalg.eigh((D @ D).sum(0))
        cons = r_vec[:, r_ev < 0.5]
        lam, U = torch.linalg.eigh(TtT)
        P = (U * (lam > 0.5).float()[:, None, :]) @ U.transpose(1, 2)
        Mv = (T - eye) @ P
        Wt = Mv.transpose(1, 2) @ Mv  # per token
        w_ev, w_vec = torch.linalg.eigh(Wt.sum(0))
        w_ev, w_vec = w_ev.flip(0), w_vec.flip(1)
        rc = max(1, int((w_ev > 0.1 * w_ev[0]).sum()))
        Ec = w_vec[:, :rc]
        O = obs_gramian(net, task, gen)
        ref = torch.linalg.eigvalsh(Ec.T @ O @ Ec).max()
        Pc = eye - Ec @ Ec.T
        c_ev, c_vec = torch.linalg.eigh(Pc @ cons @ cons.T @ Pc)
        rest = c_vec[:, c_ev > 0.5]
        Ej = rest[:, :0]
        if rest.shape[1]:
            j_ev, j_vec = torch.linalg.eigh(rest.T @ O @ rest)
            Ej = rest @ j_vec[:, j_ev < 0.1 * ref]
        # how much each token class moves / erases the control directions
        n = task.n_st
        cls = {"group": slice(0, task.G), "special": slice(task.G, n), "write": slice(n, n + N_KEY * N_VAL),
               "query": slice(n + N_KEY * N_VAL, task.V)}
        per = {}
        for name, sl in cls.items():
            if sl.stop > sl.start:
                per[name] = {"moved": round((Ec.T @ Wt[sl].mean(0) @ Ec).diagonal().mean().item(), 4),
                             "kept": round((Ec.T @ TtT[sl].mean(0) @ Ec).diagonal().mean().item(), 4)}
        full_ev = torch.linalg.eigvalsh(O).flip(0)
    Fv, g_spec = value_basis(net, task, gen)
    info = {"erasure_spectrum": [round(z, 4) for z in r_ev.tolist()], "n_conserved": cons.shape[1],
            "move_spectrum": [round(z, 5) for z in (w_ev / w_ev[0]).tolist()], "move_top": round(w_ev[0].item(), 3),
            "control_by_token_class": per, "obs_full": [round(z, 5) for z in (full_ev / full_ev[0]).tolist()],
            "value_spectrum": g_spec, "ranks": {"control": rc, "junk": Ej.shape[1], "value": Fv.shape[1]}}
    return Ec, Ej, Fv, info


def decompose_old(net, task):
    """Stage 9 criterion; None when no direction is conserved."""
    try:
        return s9.decompose(net, task)
    except IndexError:
        return None


def init_snap(net, corr, variant, K, task, seed):
    device = task.device
    gen = torch.Generator(device=device).manual_seed(999)
    x = task.batch(8192, 32, gen)[0]
    step = min(K, 32)
    keep, _ = s9.states_seq(net, x, step)
    per = max(1024, 32768 * step // 32)
    S = torch.cat([s[torch.randperm(len(x), device=device, generator=gen)[:per]] for s in keep])
    dec = decompose_old(net, task) if variant.startswith("c") else decompose_rot(net, task)
    if dec is None:
        return None
    Ec, Ej, F_, info = dec
    corr.set_bases(Ec, Ej, F_)
    with torch.no_grad():
        SE = S @ Ec
        X = (F_.T @ SE).flatten(1)
        C = kmeans(X, corr.codes.shape[0], seed=seed)
        asg = torch.cdist(X, C).argmin(1)
        corr.codes.data.zero_()
        for m in range(len(C)):
            corr.codes.data[m, :, :Ec.shape[1]] = SE[asg == m].mean(0) if (asg == m).any() else F_ @ C[m].view(F_.shape[1], -1)
        lb, info2 = s9.beta_from(X, C)
        corr.log_beta.data.fill_(lb)
    return {**info, **info2}


@torch.no_grad()
def evaluate(net, corr, K, task, seed, smoke):
    net.eval()
    device, N_G = task.device, task.G
    res = {}
    gen = torch.Generator(device=device).manual_seed(50_000 + seed)
    for rate in (["train", "rare"] if task.n_special else ["train"]):
        for L, B, tag in [(256, 256, "len_a"), (512, 64, "len_b")] if smoke else [(2048, 256, "len_a"), (8192, 64, "len_b")]:
            x, ys, yv, dist = task.batch(B, L, gen, p_special=RATES[rate])
            sl, vl, codes = s9.forward(net, corr, x, K, collect=(tag == "len_a"))
            c = sl.argmax(-1) == ys
            r = {"length": L, "state_perfect": c.all(1).float().mean().item(),
                 "state_errors_per_seq": (~c).sum(1).float().mean().item(),
                 "state_acc": {f"{a + 1}-{b}": c[:, a:b].float().mean().item()
                               for a, b in [(0, 128), (128, 512), (512, L)] if a < b <= L},
                 "query": query_stats(vl, yv, dist)}
            if codes:
                cnt = torch.zeros(corr.codes.shape[0], N_G, device=device)
                for i, j in codes:
                    cnt.index_put_((j, ys[:, i]), torch.ones_like(j, dtype=torch.float), accumulate=True)
                r["codes_used"] = int((cnt.sum(1) > 0).sum())
                r["purity_vs_state"] = (cnt.max(1).values.sum() / cnt.sum()).item()
            res[f"{tag}_{rate}"] = r
    return res


def train(name, variant, seed, args, device, pilot=False):
    task = AutoTask(name, device)
    N_G = task.G
    K = SNAP_K.get(variant, 0)
    torch.manual_seed(seed)
    net = s9.OneBlockNet(task, d_k=args.d_k, n_h=args.n_h).to(device)
    corr = s9.CtrlSnap(net.A.d_v, net.A.d_k, args.M).to(device) if K else None
    params = list(net.parameters()) + (list(corr.parameters()) if corr else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.steps1 + (0 if pilot else args.steps2)
    sched = s7.lr_schedule(opt, total)
    gen = torch.Generator(device=device).manual_seed(seed)
    t0, log, info, acc1 = time.time(), [], {}, None
    for step in range(total):
        if step == args.steps1 and corr is not None:
            info = init_snap(net, corr, variant, K, task, seed)
            if info is None:
                info, K = {"decompose_failed": True}, 0
            else:
                corr.active = True
        x, ys, yv, _ = (s9.phase1_batch(task, step, args, gen) if step < args.steps1
                        else task.batch(args.batch, args.train_len, gen))
        sl, vl, _ = s9.forward(net, corr, x, K)
        ls = F.cross_entropy(sl.reshape(-1, N_G), ys.reshape(-1))
        lv = F.cross_entropy(vl.reshape(-1, N_VAL), yv.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        (ls + lv).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step in (args.steps1 - 1, total - 1):
            acc = (sl.argmax(-1) == ys).float().mean().item()
            qa = ((vl.argmax(-1) == yv) & (yv >= 0)).sum().item() / max(1, (yv >= 0).sum().item())
            log.append([step, round(ls.item(), 5), round(lv.item(), 5), round(acc, 4), round(qa, 4)])
            if step == args.steps1 - 1:
                acc1 = acc
            if pilot or args.verbose:
                print(f"step {step}: state CE {ls.item():.4f} acc {acc:.3f}   value CE {lv.item():.4f} acc {qa:.3f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    return net, corr, log, round(time.time() - t0, 1), info, K, task, acc1


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage10_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for task, v in [(t, v) for t in ["z7c", "s3a", "s3m", "s3", "s3c", "s3h", "a5"] for v in ORDER]:
        rs = sorted([r for r in rows if r["variant"] == v and r["task"] == task], key=lambda r: r["seed"])
        if not rs:
            continue
        s = f"{task + '_' + v:9s} n={len(rs)}  phase-1 acc: " + " ".join(f"{r['phase1_acc']:.3f}" for r in rs)
        for rate in ["train", "rare"]:
            if f"len_b_{rate}" not in rs[0]:
                continue
            s += (f"\n     [{rate:5s}] fully correct @2048: " + " ".join(f"{r[f'len_a_{rate}']['state_perfect']:.2f}" for r in rs)
                  + "  @8192: " + " ".join(f"{r[f'len_b_{rate}']['state_perfect']:.2f}" for r in rs)
                  + "   errors/seq @8192: " + " ".join(f"{r[f'len_b_{rate}']['state_errors_per_seq']:.1f}" for r in rs)
                  + "   acc 1-128: " + " ".join(f"{r[f'len_b_{rate}']['state_acc']['1-128']:.3f}" for r in rs)
                  + "   query @8192: " + " ".join(f"{r[f'len_b_{rate}']['query']['all']:.3f}" for r in rs))
            if "purity_vs_state" in rs[0][f"len_a_{rate}"]:
                s += "   purity " + " ".join(f"{r[f'len_a_{rate}'].get('purity_vs_state', float('nan')):.3f}" for r in rs)
        if "ranks" in rs[0]:
            s += "\n     ranks control/junk/value " + " ".join(
                f"{r['ranks']['control']}/{r['ranks']['junk']}/{r['ranks']['value']}" if "ranks" in r else "failed"
                for r in rs)
        lines.append(s)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage10_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


SPECTRA = ("train_log", "erasure_spectrum", "obs_in_conserved", "obs_full", "value_spectrum", "move_spectrum",
           "final_old", "final_rot")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="task_variant:seed, e.g. s3a_r32:0")
    p.add_argument("--pilot", help="task: phase 1 only, then print both decompositions")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--M", type=int)
    p.add_argument("--d-k", type=int)
    p.add_argument("--n-h", type=int)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--steps1", type=int)
    p.add_argument("--steps2", type=int)
    p.add_argument("--curric", action="store_true", default=None)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.summary:
        return summary()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = args.pilot or args.run.split(":")[0].split("_")[0]
    for k, v in PRESETS[name].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.pilot:
        net, _, _, _, _, _, task, acc1 = train(name, "none", args.seed, args, device, pilot=True)
        net.eval()
        old = decompose_old(net, task)
        print("OLD", json.dumps(old[3] if old else {"decompose_failed": True}))
        print("ROT", json.dumps(decompose_rot(net, task)[3]))
        return
    run, seed = args.run.split(":")
    variant, seed = run.split("_")[1], int(seed)
    if args.smoke:
        args.steps1, args.steps2, args.train_len, args.batch = 20, 20, 64, 32
    net, corr, log, secs, info, K, task, acc1 = train(name, variant, seed, args, device)
    res = {"task": name, "variant": variant, "seed": seed, "K": K, "M": args.M, "d_k": args.d_k, "n_h": args.n_h,
           "steps": [args.steps1, args.steps2], "curric": args.curric, "train_seconds": secs, "phase1_acc": acc1,
           "train_log": log, **info}
    res.update(evaluate(net, corr, K, task, seed, args.smoke))
    if variant == "none":  # both decompositions of the final model, for the record
        old = decompose_old(net, task)
        res["final_old"] = old[3] if old else {"decompose_failed": True}
        res["final_rot"] = decompose_rot(net, task)[3]
    if not args.smoke:
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        st = {"net": net.state_dict(), "corr": corr.state_dict() if corr else None, "args": vars(args)}
        if corr is not None and corr.Ec is not None:
            st.update({"Ec": corr.Ec, "Ej": corr.Ej, "F": corr.F})
        torch.save(st, os.path.join(OUT, "models", f"stage10_{run}_s{seed}.pt"))
    with open(os.path.join(OUT, f"stage10_{run}_s{seed}" + ("_smoke" if args.smoke else "") + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in SPECTRA}), flush=True)


if __name__ == "__main__":
    main()
