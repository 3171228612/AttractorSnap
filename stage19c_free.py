"""Stage 19, step 3: whole-memory snap with label-free codewords (no training; labels only for the purity printout).

Codewords per head: k-means (K clusters) on the whole memory at command ends of in-range traces (64 commands,
spacing 8), clustered after one fixed random projection to 512 dimensions; the codeword is the cluster mean in the
full space. At test time, at the end of every `--every`-th command, the whole memory of each chosen head is replaced
by its nearest codeword (each head on its own).

Run (inside WSL):  python stage19c_free.py 0 --name sw --task swap --heads 10:6 12:6 12:7 14:6
                   python stage19c_free.py 0 --name sw --task swap --heads spectrum
Step 4:            ... --heads 10:6 12:6 12:7 14:6 --K 1024 --fit-seqs 512     (A: more codewords, more fit traces)
                   ... --heads 10:6 12:6 12:7 14:6 --joint                     (B: one k-means on the 4 heads together)
                   ... --heads spectrum --ari                                  (C: agreement between the heads' clusterings)
"""
import argparse
import json
import os
import numpy as np
import torch
import stage18_official as s18
from stage18_official import OUT, make_batch
from stage18b_snap import choose, cuts_for, kmeans, movement, run_pieces
from stage19b_proto import sid

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--heads", nargs="+", required=True, help="layer:head ... | spectrum")
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--fit-seqs", type=int, default=256)
    p.add_argument("--every", type=int, nargs="+", default=[1])
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 256, 512, 1024])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 64])
    p.add_argument("--mem", type=float, default=0.35)
    p.add_argument("--joint", action="store_true", help="one k-means on all chosen heads together (each head scaled to unit spread); snap all heads by the joint codeword")
    p.add_argument("--ari", action="store_true", help="only print the agreement (adjusted Rand index) between the heads' clusterings, then stop")
    a = p.parse_args()
    s18.set_task(a.task)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    if a.heads == ["spectrum"]:
        heads = sorted(choose(movement(net)[0], 0.1)[0])
        tag = "spectrum"
    else:
        heads = [tuple(int(z) for z in h.split(":")) for h in a.heads]
        tag = "+".join(h.replace(":", ".") for h in a.heads)
    if a.joint:
        tag += "_joint"
    if a.fit_seqs != 256:
        tag += f"_fit{a.fit_seqs}"
    H, D = len(heads), 128 * 128
    R = torch.randn(D, 512, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) / 128
    print(f"{H} heads: " + " ".join(f"L{li}H{h}" for li, h in heads), flush=True)

    def mem_of(cache):  # (B, H, D)
        return torch.stack([cache[li]["recurrent_state"][:, h].float().flatten(1) for li, h in heads], 1)

    def fit_pass(fn):
        rng = np.random.default_rng(61)
        for _ in range(0, a.fit_seqs, 16):
            xb, _, st, cmd_of = make_batch(16, 64, 8, rng)
            cuts = cuts_for(xb[0], "cmd", 1)
            cmds = [cmd_of[q - 1] for q in cuts if 0 < q < xb.shape[1]]
            ids = sid(st)
            run_pieces(net, torch.from_numpy(xb).cuda(), cuts, lambda cache, n: fn(mem_of(cache), ids[:, cmds[n] - 1]))

    with torch.no_grad():
        feats, labs = [], []
        fit_pass(lambda m, ids: (feats.append((m @ R).half().cpu()), labs.append(torch.from_numpy(ids))))
        F, lab = torch.cat(feats), torch.cat(labs)  # (N, H, 512), (N,)
        del feats
        cents, asgs = [], []
        scale = torch.stack([(F[:, h].float() - F[:, h].float().mean(0)).pow(2).sum(1).mean().sqrt() for h in range(H)]).cuda()
        for h in range(H):
            X = F[:, h].float().cuda()
            C = kmeans(X, a.K, iters=30, seed=h)
            asg = torch.cdist(X, C).argmin(1)
            asgs.append(asg.cpu())
            ratio = (X - C[asg]).pow(2).sum() / (X - X.mean(0)).pow(2).sum()
            tab = torch.zeros(len(C), 120).index_put_((asg.cpu(), lab), torch.ones(len(lab)), accumulate=True)
            print(f"L{heads[h][0]}H{heads[h][1]}: {len(C)} codewords, distortion / variance {ratio.item():.3f}, purity by state {tab.max(1).values.sum().item() / len(lab):.3f}", flush=True)
            cents.append(torch.cat([C, torch.full((a.K - len(C), 512), 1e6, device="cuda")]))
        cents = torch.stack(cents)  # (H, K, 512)
        if a.ari:
            def ari(x, y):
                t = torch.zeros(a.K, a.K, dtype=torch.double).index_put_((x, y), torch.ones(len(x), dtype=torch.double), accumulate=True)
                c2 = lambda v: (v * (v - 1) / 2).sum()
                e = c2(t.sum(1)) * c2(t.sum(0)) / (len(x) * (len(x) - 1) / 2)
                return ((c2(t) - e) / ((c2(t.sum(1)) + c2(t.sum(0))) / 2 - e)).item()
            A = torch.tensor([[ari(asgs[i], asgs[j]) if i != j else 0.0 for j in range(H)] for i in range(H)])
            print("agreement of the clusterings (adjusted Rand index); for every head its three closest partners:")
            for i in range(H):
                top = A[i].argsort(descending=True)[:3].tolist()
                print(f"L{heads[i][0]}H{heads[i][1]}: " + "  ".join(f"L{heads[j][0]}H{heads[j][1]} {A[i, j]:.3f}" for j in top), flush=True)
            with open(os.path.join(OUT, f"stage19c{a.name}_ari_{tag}_K{a.K}_s{a.seed}.json"), "w") as fh:
                json.dump({"heads": [f"L{li}H{h}" for li, h in heads], "ari": A.tolist()}, fh)
            raise SystemExit
        if a.joint:
            X = torch.cat([F[:, h].float() / scale[h].cpu() for h in range(H)], 1).cuda()
            C = kmeans(X, a.K, iters=30, seed=0)
            asg = torch.cdist(X, C).argmin(1)
            tab = torch.zeros(len(C), 120).index_put_((asg.cpu(), lab), torch.ones(len(lab)), accumulate=True)
            print(f"joint: {len(C)} codewords, purity by state {tab.max(1).values.sum().item() / len(lab):.3f}", flush=True)
            jc = torch.cat([C, torch.full((a.K - len(C), C.shape[1]), 1e6, device="cuda")])
            del X

        def assign(m):  # (B, H, D) -> (H, B) codeword index per head
            f = (m @ R)
            if a.joint:
                return torch.cdist((f / scale[None, :, None]).flatten(1), jc).argmin(1)[None].expand(H, -1)
            return torch.cdist(f.transpose(0, 1), cents).argmin(2)
        del F
        sums, cnt = torch.zeros(H, a.K, D, device="cuda"), torch.zeros(H, a.K, device="cuda")

        def acc(m, ids):
            j = assign(m)
            for h in range(H):
                sums[h].index_add_(0, j[h], m[:, h])
                cnt[h].index_add_(0, j[h], torch.ones(len(ids), device="cuda"))
        fit_pass(acc)
        code = (sums / cnt.clamp(min=1)[..., None]).half()
        del sums

        def snap(cache, n):
            m = mem_of(cache)
            j = assign(m)
            for h, (li, hh) in enumerate(heads):
                st = cache[li]["recurrent_state"]
                st[:, hh] = code[h, j[h]].view(-1, 128, 128).to(st.dtype)

        res = {}
        for every in a.every:
            for L in a.lengths:
                for S in a.spacings:
                    rg, oks = np.random.default_rng(1234 + 1000 * L + S), []
                    for i in range(0, 64, 16):
                        xb, ans, _, _ = make_batch(16, L, S, rg)
                        x = torch.from_numpy(xb).cuda()
                        pred, _ = run_pieces(net, x, cuts_for(xb[0], "cmd", every), snap)
                        oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
                    ok = torch.cat(oks)
                    res[f"{every}_{L}_{S}"] = [ok.mean().item(), ok[:, -1].mean().item(), ok.all(1).float().mean().item()]
                    print(f"{tag} K{a.K} every {every}  {L:5d} commands, spacing {S:3d}: mean {ok.mean():.3f}  final {ok[:, -1].mean():.3f}  all correct {ok.all(1).float().mean():.2f}", flush=True)
    with open(os.path.join(OUT, f"stage19c{a.name}_{tag}_K{a.K}_s{a.seed}.json"), "w") as fh:
        json.dump(res, fh)
