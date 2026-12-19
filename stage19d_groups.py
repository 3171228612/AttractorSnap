"""Stage 19, step 5: choosing the group of heads to snap without state labels (no training; labels only for the
purity printout and the "follows Q" column).

Candidate groups: heads chosen by the movement spectrum, per-head k-means (K clusters) on the whole memory at command
ends of in-range traces (as in stage19c_free.py); heads whose clusterings agree (adjusted Rand index above --thr) are
linked, and the linked components with at least two heads are the groups. Codewords of a group: one k-means on its
heads together (each head scaled to unit spread); at test time all heads of the group take the joint codeword.

Criteria, all from the answer tokens of the stream:
  A  in-range snap:   answer accuracy on 64 commands, spacing 8, with the group snapped at every command end
  B  long snap:       the same on 512 commands, spacing 8
  C  in-range transplant (stage19_patch.py at N = 56): the group's memories are taken from another short trace Q;
     share of answers that still equal the answer in P's own stream ("follows P"). The chosen group is the one with
     the lowest value.
Candidates: no snap, each group alone, all groups together ("union").

--at cmd: memories are clustered and snapped after the newline that ends each command (steps 3-5, swap model).
--at eq:  after the '=' of each command (step 6, full permutations: the left side is always a, b, c, d, e, so at the
          '=' the previous command is at least 11 tokens back and the right side of this one has not started).

Run (inside WSL):  python stage19d_groups.py 0 --name sw --task swap --grid selected
                   python stage19d_groups.py 0 --name sw --task swap --no-criteria --grid union
                   python stage19d_groups.py 0 --name sw --task swap --thr 0.15
                   python stage19d_groups.py 0 --name sw --task swap --check      (is the snap of each group a real intervention)
                   python stage19d_groups.py 0 --name ad --at eq --long 256 --lengths 64 128 256 512 --grid selected union
"""
import argparse
import copy
import json
import os
import numpy as np
import torch
import stage18_official as s18
from stage18_official import NV, OUT, T_DIG, T_EQ, T_VAR, make_batch
from stage18b_snap import choose, command_ends, kmeans, movement, run_pieces
from stage19_patch import run
from stage19b_proto import sid


def ari(x, y, K):
    t = torch.zeros(K, K, dtype=torch.double).index_put_((x, y), torch.ones(len(x), dtype=torch.double), accumulate=True)
    c2 = lambda v: (v * (v - 1) / 2).sum()
    e = c2(t.sum(1)) * c2(t.sum(0)) / (len(x) * (len(x) - 1) / 2)
    return ((c2(t) - e) / ((c2(t.sum(1)) + c2(t.sum(0))) / 2 - e)).item()


def components(A, thr):
    """Linked components (at least two heads) of the graph with an edge where A > thr; each sorted, in order of first head."""
    seen, out = set(), []
    for i in range(len(A)):
        if i in seen:
            continue
        comp, stack = [], [i]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            comp.append(k)
            stack += [j for j in range(len(A)) if j not in seen and A[k, j] > thr]
        if len(comp) > 1:
            out.append(sorted(comp))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--task", default="perm", choices=["perm", "swap"])
    p.add_argument("--thr", type=float, default=0.25, help="two heads are linked when the adjusted Rand index of their clusterings is above this")
    p.add_argument("--at", default="cmd", choices=["cmd", "eq"], help="where memories are clustered and snapped: after the newline that ends a command, or after its '='")
    p.add_argument("--long", type=int, default=512, help="number of commands of the long traces of criterion B")
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--fit-seqs", type=int, default=256)
    p.add_argument("--no-criteria", action="store_true", help="skip the three criteria (then --grid selected is not available)")
    p.add_argument("--check", action="store_true", help="only print how much the snap of each group changes its memories and the outputs that follow, then stop")
    p.add_argument("--grid", nargs="*", default=[], choices=["selected", "union"], help="candidates for the full evaluation table")
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 256, 512, 1024])
    p.add_argument("--spacings", type=int, nargs="+", default=[1, 8, 64])
    p.add_argument("--mem", type=float, default=0.35)
    p.add_argument("--out-tag", default="", help="added to the names of the result files (so that a run with other lengths does not replace an earlier one)")
    p.add_argument("--heads", nargs="+", default=None, help="stage 20 diagnostic: skip the grouping and use exactly these heads (e.g. L16H3) as the only group; needs --out-tag")
    p.add_argument("--offset", type=int, default=None, help="stage 20 diagnostic: cluster and snap after the k-th token of every command (1 = after '>>>', CMD_LEN = after its newline, the same as --at cmd); replaces --at, needs --out-tag")
    p.add_argument("--only-heads", action="store_true", help="with --heads: cluster only these heads (no agreement with the other heads, much faster)")
    p.add_argument("--select", default="groups", choices=["groups", "greedy"], help="how the snapped heads are found. groups (stage 19): movement spectrum, agreement of the clusterings, "
                   "transplant picks a group. greedy (stage 21): no spectrum and no grouping; over all heads, add one head at a time, the one whose transplant brings the answers closest to "
                   "those after a transplant of all heads, until nothing improves")
    p.add_argument("--scan", action="store_true", help="stage 20 diagnostic: also transplant every single head of the movement spectrum on its own (criterion C per head); needs --out-tag")
    p.add_argument("--diag", nargs="+", default=None, help="stage 21 diagnostic (uses the state labels): cells L:S, e.g. 1024:1. For the only group, with the snap after the newline: is the state of the codeword chosen at every snap the true state, and how do the answers relate to it; needs --out-tag")
    p.add_argument("--fscan", default=None, help="stage 21 diagnostic: L:S:first:step. On traces of L commands with a print after every S-th, the only group is snapped after every newline; after the commands first, first+step, ... (a print follows) the memories of other heads are replaced by those of a short in-range trace and the answer of that print is read. Greedy search for the heads whose replacement makes the answers right; needs --out-tag")
    p.add_argument("--fscan-seqs", type=int, default=64)
    p.add_argument("--heads2", nargs="+", default=None, help="stage 21 diagnostic: with --heads or --heads-from, a second group of heads with its own joint codewords (snapped too with --grid union)")
    p.add_argument("--format", action="store_true", help="stage 22: with all groups snapped, read traces of 1024 commands (a print after every 1, 8, 64 commands) in which the model's own answers are fed back, and count how often a digit is printed at the answer positions. With one group and a share below --format-thr: replace every other head alone by its memory in a short in-range trace before a print, and list the heads that remove at least --format-share of the non-digit answers (file ..._format_s{seed}.json); needs --out-tag")
    p.add_argument("--format-thr", type=float, default=0.999)
    p.add_argument("--format-share", type=float, default=0.5)
    p.add_argument("--heads2-from", default=None, help="stage 22: the second group is the list heads2 of this ..._format_ file")
    p.add_argument("--a-seqs", type=int, default=64, help="stage 21: number of in-range traces of criterion A (8 answers each)")
    p.add_argument("--heads-from", default=None, help="stage 21: take the heads from the criteria file of an earlier run of the same model (the greedy selection is then not repeated); implies --only-heads")
    a = p.parse_args()
    if a.heads_from:
        assert a.heads is None and a.select == "groups"
        with open(os.path.join(OUT, a.heads_from)) as fh:
            a.heads, a.only_heads = json.load(fh)["heads"], True
        print(f"heads from {a.heads_from}: {' + '.join(a.heads)}", flush=True)
    if a.heads2_from:
        with open(os.path.join(OUT, a.heads2_from)) as fh:
            a.heads2 = json.load(fh)["heads2"]
        assert a.heads2, "no second group in that file"
    assert not (a.no_criteria and "selected" in a.grid)
    assert a.out_tag or not (a.heads or a.scan or a.offset), "the diagnostics must not replace the result files of the frozen pipeline"
    s18.set_task(a.task)
    if a.offset is not None:
        assert 1 <= a.offset <= s18.CMD_LEN
        a.at = f"k{a.offset}"
    prev_label = a.at == "eq" or (a.offset is not None and a.offset < s18.CMD_LEN)  # the command of the cut is not finished there
    torch.cuda.set_per_process_memory_fraction(a.mem)
    net = s18.load(a.seed, name=a.name)
    sel_info = None
    if a.select == "greedy":
        assert a.heads is None
        a.out_tag = a.out_tag or "_greedy"
        nl, nh = len(net.model.layers), net.config.num_heads
        pool = [(li, h) for li in range(nl) for h in range(nh)]

        def answers(cands):
            """The answer the model prints 8 commands after the memories of some heads of an in-range trace P were replaced
            by those of another short trace Q. cands: name -> list of (layer, head), or "all". No labels."""
            N, rng, out = 56, np.random.default_rng(900 + 56), {c: [] for c in cands}
            for _ in range(0, 128, 16):
                xb, ans, _, _ = make_batch(16, N + 8, 8, rng)
                qb, _, _, _ = make_batch(16, 24, 8, rng)
                x = torch.from_numpy(xb).cuda()
                cut = int(ans[-2]) + 2  # after the newline of the print that follows command N
                _, cp = run(net, x[:, :cut])
                _, cq = run(net, torch.from_numpy(qb).cuda())
                for c, hs in cands.items():
                    cache = copy.deepcopy(cp)
                    for li, hh in (pool if hs == "all" else hs):
                        cache[li]["recurrent_state"][:, hh] = cq[li]["recurrent_state"][:, hh]
                    pred, _ = run(net, x[:, cut:], cache)
                    out[c].append(pred[:, ans[-1] - 1 - cut].cpu())
            return {c: torch.cat(v) for c, v in out.items()}

        with torch.no_grad():
            ref = answers({"none": [], "all": "all"})
            full = ref["all"]
            cur = (ref["none"] == full).float().mean().item()  # answers that are the same anyway
            nm = lambda h: f"L{h[0]}H{h[1]}"
            sel_info = {"same_without_transplant": cur, "steps": []}
            print(f"greedy selection over {len(pool)} heads; answers equal to those after a transplant of all heads: without any transplant {cur:.3f}", flush=True)
            S = []
            while cur < 1.0:
                res = answers({h: S + [h] for h in pool if h not in S})
                agree = {h: (v == full).float().mean().item() for h, v in res.items()}
                best = max(agree, key=lambda h: (agree[h], -h[0], -h[1]))
                better = sorted((h for h in agree if agree[h] > cur + 1e-9), key=lambda h: -agree[h])
                print(f"  round {len(S) + 1}: {len(better)} heads improve; best " + "  ".join(f"{nm(h)} {agree[h]:.3f}" for h in better[:6]), flush=True)
                sel_info["steps"].append({"improving": {nm(h): agree[h] for h in better}})
                if agree[best] <= cur + 1e-9:
                    break
                S.append(best)
                cur = agree[best]
            sel_info.update({"heads": [nm(h) for h in sorted(S)], "order": [nm(h) for h in S], "agreement": cur})
            print(f"selected: {' + '.join(nm(h) for h in sorted(S)) or 'nothing'}; answers equal to a transplant of all heads {cur:.3f}", flush=True)
        if not S:
            raise SystemExit("no head changes any answer when transplanted alone: the method does not apply")
        a.heads, a.only_heads = [nm(h) for h in sorted(S)], True
    if a.only_heads:
        heads = sorted((int(h[1:].split("H")[0]), int(h.split("H")[1])) for h in a.heads + (a.heads2 or []))
    else:
        heads = sorted(choose(movement(net)[0], 0.1)[0])
    H, D = len(heads), 128 * 128
    name_of = [f"L{li}H{h}" for li, h in heads]
    R = torch.randn(D, 512, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) / 128
    print(f"{H} heads" + ("" if a.only_heads else " from the movement spectrum"), flush=True)

    def mem_of(cache, idx):  # (B, len(idx), D)
        return torch.stack([cache[heads[i][0]]["recurrent_state"][:, heads[i][1]].float().flatten(1) for i in idx], 1)

    def cut_list(x_row):
        """Snap positions (exclusive token indices), one per command; the layout is the same for a whole batch."""
        ends = command_ends(x_row)
        if a.at == "cmd":
            return [e + 1 for e in ends]
        if a.offset is not None:
            return [e - s18.CMD_LEN + 1 + a.offset for e in ends]
        toks = x_row.tolist()
        return [toks.index(T_EQ, e - s18.CMD_LEN + 1, e) + 1 for e in ends]

    def fit_pass(fn, idx):
        rng = np.random.default_rng(61)
        for _ in range(0, a.fit_seqs, 16):
            xb, _, st, cmd_of = make_batch(16, 64, 8, rng)
            cuts = cut_list(xb[0])
            # make_batch counts a command as finished from its first token on; at its '=' the state is still the previous one
            cmds = [cmd_of[q - 1] - prev_label for q in cuts if 0 < q < xb.shape[1]]  # number of finished commands at each cut
            ids = sid(np.concatenate([np.tile(np.arange(NV), (16, 1, 1)), st], 1))  # column c: the state after c commands
            if a.offset is not None:  # second label, printout only: the state after the command of the cut
                both.extend(torch.from_numpy(ids[:, c + prev_label]) for c in cmds)
            run_pieces(net, torch.from_numpy(xb).cuda(), cuts, lambda cache, n: fn(mem_of(cache, idx), ids[:, cmds[n]]))

    with torch.no_grad():
        # per-head clusterings and their agreement
        feats, labs, both = [], [], []
        fit_pass(lambda m, ids: (feats.append((m @ R).half().cpu()), labs.append(torch.from_numpy(ids))), range(H))
        F, lab = torch.cat(feats), torch.cat(labs)  # (N, H, 512), (N,)
        lab_after = torch.cat(both) if both else None
        assert lab_after is None or len(lab_after) == len(lab)
        del feats
        scale = torch.stack([(F[:, h].float() - F[:, h].float().mean(0)).pow(2).sum(1).mean().sqrt() for h in range(H)])

        def purity(asg, lab=None):  # labels: printout only
            lab = globals()["lab"] if lab is None else lab
            tab = torch.zeros(int(asg.max()) + 1, 120).index_put_((asg, lab), torch.ones(len(lab)), accumulate=True)
            return tab.max(1).values.sum().item() / len(lab)

        asgs, pur = [], []
        for h in range(H):
            X = F[:, h].float().cuda()
            C = kmeans(X, a.K, iters=30, seed=h)
            asg = torch.cdist(X, C).argmin(1)
            asgs.append(asg.cpu())
            pur.append(purity(asgs[-1]))
            print(f"{name_of[h]}: {len(C)} codewords, distortion / variance {((X - C[asg]).pow(2).sum() / (X - X.mean(0)).pow(2).sum()).item():.3f}, purity by state {pur[-1]:.3f}", flush=True)
        A = np.array([[ari(asgs[i], asgs[j], a.K) if i != j else 0.0 for j in range(H)] for i in range(H)])
        top = np.sort(A[np.triu_indices(H, 1)])[::-1]
        print("largest agreements between two heads: " + " ".join(f"{v:.3f}" for v in top[:12]), flush=True)
        groups = components(A, a.thr) if a.heads is None else [[name_of.index(h) for h in a.heads]] + ([[name_of.index(h) for h in a.heads2]] if a.heads2 else [])
        G = len(groups)
        gname = ["+".join(name_of[i] for i in g) for g in groups]
        if G == 0:
            raise SystemExit(f"no two heads agree above {a.thr}")

        # joint codewords of every group
        jc = []
        for g, idx in enumerate(groups):
            X = torch.cat([F[:, h].float() / scale[h] for h in idx], 1).cuda()
            C = kmeans(X, a.K, iters=30, seed=0)
            inner = [A[i, j] for i in idx for j in idx if i < j]
            outer = [A[i, j] for i in idx for j in range(H) if j not in idx] or [float("nan")]
            inner = inner or [float("nan")]
            print(f"group {g}: {gname[g]}  agreement inside {min(inner):.3f}-{max(inner):.3f}, with other heads at most {max(outer):.3f}; "
                  f"joint clustering: {len(C)} codewords, purity by state {purity(torch.cdist(X, C).argmin(1).cpu()):.3f}"
                  + ("" if lab_after is None else f" (state before the command; by the state after it {purity(torch.cdist(X, C).argmin(1).cpu(), lab_after):.3f})"), flush=True)
            jc.append(torch.cat([C, torch.full((a.K - len(C), C.shape[1]), 1e6, device="cuda")]))
            del X
        del F
        scale = scale.cuda()

        def assign(g, m):  # (B, heads of the group, D) -> (B,) joint codeword index
            f = (m @ R) / scale[groups[g]][None, :, None]
            return torch.cdist(f.flatten(1), jc[g]).argmin(1)

        flat = [i for idx in groups for i in idx]
        off = np.cumsum([0] + [len(idx) for idx in groups])
        sums = [torch.zeros(len(idx), a.K, D, device="cuda") for idx in groups]
        cnt = [torch.zeros(a.K, device="cuda") for _ in groups]
        tabs = [torch.zeros(a.K, 120) for _ in groups]  # codeword x state counts: printout and --diag only

        def acc(m, ids):
            for g in range(G):
                mg = m[:, off[g]:off[g + 1]]
                j = assign(g, mg)
                for k in range(mg.shape[1]):
                    sums[g][k].index_add_(0, j, mg[:, k])
                cnt[g].index_add_(0, j, torch.ones(len(j), device="cuda"))
                tabs[g].index_put_((j.cpu(), torch.from_numpy(ids)), torch.ones(len(j)), accumulate=True)
        fit_pass(acc, flat)
        code = [(sums[g] / cnt[g].clamp(min=1)[None, :, None]).half() for g in range(G)]
        del sums

        def snapper(gs):
            def snap(cache, n):
                for g in gs:
                    j = assign(g, mem_of(cache, groups[g]))
                    for k, i in enumerate(groups[g]):
                        st = cache[heads[i][0]]["recurrent_state"]
                        st[:, heads[i][1]] = code[g][k, j].view(-1, 128, 128).to(st.dtype)
            return snap if gs else None

        def evaluate(gs, L, S, seed0, n=64):
            rg, oks = np.random.default_rng(seed0 + 1000 * L + S), []
            for _ in range(0, n, 16):
                xb, ans, _, _ = make_batch(16, L, S, rg)
                x = torch.from_numpy(xb).cuda()
                pred, _ = run_pieces(net, x, cut_list(xb[0]), snapper(gs))
                oks.append((pred[:, ans - 1] == x[:, ans]).float().cpu())
            ok = torch.cat(oks)
            return [ok.mean().item(), ok[:, -1].mean().item(), ok.all(1).float().mean().item()]

        if a.check:
            # is the snap of a group a real intervention? size of the change of the memories at one command end, and
            # the change of the logits over the commands and prints that follow (against a second run without a snap)
            def logits(cache, xs):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return net(input_ids=xs, past_key_values=copy.deepcopy(cache), use_cache=True).logits.float()
            for L, at in ((64, 40), (512, 400)):
                xb, ans, _, _ = make_batch(16, L, 8, np.random.default_rng(55 + L))
                x = torch.from_numpy(xb).cuda()
                cuts = cut_list(xb[0])
                cut, end = cuts[at - 1], cuts[at + 15]  # 16 commands and 2 prints follow
                _, base = run(net, x[:, :cut])
                ref = logits(base, x[:, cut:end])
                again = logits(base, x[:, cut:end])
                ap = [int(q) - 1 - cut for q in ans if cut < q < end]  # positions that predict an answer
                print(f"{L} commands, snap after command {at}; without a snap, two runs differ by at most {(again - ref).abs().max().item():.4f} in the logits", flush=True)
                for g in range(G):
                    cache = copy.deepcopy(base)
                    before = mem_of(cache, groups[g])
                    snapper([g])(cache, 0)
                    after = mem_of(cache, groups[g])
                    rel = ((after - before).norm(dim=-1) / before.norm(dim=-1)).mean(0)
                    lg = logits(cache, x[:, cut:end])
                    d = (lg - ref).abs()
                    print(f"  group {g} ({gname[g]}): change of the memory / its size, per head " + " ".join(f"{v:.2f}" for v in rel.tolist())
                          + f"; logits change mean {d.mean().item():.4f} max {d.max().item():.3f}, at the answers max {d[:, ap].max().item():.3f}; "
                          f"predicted tokens changed {(lg.argmax(-1) != ref.argmax(-1)).float().mean().item():.4f}, answers changed {(lg[:, ap].argmax(-1) != ref[:, ap].argmax(-1)).float().mean().item():.3f}", flush=True)
            raise SystemExit
        if a.format:
            assert a.out_tag
            ftag = f"stage19d{a.name}_thr{a.thr:g}" + ("" if a.at == "cmd" else f"_{a.at}") + (f"_K{a.K}" if a.K != 256 else "") + a.out_tag
            snap_all = snapper(list(range(G)))
            snapped = {heads[i] for g in groups for i in g}
            others = [(li, h) for li in range(len(net.model.layers)) for h in range(net.config.num_heads) if (li, h) not in snapped]
            nm = lambda h: f"L{h[0]}H{h[1]}"
            is_dig = lambda v: (v >= T_DIG) & (v < T_DIG + NV)

            def stream(xb, ans, stops=(), at_stop=None):
                """Reads the trace with the snap of all groups at every cut. Before an answer token is read it is replaced by the token the
                model printed there, so no answer of the generator enters the model. Returns the printed tokens (B, answers)."""
                x = torch.from_numpy(xb).cuda()
                T = x.shape[1]
                cuts = {q for q in cut_list(xb[0]) if 0 < q < T}
                aset, stops = {int(q) for q in ans}, set(stops)
                cache, prev, printed = None, 0, []
                for q in sorted(cuts | aset | stops | {T}):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = net(input_ids=x[:, prev:q], past_key_values=cache, use_cache=True)
                    cache, prev = o.past_key_values, q
                    if q in aset:
                        pv = o.logits[:, -1].argmax(-1)
                        printed.append(pv.cpu())
                        x[:, q] = pv
                    if q in cuts:
                        snap_all(cache, 0)
                    if q in stops:
                        at_stop(q, cache, x)
                return torch.stack(printed, 1)

            fres = {"groups": gname, "at": a.at, "check": {}, "scan": {}, "heads2": []}
            for S in (1, 8, 64):
                rg, pr, tr = np.random.default_rng(555 + S), [], []
                for _ in range(0, 64, 16):
                    xb, ans, _, _ = make_batch(16, 1024, S, rg)
                    pr.append(stream(xb, ans))
                    tr.append(torch.from_numpy(xb[:, ans]))
                pr, tr = torch.cat(pr), torch.cat(tr)
                d = is_dig(pr).float()
                fres["check"][str(S)] = {"digit": d.mean().item(), "digit_last_quarter": d[:, -max(1, d.shape[1] // 4):].mean().item(), "right": (pr == tr).float().mean().item()}
                print(f"format check, 1024 commands, a print after every {S:2d}: a digit is printed at {d.mean().item():.4f} of the answers "
                      f"(last quarter {fres['check'][str(S)]['digit_last_quarter']:.4f}); right answers, printout only: {fres['check'][str(S)]['right']:.4f}", flush=True)
            failing = [S for S in (1, 8, 64) if fres["check"][str(S)]["digit"] < a.format_thr]
            fres["below_thr"] = failing
            if G == 1 and failing:
                picked_all = set()
                for S in failing:
                    rg = np.random.default_rng(666 + S)
                    cand = {"none": [], "all": others}
                    cand.update({h: [h] for h in others})
                    dg = {c: [] for c in cand}
                    for _ in range(0, 128, 16):
                        xb, ans, _, _ = make_batch(16, 1024, S, rg)
                        qb, qans, _, _ = make_batch(16, 24, 8, rg)
                        _, cq = run(net, torch.from_numpy(qb[:, :qans[-1] - 11]).cuda())  # Q stops after its 24th command, before the print
                        ce = [e + 1 for e in command_ends(xb[0])]
                        stops = [ce[n - 1] for n in range(512, 1025, 64)]
                        assert all(q + 11 in set(ans.tolist()) for q in stops)

                        def at_stop(q, cache, x):
                            for c, hs in cand.items():
                                cc = copy.deepcopy(cache)
                                for li, hh in hs:
                                    cc[li]["recurrent_state"][:, hh] = cq[li]["recurrent_state"][:, hh]
                                pred, _ = run(net, x[:, q:q + 11], cc)
                                dg[c].append(is_dig(pred[:, 10]).cpu())
                        stream(xb, ans, stops, at_stop)
                    share = {c: torch.cat(v).float().mean().item() for c, v in dg.items()}
                    n_ans = len(torch.cat(dg["none"]))
                    bad = round((1 - share["none"]) * n_ans)
                    need = share["none"] + a.format_share * (1 - share["none"])
                    picked = sorted(h for h in others if share[h] >= need) if bad >= 10 else []
                    order = sorted(others, key=lambda h: (-share[h], h))
                    print(f"scan, a print after every {S}: {n_ans} answers at the stops; a digit with nothing replaced {share['none']:.4f} ({bad} not a digit), with all {len(others)} other heads replaced {share['all']:.4f}\n"
                          f"  one head replaced, best: " + "  ".join(f"{nm(h)} {share[h]:.4f}" for h in order[:8]) + f"   | median {np.median([share[h] for h in others]):.4f}, lowest {nm(order[-1])} {share[order[-1]]:.4f}\n"
                          f"  heads that remove at least {a.format_share:g} of the non-digit answers: {' '.join(nm(h) for h in picked) or 'none'}" + ("" if bad >= 10 else "  (fewer than 10 non-digit answers: no selection)"), flush=True)
                    fres["scan"][str(S)] = {"answers": n_ans, "none": share["none"], "all": share["all"], "heads": {nm(h): share[h] for h in order}, "picked": [nm(h) for h in picked]}
                    picked_all |= set(picked)
                fres["heads2"] = [nm(h) for h in sorted(picked_all)]
                print(f"second group: {' + '.join(fres['heads2']) or 'none'}", flush=True)
            with open(os.path.join(OUT, f"{ftag}_format_s{a.seed}.json"), "w") as fh:
                json.dump(fres, fh)
        if a.fscan:
            assert G == 1 and a.at == "cmd" and a.out_tag
            L, S, first, step = (int(v) for v in a.fscan.split(":"))
            assert first % S == 0 and step % S == 0
            nl_, nh_ = len(net.model.layers), net.config.num_heads
            state_heads = [heads[i] for i in groups[0]]
            others = [(li, h) for li in range(nl_) for h in range(nh_) if (li, h) not in state_heads]
            nm = lambda h: f"L{h[0]}H{h[1]}"
            snap0 = snapper([0])

            def fanswers(cands):
                """cands: name -> list of (layer, head) taken from Q. Returns name -> (right answer, digit printed), each (traces * stops,)."""
                rg = np.random.default_rng(777 + 1000 * L + S)
                ok, dg = {c: [] for c in cands}, {c: [] for c in cands}
                for _ in range(0, a.fscan_seqs, 16):
                    xb, ans, _, _ = make_batch(16, L, S, rg)
                    qb, qans, _, _ = make_batch(16, 24, 8, rg)
                    x = torch.from_numpy(xb).cuda()
                    _, cq = run(net, torch.from_numpy(qb[:, :qans[-1] - 11]).cuda())  # Q stops after its 24th command, before the print
                    cuts = cut_list(xb[0])
                    stops = {cuts[n - 1] for n in range(first, L + 1, step)}
                    assert all(q + 11 in set(ans.tolist()) for q in stops)
                    cache, prev = None, 0
                    for q in [q for q in cuts if 0 < q < xb.shape[1]] + [xb.shape[1]]:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            o = net(input_ids=x[:, prev:q], past_key_values=cache, use_cache=True)
                        cache, prev = o.past_key_values, q
                        if q < xb.shape[1]:
                            snap0(cache, 0)
                        if q in stops:
                            for c, hs in cands.items():
                                cc = copy.deepcopy(cache)
                                for li, hh in hs:
                                    cc[li]["recurrent_state"][:, hh] = cq[li]["recurrent_state"][:, hh]
                                pred, _ = run(net, x[:, q:q + 11], cc)
                                pv = pred[:, 10].cpu()
                                ok[c].append(pv == torch.from_numpy(xb[:, q + 11]))
                                dg[c].append((pv >= T_DIG) & (pv < T_DIG + NV))
                return {c: (torch.cat(ok[c]).float().mean().item(), torch.cat(dg[c]).float().mean().item()) for c in cands}

            ref = fanswers({"none": [], "all": others})
            n_ans = (len(range(first, L + 1, step))) * ((a.fscan_seqs + 15) // 16 * 16)
            print(f"fscan {L} commands, spacing {S}, stops after commands {first}, {first + step}, ..., {n_ans} answers; state heads {gname[0]} snapped\n"
                  f"  nothing replaced: right {ref['none'][0]:.4f} (a digit {ref['none'][1]:.4f});  all {len(others)} other heads replaced: right {ref['all'][0]:.4f} (a digit {ref['all'][1]:.4f})", flush=True)
            fres = {"cell": a.fscan, "answers": n_ans, "none": ref["none"], "all": ref["all"], "rounds": [], "state_heads": [nm(h) for h in state_heads]}
            Ssel, cur = [], ref["none"][0]
            for rnd in range(4):
                res = fanswers({h: Ssel + [h] for h in others if h not in Ssel})
                order = sorted(res, key=lambda h: (-res[h][0], h))
                worst = order[-1]
                print(f"  round {rnd + 1}: best " + "  ".join(f"{nm(h)} {res[h][0]:.4f}" for h in order[:8]) + f"   | median {np.median([v[0] for v in res.values()]):.4f}, lowest {nm(worst)} {res[worst][0]:.4f}", flush=True)
                fres["rounds"].append({nm(h): res[h] for h in order})
                if res[order[0]][0] <= cur + 1e-9:
                    break
                Ssel.append(order[0])
                cur = res[order[0]][0]
                if cur >= ref["all"][0] - 1e-9:
                    break
            fres.update({"selected": [nm(h) for h in Ssel], "right_with_selected": cur})
            print(f"  selected: {' + '.join(nm(h) for h in Ssel) or 'nothing'}; right {cur:.4f}", flush=True)
            with open(os.path.join(OUT, f"stage19d{a.name}_thr{a.thr:g}_K{a.K}{a.out_tag}_fscan_s{a.seed}.json"), "w") as fh:
                json.dump(fres, fh)
            raise SystemExit
        if a.diag:
            # Diagnostic with labels: the state a codeword stands for is the most frequent state of the fit memories assigned to it.
            import itertools
            assert G == 1 and a.at == "cmd" and a.out_tag
            cw_state = tabs[0].argmax(1).numpy()
            used = tabs[0].sum(1) > 0
            print(f"diagnostic: {int(used.sum())} codewords used in the fit; fit memories whose codeword stands for their state "
                  f"{(tabs[0].max(1).values.sum() / tabs[0].sum()).item():.4f}", flush=True)
            ALLP = np.array(list(itertools.permutations(range(NV))))  # state id -> value held by each variable
            dres = {}
            for cell in a.diag:
                L, S = (int(v) for v in cell.split(":"))
                for mode in ("snap", "none"):
                    rg = np.random.default_rng(1234 + 1000 * L + S)  # the traces of the evaluation table
                    sok, aok, fol, dig, st_at_ans, wtok = [], [], [], [], [], []
                    for _ in range(0, 64, 16):
                        xb, ans, st, cmd_of = make_batch(16, L, S, rg)
                        x = torch.from_numpy(xb).cuda()
                        cuts = cut_list(xb[0])
                        valid = [q for q in cuts if 0 < q < xb.shape[1]]
                        cmds = [int(cmd_of[q - 1]) for q in valid]
                        ids = sid(np.concatenate([np.tile(np.arange(NV), (16, 1, 1)), st], 1))
                        rec = []

                        def fn(cache, n):
                            j = assign(0, mem_of(cache, groups[0]))
                            rec.append(j.cpu())
                            if mode == "snap":
                                for k, i in enumerate(groups[0]):
                                    stt = cache[heads[i][0]]["recurrent_state"]
                                    stt[:, heads[i][1]] = code[0][k, j].view(-1, 128, 128).to(stt.dtype)
                        pred, _ = run_pieces(net, x, cuts, fn)
                        pred = pred.cpu().numpy()
                        dec = cw_state[torch.stack(rec, 1).numpy()]  # (16, snaps): state of the chosen codeword
                        ok_s = dec == ids[:, cmds]
                        ni = np.searchsorted(valid, ans - 1, side="right") - 1  # the last snap before each answer
                        assert (ni >= 0).all() and all(cmds[n] == cmd_of[q] for n, q in zip(ni, ans))
                        var = xb[:, ans - 1] - T_VAR
                        pv = pred[:, ans - 1]
                        sok.append(ok_s)
                        st_at_ans.append(ok_s[:, ni])
                        aok.append(pv == xb[:, ans])
                        fol.append(pv - T_DIG == ALLP[dec[:, ni]][np.arange(16)[:, None], np.arange(len(ans))[None], var])
                        dig.append((pv >= T_DIG) & (pv < T_DIG + NV))
                        wtok.append(pv[pv != xb[:, ans]])
                    sok, aok, fol, dig, sa = (np.concatenate(v) for v in (sok, aok, fol, dig, st_at_ans))
                    n_ans = aok.size
                    c = {"state_ok_answer_ok": int((sa & aok).sum()), "state_ok_answer_wrong": int((sa & ~aok).sum()),
                         "state_wrong_answer_follows_it": int((~sa & fol & ~aok).sum()), "state_wrong_answer_other": int((~sa & ~fol & ~aok).sum()),
                         "state_wrong_answer_ok": int((~sa & aok).sum())}
                    seg = [float(v.mean()) for v in np.array_split(sok, 8, axis=1)]
                    seg_a = [float(v.mean()) for v in np.array_split(aok, min(8, aok.shape[1]), axis=1)]
                    ever = ~sok.all(1)
                    first = np.where(ever, (~sok).argmax(1), sok.shape[1])
                    after = np.concatenate([~sok[b, first[b]:] for b in range(len(sok)) if ever[b]]) if ever.any() else np.zeros(0)
                    r = {"answers": n_ans, "answer_acc": float(aok.mean()), "answer_final": float(aok[:, -1].mean()), "state_ok_snaps": float(sok.mean()),
                         "counts": c, "state_ok_by_eighth": seg, "answer_ok_by_eighth": seg_a, "traces_state_ever_wrong": float(ever.mean()),
                         "wrong_after_first_wrong": float(after.mean()) if len(after) else None, "wrong_answers_that_are_digits": float(dig[~aok].mean()) if (~aok).any() else None,
                         "wrong_answers_follow_state": float(fol[~aok].mean()) if (~aok).any() else None,
                         "first_wrong_snap": [int(v) for v in first[ever]], "snaps": int(sok.shape[1])}
                    wt = np.bincount(np.concatenate(wtok), minlength=s18.V)
                    tn = {s18.BOS: "BOS", s18.T_PROMPT: ">>>", T_EQ: "=", s18.T_COMMA: ",", s18.T_PRINT: "print", s18.T_LP: "(", s18.T_RP: ")", s18.T_QUOTE: "quote", s18.T_NL: "newline"}
                    tn.update({T_VAR + i: f"variable {i}" for i in range(NV)}); tn.update({T_DIG + i: f"digit {i}" for i in range(NV)})
                    r["wrong_tokens"] = {tn.get(int(k), str(int(k))): int(wt[k]) for k in np.argsort(-wt)[:6] if wt[k]}
                    print(f"diag {L:5d} commands, spacing {S:3d}, {mode:4s}: tokens printed in place of the answer: {r['wrong_tokens']}", flush=True)
                    dres[f"{L}_{S}_{mode}"] = r
                    w = c["state_ok_answer_wrong"] + c["state_wrong_answer_follows_it"] + c["state_wrong_answer_other"]
                    print(f"diag {L:5d} commands, spacing {S:3d}, {mode:4s}: answers {r['answer_acc']:.3f} (final {r['answer_final']:.3f}); state right at {r['state_ok_snaps']:.4f} of the snaps; "
                          f"traces whose state is ever wrong {r['traces_state_ever_wrong']:.3f}, after the first wrong snap wrong at {r['wrong_after_first_wrong'] if r['wrong_after_first_wrong'] is None else round(r['wrong_after_first_wrong'], 3)}\n"
                          f"     wrong answers {w} of {n_ans}: state right {c['state_ok_answer_wrong']}, state wrong and answer follows it {c['state_wrong_answer_follows_it']}, state wrong and answer differs {c['state_wrong_answer_other']}; "
                          f"right answers with a wrong state {c['state_wrong_answer_ok']}; wrong answers that are digits {r['wrong_answers_that_are_digits']}\n"
                          f"     state right by eighth of the trace: {' '.join(f'{v:.3f}' for v in seg)}\n     answers right by eighth:            {' '.join(f'{v:.3f}' for v in seg_a)}", flush=True)
            with open(os.path.join(OUT, f"stage19d{a.name}_thr{a.thr:g}_K{a.K}{a.out_tag}_diag_s{a.seed}.json"), "w") as fh:
                json.dump({"heads": name_of, "cells": dres}, fh)
            raise SystemExit
        cands = {"none": []}
        cands.update({f"group {g}": [g] for g in range(G)})
        if G > 1:
            cands["union"] = list(range(G))
        tag = f"stage19d{a.name}_thr{a.thr:g}" + ("" if a.at == "cmd" else f"_{a.at}") + (f"_K{a.K}" if a.K != 256 and a.out_tag else "") + a.out_tag
        out = {"heads": name_of, "groups": gname, "thr": a.thr, "at": a.at, "purity": pur, "ari": A.tolist(), "select": sel_info, "K": a.K, "fit_seqs": a.fit_seqs, "a_seqs": a.a_seqs}
        selected = None
        if not a.no_criteria:
            # criteria A and B: answer accuracy with the snap, on traces that are not the evaluation traces
            crit = {c: {} for c in cands}
            for c, gs in cands.items():
                crit[c]["A"] = evaluate(gs, 64, 8, 4321, a.a_seqs)
                crit[c]["B"] = evaluate(gs, a.long, 8, 4321)
                print(f"{c:8s}: snap in range (64 commands) mean {crit[c]['A'][0]:.3f} final {crit[c]['A'][1]:.3f}   "
                      f"snap on {a.long} commands mean {crit[c]['B'][0]:.3f} final {crit[c]['B'][1]:.3f}", flush=True)
            # criterion C: in-range transplant
            N, rng = 56, np.random.default_rng(900 + 56)
            tc = {c: [i for g in gs for i in groups[g]] for c, gs in cands.items()}  # transplant candidates: lists of heads
            if a.scan:
                tc.update({f"head {name_of[i]}": [i] for i in range(H)})
            hits = {c: [[], []] for c in tc}
            for _ in range(0, 128, 16):
                xb, ans, st, _ = make_batch(16, N + 8, 8, rng)
                qb, _, sq, _ = make_batch(16, 24, 8, rng)
                x = torch.from_numpy(xb).cuda()
                cut = int(ans[-2]) + 2  # after the newline of the print that follows command N
                var = xb[:, ans[-1] - 1] - T_VAR
                s_cut, s_end, s_q = st[:, N - 1], st[:, N + 7], sq[:, -1]
                pi = np.stack([[int(np.where(s_cut[b] == s_end[b, i])[0][0]) for i in range(NV)] for b in range(16)])
                ans_p = torch.from_numpy(xb[:, ans[-1]])  # the answer in P's own stream
                ans_q = torch.from_numpy(T_DIG + s_q[np.arange(16), pi[np.arange(16), var]])  # needs the simulator: printout only
                _, cp = run(net, x[:, :cut])
                _, cq = run(net, torch.from_numpy(qb).cuda())
                for c, hs in tc.items():
                    cache = copy.deepcopy(cp)
                    for i in hs:
                        li, hh = heads[i]
                        cache[li]["recurrent_state"][:, hh] = cq[li]["recurrent_state"][:, hh]
                    pred, _ = run(net, x[:, cut:], cache)
                    o = pred[:, ans[-1] - 1 - cut].cpu()
                    hits[c][0].append((o == ans_p).float())
                    hits[c][1].append((o == ans_q).float())
            for c in cands:
                crit[c]["C"] = [torch.cat(hits[c][0]).mean().item(), torch.cat(hits[c][1]).mean().item()]
                print(f"{c:8s}: transplant in range: follows P {crit[c]['C'][0]:.3f}   (follows Q {crit[c]['C'][1]:.3f})", flush=True)
            if a.scan:
                out["scan"] = {name_of[i]: [torch.cat(hits[f"head {name_of[i]}"][k]).mean().item() for k in (0, 1)] for i in range(H)}
                order = sorted(range(H), key=lambda i: out["scan"][name_of[i]][0])
                print("transplant of one head alone, follows P (follows Q), lowest first: "
                      + "  ".join(f"{name_of[i]} {out['scan'][name_of[i]][0]:.3f} ({out['scan'][name_of[i]][1]:.3f})" for i in order[:10]), flush=True)
            single = [f"group {g}" for g in range(G)]
            selected = int(np.argmin([crit[c]["C"][0] for c in single]))
            best_b = int(np.argmax([crit[c]["B"][0] for c in single]))
            print(f"chosen by C (lowest follows P): group {selected} = {gname[selected]}", flush=True)
            print(f"chosen by B (highest mean on {a.long} commands): group {best_b} = {gname[best_b]}", flush=True)
            out.update({"criteria": crit, "selected_by_C": selected, "selected_by_B": best_b})
            with open(os.path.join(OUT, f"{tag}_criteria_s{a.seed}.json"), "w") as fh:
                json.dump(out, fh)

        for which in a.grid:
            gs = [selected] if which == "selected" else list(range(G))
            res = {"groups": [gname[g] for g in gs]}
            print(f"evaluation table, {which}: " + " | ".join(gname[g] for g in gs), flush=True)
            for L in a.lengths:
                for S in a.spacings:
                    res[f"{L}_{S}"] = r = evaluate(gs, L, S, 1234)
                    print(f"{which} {L:5d} commands, spacing {S:3d}: mean {r[0]:.3f}  final {r[1]:.3f}  all correct {r[2]:.2f}", flush=True)
            with open(os.path.join(OUT, f"{tag}_{which}_K{a.K}_s{a.seed}.json"), "w") as fh:
                json.dump(res, fh)
