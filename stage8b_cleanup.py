"""Stage 8b: the content memory of the stage-8 models fails at long range; a test-time cleanup repairs it.

No training here. For every saved stage-8 model (results/models/stage8_*.pt):

1. Oracle test: give the control layer the true applied element at apply tokens. If the state is then
   right, the control layer (with its snap) is fine and the errors come from the content layer.
2. Erasure spectrum of the content layer. T_tok = I - beta k k^T per token type;
   R = sum_tok (I - T_tok^T T_tok)^2. A key direction with a small eigenvalue is erased by no token, so it
   cannot hold a binding that a later define must overwrite; whatever is written there stays for ever.
3. Cleanup: every Kc tokens, S_content <- S_content (I - E E^T), E = those directions. Linear, label-free,
   applied at chunk boundaries, so the chunkwise algorithm is unchanged.
   Rules for E:  t0.5  eigenvalue < 0.5
                 gap   everything below the largest ratio gap of the sorted spectrum
4. Evaluation at 8192 tokens (the 64 sequences of the stage-8 evaluation) and at 65,536 tokens (16 sequences).

Run:  python stage8b_cleanup.py            (all saved models)
      python stage8b_cleanup.py s3_k8:0    (one model)
      python stage8b_cleanup.py --summary
"""

import glob
import json
import os
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import stage8_bound as s8
from stage1_eigen import OUT

BUCKETS = [(0, 128), (128, 512), (512, 2048), (2048, 8192), (8192, 65536)]
SETTINGS = [("base", None, 0), ("t0.5 every 32", "t0.5", 32), ("t0.5 every 128", "t0.5", 128), ("gap every 32", "gap", 32)]
ORDER = ["none", "k32", "k8", "k1"]


class Proj(nn.Module):
    active = True

    def __init__(self, E):
        super().__init__()
        self.E = E

    def forward(self, S):
        return S - (S @ self.E) @ self.E.T, S.new_zeros(()), torch.zeros(len(S), dtype=torch.long, device=S.device)


def load(group, variant, seed, dev):
    ck = torch.load(os.path.join(OUT, "models", f"stage8_{group}_{variant}_s{seed}.pt"), map_location=dev)
    a = ck["args"]
    K = s8.SNAP_K.get(variant, 0)
    task = s8.BoundTask(group, dev)
    net = s8.BoundNet(task.V, task.G, n_h=a["n_h"], d_k=a["d_k"], opsnap=a["opsnap"], n_slot=max(16, 2 * task.G),
                      ophard=a["ophard"], direct=a["direct"]).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    corr = None
    if K:
        corr = s8.Snap("hop", net.A.d_v, net.A.d_k, a["M"]).to(dev)
        corr.load_state_dict(ck["corr"])
        corr.active = True
    return net, corr, K, task


@torch.no_grad()
def erasure(net, task):
    k, v, beta, q = [z[0] for z in net.B.params(net.emb(torch.arange(task.V, device=task.device))[None])]
    eye = torch.eye(k.shape[-1], device=task.device)
    T = eye.expand(task.V, -1, -1)
    for h in range(k.shape[1]):
        T = T @ (eye - beta[:, h, None, None] * k[:, h, :, None] * k[:, h, None, :])
    D = eye - T.transpose(1, 2) @ T
    return torch.linalg.eigh((D @ D).sum(0))


def junk(ev, vec, rule):
    if rule == "t0.5":
        return vec[:, ev < 0.5]
    ratio = ev[1:] / ev[:-1].clamp(min=1e-3 * ev[-1])
    return vec[:, :int(ratio.argmax()) + 1]


def by_bucket(c, mask=None):
    L, out = c.shape[1], {}
    for a, b in BUCKETS:
        if b <= L:
            out[f"{a + 1}-{b}"] = (c[:, a:b].float().mean() if mask is None
                                   else (c[:, a:b] & mask[:, a:b]).sum() / mask[:, a:b].sum().clamp(min=1)).item()
    return out


@torch.no_grad()
def run(net, corr, K, task, x, ys, applied, proj, Kc, oracle=False, slot_map=None):
    """Returns the statistics and the slot -> element map (most frequent applied element in the first 128 tokens)."""
    is_apply = x >= s8.N_NAME * task.G
    e = net.emb(x)
    r, _ = s8.delta_chunkwise(*net.B.params(e), proj, Kc)
    slot = net.op_logit(r).argmax(-1)
    n_slot = net.slot_emb.in_features
    if slot_map is None:
        cnt = torch.zeros(n_slot, task.G, device=x.device)
        m0 = is_apply[:, :128]
        cnt.index_put_((slot[:, :128][m0], applied[:, :128][m0]), torch.ones(int(m0.sum()), device=x.device), accumulate=True)
        slot_map = cnt.argmax(1)
    used = slot
    if oracle:  # the slot the model itself uses for this element, at apply tokens only
        inv = torch.zeros(task.G, dtype=torch.long, device=x.device)
        for s in range(n_slot - 1, -1, -1):
            if (slot[:, :128] == s).any():
                inv[slot_map[s]] = s
        used = torch.where(is_apply, inv[applied], slot)
    o, _ = s8.delta_chunkwise(*net.A.params(e + net.slot_emb(F.one_hot(used, n_slot).float())), corr, K)
    c = net.out(net.trunk(o)).argmax(-1) == ys
    return {"state_perfect": c.all(1).float().mean().item(), "state_acc": by_bucket(c),
            "retrieval_acc": by_bucket(slot_map[slot] == applied, is_apply)}, slot_map


@torch.no_grad()
def one(group, variant, seed, dev):
    net, corr, K, task = load(group, variant, seed, dev)
    ev, vec = erasure(net, task)
    res = {"group": group, "variant": variant, "seed": seed, "K": K, "erasure_spectrum": [round(z, 4) for z in ev.tolist()],
           "junk_dims": {r: int(junk(ev, vec, r).shape[1]) for r in ("t0.5", "gap")}}
    gen = torch.Generator(device=dev).manual_seed(50_000 + seed)
    task.batch(256, 2048, gen)  # the stage-8 evaluation draws this batch first; keeps the 8192-token batch identical
    data = {"8192": task.batch(64, 8192, gen), "65536": task.batch(16, 65536, torch.Generator(device=dev).manual_seed(70_000 + seed))}
    for tag, (x, ys, applied) in data.items():
        res[tag] = {}
        smap = None
        for label, rule, Kc in SETTINGS:
            proj = Proj(junk(ev, vec, rule)) if rule else None
            res[tag][label], smap0 = run(net, corr, K, task, x, ys, applied, proj, Kc, slot_map=smap)
            smap = smap0 if smap is None else smap
        res[tag]["oracle operand"], _ = run(net, corr, K, task, x, ys, applied, None, 0, oracle=True, slot_map=smap)
    # squared norm of the content state along a sequence, without and with the cleanup
    x = data["8192"][0][:16, :4096]
    pb = net.B.params(net.emb(x))
    res["content_norm2"] = {}
    for label, proj in [("base", None), ("t0.5 every 32", Proj(junk(ev, vec, "t0.5")))]:
        _, gr = s8.delta_seq(*pb, proj, 32, grab_every=32)
        res["content_norm2"][label] = {str(t): round(gr[t // 32 - 1].pow(2).sum((1, 2)).mean().item(), 1)
                                       for t in (32, 128, 512, 2048, 4096)}
    with open(os.path.join(OUT, f"stage8b_{group}_{variant}_s{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "65536"}), flush=True)
    return res


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "stage8b_*_s[0-9].json"))):
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    lines = []
    for g, v in [(g, v) for g in sorted({r["group"] for r in rows}) for v in ORDER]:
        rs = sorted([r for r in rows if r["variant"] == v and r["group"] == g], key=lambda r: r["seed"])
        if not rs:
            continue
        lines.append(f"== {rs[0]['group']}_{v}, seeds {[r['seed'] for r in rs]}; junk dims t0.5 "
                     f"{[r['junk_dims']['t0.5'] for r in rs]}, gap {[r['junk_dims']['gap'] for r in rs]}")
        for tag in ("8192", "65536"):
            for label in [s[0] for s in SETTINGS] + ["oracle operand"]:
                fp = [r[tag][label]["state_perfect"] for r in rs]
                last = [list(r[tag][label]["retrieval_acc"].values())[-1] for r in rs]
                lines.append(f"  {tag:>5s}  {label:15s} seeds fully correct {sum(z == 1.0 for z in fp)}/{len(fp)}   per seed: "
                             + " ".join(f"{z:.2f}" for z in fp) + "   retrieval acc, last range: " + " ".join(f"{z:.4f}" for z in last))
        lines.append("  content |S|^2 at 32 / 512 / 4096, base: " + "  ".join(
            "/".join(str(r["content_norm2"]["base"][t]) for t in ("32", "512", "4096")) for r in rs))
        lines.append("  content |S|^2 at 32 / 512 / 4096, cleanup: " + "  ".join(
            "/".join(str(r["content_norm2"]["t0.5 every 32"][t]) for t in ("32", "512", "4096")) for r in rs))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "stage8b_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    if "--summary" in sys.argv:
        return summary()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not jobs:
        for f in sorted(glob.glob(os.path.join(OUT, "models", "stage8_*_s[0-9].pt"))):
            g, v, s = re.match(r"stage8_([a-z0-9]+)_([a-z0-9]+)_s(\d)\.pt", os.path.basename(f)).groups()
            if v in ORDER and not os.path.exists(os.path.join(OUT, f"stage8b_{g}_{v}_s{s}.json")):
                jobs.append(f"{g}_{v}:{s}")
    for j in jobs:
        name, seed = j.split(":")
        g, v = name.split("_")
        one(g, v, int(seed), dev)


if __name__ == "__main__":
    main()
