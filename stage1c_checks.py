"""Stage 1c: two checks raised when reviewing stage 1.

A. mod3, poles in (-1,1), 2 steps: token 0's own poles are not at +1 (see pole_map.png).
   Does token 0 disturb the plane where token 1 rotates the state?
     - plane_change = ||A0 U - U||_F / ||U||_F, U = orthonormal basis of span{k1a, k1b}
       (0 means token 0 leaves that plane untouched)
     - ablation: evaluate with token 0 forced to be the identity (beta = 0 whenever x == 0)

B. parity, poles in (-1,1), 1 step: it was perfect up to 512. Is it perfect at any length?
   With |pole| < 1 the gap between "odd" and "even" states shrinks like |pole|^(number of 1s),
   so at some length it should drop below float32 resolution and fail.
   Evaluate at 1..8192 in buckets and compare with the predicted break length.

Run: python stage1c_checks.py      (trains one model per check, seed 0; writes results/stage1c_checks.json)
"""

import json
import math
import os
import time

import torch
import torch.nn.functional as F

from stage1_eigen import OUT, TASKS, DeltaNetLayer, make_batch

device = "cuda" if torch.cuda.is_available() else "cpu"


def train(task, beta_max, n_h, seed=0, steps=3000, batch=256, train_len=32):
    torch.manual_seed(seed)
    model = DeltaNetLayer(TASKS[task], beta_max=beta_max, n_h=n_h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        x, y = make_batch(task, batch, train_len, device, gen)
        loss = F.cross_entropy(model(x).reshape(-1, TASKS[task]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def forward_with(model, x, zero_identity=False):
    """Same as DeltaNetLayer.forward, optionally forcing token 0 to do nothing."""
    k, v, beta, q = model.token_params(model.emb(x))
    if zero_identity:
        beta = beta * (x != 0).float()[..., None]
    b, t = x.shape
    S = k.new_zeros(b, model.d_v, model.d_k)
    outs = []
    for i in range(t):
        for h in range(model.n_h):
            kt, vt = k[:, i, h], v[:, i, h]
            Sk = torch.einsum("bvk,bk->bv", S, kt)
            S = S - beta[:, i, h, None, None] * torch.einsum("bv,bk->bvk", Sk - vt, kt)
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, i]))
    return model.readout(torch.stack(outs, 1))


@torch.no_grad()
def bucket_acc(model, task, length, buckets, batch, seed, zero_identity=False):
    gen = torch.Generator(device=device).manual_seed(20_000 + seed)
    x, y = make_batch(task, batch, length, device, gen)
    correct = (forward_with(model, x, zero_identity).argmax(-1) == y).float().mean(0)
    return {f"{a + 1}-{b}": correct[a:b].mean().item() for a, b in buckets if b <= length}


def check_a():
    t0 = time.time()
    model = train("mod3", 2.0, 2)
    e1 = model.emb.weight[1][None, None]
    k1, _, b1, _ = model.token_params(e1)
    U, _ = torch.linalg.qr(k1[0, 0].T)  # (d_k, 2) orthonormal basis of span{k1a, k1b}
    A0, beta0 = model.transition(0)
    plane_change = (torch.linalg.norm(A0 @ U - U) / torch.linalg.norm(U)).item()
    e0 = model.emb.weight[0][None, None]
    k0, _, _, _ = model.token_params(e0)
    overlap = [torch.linalg.norm(U.T @ k0[0, 0, h]).item() for h in range(model.n_h)]
    buckets = [(0, 32), (32, 128), (128, 512), (512, 1024)]
    return {
        "check": "A_token0_mod3",
        "token1_beta": b1[0, 0].tolist(),
        "token0_beta": beta0,
        "token0_key_overlap_with_rotation_plane": overlap,
        "plane_change": plane_change,
        "acc_normal": bucket_acc(model, "mod3", 1024, buckets, 256, 0),
        "acc_token0_identity": bucket_acc(model, "mod3", 1024, buckets, 256, 0, zero_identity=True),
        "seconds": round(time.time() - t0, 1),
    }


def check_b():
    t0 = time.time()
    model = train("parity", 2.0, 1)
    A1, beta1 = model.transition(1)
    ev = torch.linalg.eigvals(A1.double().cpu())
    p = min(ev.real.tolist())
    # gap ~ |p|^n_ones; float32 resolution ~ 6e-8 relative; about half the tokens are 1s
    n_ones = math.log(6e-8) / math.log(abs(p))
    buckets = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192)]
    return {
        "check": "B_parity_long",
        "token1_pole": p,
        "token1_beta": beta1,
        "predicted_break_tokens_approx": round(2 * n_ones),
        "acc": bucket_acc(model, "parity", 8192, buckets, 64, 0),
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    out = []
    for fn in (check_a, check_b):
        r = fn()
        print(json.dumps(r), flush=True)
        out.append(r)
        with open(os.path.join(OUT, "stage1c_checks.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
