"""Pure-PyTorch implementation of fla 0.6.1 DeltaNetForCausalLM matching stage18_official.py.

Exposes the exact module attribute names, state_dict keys, forward hooks (q_conv1d, k_conv1d,
v_conv1d, b_proj), and past_key_values cache format ('recurrent_state' [B, H, d_k, d_v],
'conv_state' tuple of 3 [B, D, 3]) required by stage18b_snap.py and stage19d_groups.py.
"""
import math
import os
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        out = x_f * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig)


class ShortConvolution(nn.Module):
    """Depthwise causal Conv1d (kernel_size=4) + SiLU returning (output, cache_out)."""

    def __init__(self, hidden_size: int, kernel_size: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size))

    def forward(self, x: torch.Tensor, cache: torch.Tensor = None, output_final_state: bool = False):
        # x: (B, T, D)
        B, T, D = x.shape
        x_bdt = x.transpose(1, 2)  # (B, D, T)
        pad = self.kernel_size - 1
        if cache is not None:
            x_in = torch.cat([cache, x_bdt], dim=-1)
        else:
            x_in = F.pad(x_bdt, (pad, 0))
        new_cache = x_in[:, :, -pad:].contiguous() if output_final_state else None
        y = F.conv1d(x_in, self.weight, bias=None, padding=0, groups=D)
        y = F.silu(y).transpose(1, 2).contiguous()
        return y, new_cache


def chunk_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
):
    """Exact chunkwise parallel WY delta-rule forward pass in float32.

    For short pieces (T <= 16, typical between per-command snap cuts), uses an adaptive
    small chunk without padding to 64 or calling solve_triangular, cutting dispatch cost.
    Recurrence per step t:
        S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
        o_t = (q_t * scale)^T S_t
    q, k, v: (B, T, H, d)
    beta:    (B, T, H)
    initial_state: (B, H, d, d) or None
    """
    orig_dtype = q.dtype
    B, T, H, d = q.shape
    if T <= 64:
        chunk_size = T

    # Rearrange to (B, H, T, d) in float32 for exact WY accumulation
    qf = q.float().permute(0, 2, 1, 3) * scale
    kf = k.float().permute(0, 2, 1, 3)
    vf = v.float().permute(0, 2, 1, 3)
    bf = beta.float().permute(0, 2, 1)  # (B, H, T)

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, pad))
    T_pad = qf.shape[2]
    n_chunks = T_pad // chunk_size
    C = chunk_size

    # Reshape into chunks: (B, H, N, C, d)
    qc = qf.view(B, H, n_chunks, C, d)
    kc = kf.view(B, H, n_chunks, C, d)
    vc = vf.view(B, H, n_chunks, C, d)
    bc = bf.view(B, H, n_chunks, C)

    # Pre-scale k and v by beta: k_beta = beta * k, v_beta = beta * v
    kb = kc * bc[..., None]
    vb = vc * bc[..., None]

    # Intra-chunk lower-triangular solve: (I + tril(kb @ k^T, -1)) T_mat = I
    # KKT[i, j] = kb_i^T k_j for j < i
    kkt = torch.matmul(kb, kc.transpose(-1, -2))  # (B, H, N, C, C)
    tril_strict = torch.tril(kkt, diagonal=-1)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    # Solve (I + tril_strict) @ T_mat = I via forward substitution (exact, fast for C=64)
    A = eye + tril_strict
    T_mat = torch.linalg.solve_triangular(A, eye.expand(B, H, n_chunks, C, C), upper=False, unitriangular=True)

    # WY representation inside each chunk:
    # u = T_mat @ vb   (pseudo-values),  w = T_mat @ kb   (pseudo-keys)
    u = torch.matmul(T_mat, vb)
    w = torch.matmul(T_mat, kb)

    # Intra-chunk causal attention output: causal_qk = tril(qc @ kc^T, 0)
    qk_intra = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)), diagonal=0)

    S = initial_state.float().clone() if initial_state is not None else torch.zeros(
        B, H, d, d, device=q.device, dtype=torch.float32
    )
    outs = []
    # Sequential loop ONLY over chunks (e.g. 16 iterations for 1024 tokens)
    for ci in range(n_chunks):
        q_i = qc[:, :, ci]      # (B, H, C, d)
        k_i = kc[:, :, ci]      # (B, H, C, d)
        w_i = w[:, :, ci]       # (B, H, C, d)
        u_i = u[:, :, ci]       # (B, H, C, d)
        qk_i = qk_intra[:, :, ci]

        v_new = u_i - torch.matmul(w_i, S)          # (B, H, C, d)
        o_i = torch.matmul(q_i, S) + torch.matmul(qk_i, v_new)
        outs.append(o_i)

        # Update state at end of chunk (for the last chunk, trim if padded)
        if ci == n_chunks - 1 and pad > 0:
            valid = C - pad
            S = S + torch.matmul(k_i[:, :, :valid].transpose(-1, -2), v_new[:, :, :valid])
        else:
            S = S + torch.matmul(k_i.transpose(-1, -2), v_new)

    out = torch.cat(outs, dim=2)[:, :, :T, :].permute(0, 2, 1, 3).contiguous()
    return out.to(orig_dtype), (S if output_final_state else None)


class DeltaNetAttention(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, expand_k=2, expand_v=2, norm_eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        self.q_conv1d = ShortConvolution(self.key_dim, kernel_size=4)
        self.k_conv1d = ShortConvolution(self.key_dim, kernel_size=4)
        self.v_conv1d = ShortConvolution(self.value_dim, kernel_size=4)

        self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, layer_cache: dict = None, use_cache: bool = False):
        B, T, _ = hidden_states.shape
        conv_state = layer_cache.get("conv_state") if layer_cache is not None else None
        rec_state = layer_cache.get("recurrent_state") if layer_cache is not None else None
        cq, ck, cv = conv_state if conv_state is not None else (None, None, None)

        q, new_cq = self.q_conv1d(self.q_proj(hidden_states), cache=cq, output_final_state=use_cache)
        k, new_ck = self.k_conv1d(self.k_proj(hidden_states), cache=ck, output_final_state=use_cache)
        v, new_cv = self.v_conv1d(self.v_proj(hidden_states), cache=cv, output_final_state=use_cache)

        q = q.view(B, T, self.num_heads, self.head_k_dim)
        k = k.view(B, T, self.num_heads, self.head_k_dim)
        v = v.view(B, T, self.num_heads, self.head_v_dim)

        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(hidden_states.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(hidden_states.dtype)

        beta = 2.0 * torch.sigmoid(self.b_proj(hidden_states).float())
        scale = self.head_k_dim ** -0.5

        o, new_rec = chunk_delta_rule_fwd(
            q, k, v, beta, scale=scale, initial_state=rec_state, output_final_state=use_cache
        )
        o = self.o_norm(o)
        o = o.reshape(B, T, self.value_dim)
        out = self.o_proj(o)

        new_cache = {"recurrent_state": new_rec, "conv_state": (new_cq, new_ck, new_cv)} if use_cache else None
        return out, new_cache


class DeltaNetMLP(nn.Module):
    def __init__(self, hidden_size=512, intermediate_size=1536):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeltaNetBlock(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, intermediate_size=1536, norm_eps=1e-6):
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.attn = DeltaNetAttention(hidden_size=hidden_size, num_heads=num_heads, norm_eps=norm_eps)
        self.mlp_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = DeltaNetMLP(hidden_size=hidden_size, intermediate_size=intermediate_size)

    def forward(self, x: torch.Tensor, layer_cache: dict = None, use_cache: bool = False):
        h, new_cache = self.attn(self.attn_norm(x), layer_cache=layer_cache, use_cache=use_cache)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_cache


class DeltaNetModel(nn.Module):
    def __init__(self, vocab_size=21, hidden_size=512, num_hidden_layers=18, num_heads=8, intermediate_size=1536, norm_eps=1e-6):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [DeltaNetBlock(hidden_size, num_heads, intermediate_size, norm_eps) for _ in range(num_hidden_layers)]
        )
        self.norm = RMSNorm(hidden_size, eps=norm_eps)


class DeltaNetForCausalLM(nn.Module):
    def __init__(self, vocab_size=21, hidden_size=512, num_hidden_layers=18, num_heads=8, intermediate_size=1536, norm_eps=1e-6):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            norm_eps=norm_eps,
        )
        self.model = DeltaNetModel(vocab_size, hidden_size, num_hidden_layers, num_heads, intermediate_size, norm_eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.grad_ckpt = False

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = False, labels: torch.Tensor = None):
        x = self.model.embeddings(input_ids)
        new_caches = [] if use_cache else None
        for li, layer in enumerate(self.model.layers):
            lc = past_key_values[li] if past_key_values is not None else None
            if self.grad_ckpt and self.training and not use_cache:
                def run_blk(inp, lyr=layer):
                    return lyr(inp, None, False)[0]
                x = torch.utils.checkpoint.checkpoint(run_blk, x, use_reentrant=False)
                nc = None
            else:
                x, nc = layer(x, layer_cache=lc, use_cache=use_cache)
            if use_cache:
                new_caches.append(nc)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return SimpleNamespace(logits=logits, loss=loss, past_key_values=new_caches)


def load_official(seed: int, name: str = "sw", device: str = "cuda", out_dir: str = None) -> DeltaNetForCausalLM:
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    net = DeltaNetForCausalLM().to(device)
    path = os.path.join(out_dir, "models", f"stage18{name}_s{seed}.pt")
    sd = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.eval()
