"""Smoke test: the flash-linear-attention DeltaNet at the size of Siems et al. (18 layers, d 512, 8 heads of 128)."""
import time, torch
from fla.models import DeltaNetConfig, DeltaNetForCausalLM

V = 64
torch.cuda.set_per_process_memory_fraction(0.33)  # at most about 5.4 GB for this process
cfg = DeltaNetConfig(vocab_size=V, hidden_size=512, num_hidden_layers=18, num_heads=8, expand_k=2, expand_v=2,
                     allow_neg_eigval=True, hidden_ratio=4, max_position_embeddings=65536, bos_token_id=1, eos_token_id=2)
net = DeltaNetForCausalLM(cfg).cuda()
print("start", flush=True)
print("parameters", sum(p.numel() for p in net.parameters()) / 1e6, "M")
print(net.model.layers[0].attn)
opt = torch.optim.AdamW(net.parameters(), lr=5e-4)
for L in (1500,):
    x = torch.randint(3, V, (3, L), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for it in range(6):
        if it == 1:
            torch.cuda.synchronize(); t0 = time.time()  # the first batch compiles the kernels
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(input_ids=x, labels=x)
        out.loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"train length {L}: {(time.time() - t0) / 5:.3f} s per batch of 3, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, loss {out.loss.item():.3f}")
net.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    x = torch.randint(3, V, (2, 256), device="cuda")
    full = net(input_ids=x).logits
    o1 = net(input_ids=x[:, :128], use_cache=True)
    pkv = o1.past_key_values
    print("cache type", type(pkv).__name__, "layers", len(pkv))
    st = pkv[0]
    print({k: (tuple(v.shape), v.dtype) if torch.is_tensor(v) else type(v).__name__ for k, v in st.items()})
    o2 = net(input_ids=x[:, 128:], past_key_values=pkv, use_cache=True)
    inc = torch.cat([o1.logits, o2.logits], 1)
    print("max |full - chunked| logits", (full.float() - inc.float()).abs().max().item(), "argmax agreement", (full.argmax(-1) == inc.argmax(-1)).float().mean().item())
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    x = torch.randint(3, V, (2, 4400), device="cuda")
    net(input_ids=x); torch.cuda.synchronize()
    print(f"inference 2 x 4400 tokens: {time.time() - t0:.2f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
