import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
import stage18_official as s
from fla.models import DeltaNetConfig, DeltaNetForCausalLM
torch.manual_seed(0); rng = np.random.default_rng(0)
cfg = DeltaNetConfig(vocab_size=s.V, hidden_size=64, num_hidden_layers=2, num_heads=2, expand_k=2, expand_v=2, allow_neg_eigval=True,
                     hidden_ratio=4, pad_token_id=0, bos_token_id=1, eos_token_id=2)
net = DeltaNetForCausalLM(cfg)
nm = s.names()
x, ans, _, _ = s.make_batch(4, 8, 1, rng); x = torch.from_numpy(x)
try:
    out = net(input_ids=x, labels=x)
    lg = out.logits.float(); pred = lg.argmax(-1)
    print("CPU forward works. logits", tuple(lg.shape), "x", tuple(x.shape), "loss", out.loss.item())
    ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, s.V), x[:, 1:].reshape(-1))
    print("my shifted CE", ce.item(), "unshifted CE", torch.nn.functional.cross_entropy(lg.reshape(-1, s.V), x.reshape(-1)).item())
    print("pred at answers", [nm[t] for t in pred[0, ans - 1].tolist()], "true", [nm[t] for t in x[0, ans].tolist()])
except Exception as e:
    print("CPU forward failed:", type(e).__name__, str(e)[:300])
