import numpy as np, torch
import stage18_official as s
torch.cuda.set_per_process_memory_fraction(0.3)
torch.manual_seed(0); rng = np.random.default_rng(0)
net = s.make_net(); opt = torch.optim.AdamW(net.parameters(), lr=5e-4)
nm = s.names()
for step in range(121):
    x, ans, _, _ = s.make_batch(12, 8, 1, rng); x = torch.from_numpy(x).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(input_ids=x, labels=x)
    out.loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if step % 40 == 0:
        lg = out.logits.float()
        pred = lg.argmax(-1)
        print(step, "loss", round(out.loss.item(), 4), "logits shape", tuple(lg.shape), "x shape", tuple(x.shape), flush=True)
        print("  token accuracy all positions", (pred[:, :-1] == x[:, 1:]).float().mean().item())
        print("  at answers: pred", [nm[t] for t in pred[0, ans - 1].tolist()], "true", [nm[t] for t in x[0, ans].tolist()])
        print("  acc", (pred[:, ans - 1] == x[:, ans]).float().mean().item())
        ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, s.V), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
        print("  my CE mean", ce.mean().item(), " CE at answers", ce[:, ans - 1].mean().item(), " CE first answer", ce[:, ans[0] - 1].mean().item())
