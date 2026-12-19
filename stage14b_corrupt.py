"""Stage 14, test 3: does the content of the revealed answers matter?

Dense reveals (spacing 1-8), length 8192, 64 sequences. The model's prediction at every print(variable)
is compared with the true answer while the answers fed back as input are
  true    as in normal evaluation;
  wrong   every variable answer replaced by a random wrong value;
  half    every second variable answer replaced.

Run:  python stage14b_corrupt.py none:4 L512:0,1,2 S2048:0,1,2 lstm:0,1,2 B:0,1,2,3,4
"""

import json
import os
import sys

import torch

import stage13_repl as s13
from stage13b_find import load
from stage1_eigen import OUT

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(OUT, "stage14b_corrupt.json")
    out = {}
    if os.path.exists(path):  # keep the models evaluated earlier
        with open(path, encoding="utf-8") as fh:
            out = json.load(fh)
    with torch.no_grad():
        for spec in sys.argv[1:]:
            variant, seeds = spec.split(":")
            for seed in map(int, seeds.split(",")):
                net, task = load(variant, seed, dev)
                task.spacings = s13.SPACINGS
                dig = task.b_dig if isinstance(task, s13.ReplTaskB) else task.t_av
                gen = torch.Generator(device=dev).manual_seed(141_000 + seed)
                x, _, is_pv, _ = task.batch(64, 8192, gen)
                ans = torch.zeros_like(is_pv)
                ans[:, 1:] = is_pv[:, :-1]  # positions holding a variable answer
                wrong = dig + (x - dig + torch.randint(1, task.n_var, x.shape, device=dev, generator=gen)) % task.n_var
                every2 = (ans.cumsum(1) % 2 == 0) & ans
                res = {}
                for name, m in (("true", torch.zeros_like(ans)), ("half", every2), ("wrong", ans)):
                    xin = torch.where(m, wrong, x)
                    pred = torch.cat([net(xin[i:i + 16]).argmax(-1) for i in range(0, 64, 16)])
                    ok, pv = pred[:, :-1] == x[:, 1:], is_pv[:, :-1]
                    late = pv.clone()
                    late[:, :4096] = False
                    res[name] = {"acc": (ok & pv).sum().item() / pv.sum().item(), "acc_second_half": (ok & late).sum().item() / late.sum().item()}
                out[f"{variant}_{seed}"] = res
                print(f"{variant:6s} seed {seed}: answers fed back true {res['true']['acc']:.4f} | every second one wrong {res['half']['acc']:.4f} | all wrong {res['wrong']['acc']:.4f}"
                      f"   (second half: {res['true']['acc_second_half']:.4f} | {res['half']['acc_second_half']:.4f} | {res['wrong']['acc_second_half']:.4f})", flush=True)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=1)
