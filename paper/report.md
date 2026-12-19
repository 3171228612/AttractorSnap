# Paper Report: Machine Learning (Springer) Revision

## 1. Core Thesis, Handle, and Route
- **Handle**: Sparse Inference-Time Attractor Snapping (`\mname`)
- **Tension Type**: *Unexplained phenomenon + obvious-fix-too-costly* (`L4` + `L1`): even converged negative-eigenvalue DeltaNet checkpoints with exact local transitions drift steadily across hundreds of tokens, while brute-force `4x` curriculum retraining (`0.262` at `1024_8`), norm clipping (`0.154`), and unlocalized whole-state Euclidean snapping (`0.091`) fail.
- **Claim**: Discovering 1 to 4 causally active recurrent heads offline on training-horizon (`L=64`) traces via greedy forward patching and snapping only those normalized projected states sparsely every `Delta in {8, 16}` commands stabilizes fast-weight DeltaNet recurrence out to `64x` training horizon (`1.000` across `8/8` held-out models at `L=1024` in `0.81x–0.94x` runtime at batch 32; `1.000` across `8/8` models at `L=4096, S=64, Delta=8`).
- **Closest Prior Works & Checkable Differences**:
  - `grazzi2025negative` / `siems2025deltaproduct`: expand step expressivity during pretraining; `\mname` freezes weights and arrests multi-hundred-step drift strictly post hoc at inference time.
  - `siems2026code` / `chung2026errorcontrol` / `kamber2026lr`: retrain with longer curricula or losses; `\mname` requires zero gradient updates and succeeds where `4x` curricula collapse (`1.000` vs `0.262` at `1024_8`).
  - `wang2019srnn` / `brandoit2026nfsm`: enforce attractors or finite-state cells during training; `\mname` localizes sparse heads post hoc and preserves chunkwise parallel execution between boundary snaps.

## 2. Claim-to-Evidence Map
| Claim | Method Section | Evidence (Tables / Figures) | Ablation / Control |
|---|---|---|---|
| Fast-weight drift causes long-horizon collapse via subspace accumulation | Sec. 3.1, 3.2 | Fig. 1A, Fig. 2A, Table 1 | 4-quadrant norm probe; `2x2` `A_5` Mahalanobis vs Euclidean (`0.907` vs `0.091`) |
| Sparse Voronoi snapping bounds drift cyclically | Sec. 3.3 (Prop. 1) | Remark 1, Fig. 2B | `Z_3` capacity law; Level-B `S_3` 0-train `8/10 >= 0.998`; `sw_s9` `ev=8 > ev=1` |
| Persistent state concentrates in 1–4/144 heads | Sec. 4.2, Sec. 5.3 | Fig. 4A, Table 3 | Causal `4` vs `140` head patching (`1.000` vs `0.242`); Random-heads ablation (`0.160`) |
| Post-hoc `v3` (`L<=64` labels for Crit. A only) solves `8/8` at `16x` and `8/8` (`S=64, D=8`) at `64x` | Sec. 4.2, 4.3 | Tables 2–3, Figs. 1B, 5 | Multi-cohort `v1 (3/8) -> v2 (6/8) -> v3 (8/8)` + Clopper-Pearson CI; Stage 26 Base & `4x` Curric |
| Sparse cadence preserves accuracy & low runtime | Sec. 5.5 | Table 4, Fig. 6A | `L=1024` sweep (`0.81x-0.94x`) + `L=4096` sweep (Exp-B, Perm `1.12x-1.17x` at `ev=16`) |
| Joint codebooks & aligned boundaries are required | Sec. 5.6 | Table 5, Fig. 6B | Norm clip (`0.154`), Per-head (`0.443` multi-head), Wrong pos (Perm `0.367`), `G_1`-only (`0.881`) |
| Stable above `K>=512`; failure is Voronoi mis-snap not format drift | Sec. 5.7 | Tables 6–7, Figs. 6C, 7 | Stage 26 Exp-C `K`-sweep (`128..2048`) + `sw_s9` `K2048_fit1024` & `Delta=8` mitigation |

## 3. Figure Plan (7 Vector PDFs)
1. `fig1_teaser.pdf` (Sec. 1): Fast-weight drift (`L=512`) + `L=64..4096` held-out generalization (`Base`, `4x Curric`, `Delta=1`, `Delta=8`).
2. `fig2_mechanism_a5.pdf` (Sec. 3.2): Separated Zero-train (`2049-8192`) vs Snap-trained (`57k-65k`) `A_5` bars + chunkwise vs token-loop/dense runtime & VRAM.
3. `fig3_pipeline.pdf` (Sec. 4): Exact frozen `v3` architecture (Greedy Patching -> RMS+JL+K-Means++ -> Criterion A -> Unlabelled AR Audit -> Stage B sparse snaps).
4. `fig4_drift_head_patching.pdf` (Sec. 5.3): `4` vs `140` head patching (`N=56..504`) + unsnapped blockwise decay (`sw_s9`).
5. `fig5_horizon_curriculum.pdf` (Sec. 5.4): Complete `L=64..4096` Swap & Perm curves (`Base` Stage 26, `4x Curric`, `Delta=1`, `Delta=8`).
6. `fig6_sparsity_ablation.pdf` (Sec. 5.5–5.6): `L=1024` & `L=4096` sparsity Pareto + Dual-bar component ablation (`Final / All-corr.`) + `sw_s9` state-vs-answer audit.
7. `fig7_k_sensitivity.pdf` (Sec. 5.7): `K=128..2048` 4-model capacity sweep + `sw_s9` mitigation (`K=2048, fit=1024` & `Delta=8`).

## 4. Author Action Checklist (`[TO_FILL]`) & Style Checks
- Authors filled: `Wuyang Luan` (School of Artificial Intelligence, Jilin University) and `Junhui Li` (College of Computer Science, Chongqing University, Corresponding Author).
- Remaining placeholders in `main.tex`: Funding grant statement, confirmation of author contribution roles, and Generative AI disclosure (GitHub URL filled: `https://github.com/3171228612/AttractorSnap`).
- `check_draft.py` (all 7 sections): `0 error(s), 0 warning(s), 1 note(s)`. `style_metrics.py`: Abstract `183` words / mean `22.9`w / `4` numbers; Intro `667` words / mean `20.8`w / `3` numbers. `check_figures.py --layout one`: `0 error(s)` (`7` figs, `7` tables for 20-page journal manuscript).
- **Notes for Limitations (kept out of Abstract/Intro, documented in Sec. 5.8)**: finite tabular codebooks vs product/residual VQ for open-ended state; head-level separability vs low-rank subspace projections; single pretrained family (`80.6M` negative-eigenvalue DeltaNet) pending cross-architecture LLM validation; Python segment-dispatch overhead at `L=4096, batch=8` (`1.89x–4.05x`).
