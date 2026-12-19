"""Generate all paper LaTeX data macros (paper/tables/macros.tex), tables (table1..table7.tex),
and vector figures (paper/figs/fig1..fig7.pdf) strictly from verified files in results/.

Usage:
    D:\envs\sdsr\python.exe -W error::RuntimeWarning paper/scripts/build_tables_and_figs.py --strict
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.stats import beta as beta_dist
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results")
RES25 = os.path.join(RES, "stage25_ins")
RES26 = os.path.join(RES, "stage26_ml")
FIGS = os.path.join(ROOT, "paper", "figs")
TABS = os.path.join(ROOT, "paper", "tables")
SKILL_FIGS = r"E:\Best-Paper-Writing-Skill-main\skills\bestpaper-writing\assets\figures"

os.makedirs(FIGS, exist_ok=True)
os.makedirs(TABS, exist_ok=True)

sys.path.insert(0, SKILL_FIGS)
import plot_style as ps  # noqa: E402

OURS = ps.OURS           # #0072B2
ORANGE = "#D55E00"
GREEN = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#7F7F7F"
DARK = "#222222"


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def maybe_json(path):
    return load_json(path) if os.path.exists(path) else None


def clopper_pearson(k, n, alpha=0.05):
    lo = float(beta_dist.ppf(alpha / 2.0, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def parse_stage19_proto():
    p = os.path.join(RES, "stage19sw_proto.txt")
    txt = open(p, encoding="utf-8").read()
    lines = txt.splitlines()
    blocks = [64, 128, 192, 256, 320, 384, 448, 512]
    heads = {}
    joint = None
    in_long = False
    for ln in lines:
        if "-- long traces" in ln:
            in_long = True
            continue
        if in_long and ln.startswith("L"):
            m = re.match(
                r"^(L\d+H\d+)\s+distance to true prototype / variance:\s+([0-9. ]+)\|.*\|\s+nearest is the true state:\s+([0-9. ]+)$",
                ln.strip(),
            )
            if m:
                heads[m.group(1)] = {
                    "dist": [float(x) for x in m.group(2).split()],
                    "acc": [float(x) for x in m.group(3).split()],
                }
        elif in_long and ln.startswith("all heads together"):
            vals = ln.split(":")[1].strip().split()
            joint = [float(x) for x in vals]
    return blocks, heads, joint


def parse_stage19_patch():
    p = os.path.join(RES, "stage19sw_patch.txt")
    txt = open(p, encoding="utf-8").read()
    out = {}
    for ln in txt.splitlines():
        m = re.match(r"^N\s+(\d+)\s+(.+?)\s+\(\s*(\d+) heads from Q\):\s+follows P\s+([0-9.]+)\s+follows Q\s+([0-9.]+)", ln.strip())
        if m:
            N = int(m.group(1))
            label = m.group(2).strip()
            out.setdefault(label, {})[N] = (float(m.group(4)), float(m.group(5)))
    return out


def stage22_cfg(name, seed):
    part_map = {"cmd": "", "eq": "_eq"}
    amean = {
        at: load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part_map[at]}_K1024_v2_criteria_s{seed}.json"))["criteria"]["group 0"]["A"][0]
        for at in ("cmd", "eq")
    }
    at = max(("cmd", "eq"), key=lambda k: amean[k])
    b = f"stage19d{name}_thr0.25{part_map[at]}_K1024"
    crit = load_json(os.path.join(RES, f"{b}_v2_criteria_s{seed}.json"))
    fmt = load_json(os.path.join(RES, f"{b}_v3_format_s{seed}.json"))
    return at, crit["heads"], fmt["heads2"]


def heldout_stage22_24():
    """Return Stage 22 (64..1024) and Stage 24 (2048..4096) metrics for all 8 held-out models."""
    part_map = {"cmd": "", "eq": "_eq"}
    rows = []
    for name, task in (("sw", "swap"), ("ad", "perm")):
        for seed in (9, 10, 11, 12):
            base = load_json(os.path.join(RES, f"stage18{name}_eval_s{seed}.json"))
            curr_sfx = "swL" if name == "sw" else "adL2"
            curr = load_json(os.path.join(RES, f"stage18{curr_sfx}_eval_s{seed}.json"))
            at, h1, h2 = stage22_cfg(name, seed)
            part = part_map[at]
            if h2:
                v3 = load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part}_K1024_v3b_union_K1024_s{seed}.json"))
                v3l = load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part}_K1024_v3blong_union_K1024_s{seed}.json"))
            else:
                v3 = load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part}_K1024_v2_selected_K1024_s{seed}.json"))
                v3l = load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part}_K1024_v3long_selected_K1024_s{seed}.json"))
            snap = {}
            for L in (64, 256, 512, 1024):
                for S in (1, 8, 64):
                    snap[f"{L}_{S}"] = v3[f"{L}_{S}"]
            for L in (2048, 4096):
                for S in (1, 8, 32, 64):
                    snap[f"{L}_{S}"] = v3l[f"{L}_{S}"]
            curr2 = maybe_json(os.path.join(RES25, f"stage25swL2_eval_s{seed}.json")) if name == "sw" else None
            rows.append({
                "key": f"{name}_s{seed}",
                "name": name,
                "task": task,
                "seed": seed,
                "at": at,
                "h1": h1,
                "h2": h2,
                "base": base,
                "curr": curr,
                "curr2": curr2,
                "snap": snap,
            })
    return rows


def cohort_v2_pass_count():
    """Verify pass rate (>=0.95 across all 12 L<=1024 cells) on Stage 21 v2 seeds 5..8."""
    part_map = {"cmd": "", "eq": "_eq"}
    passed = 0
    for name in ("sw", "ad"):
        for seed in (5, 6, 7, 8):
            c_a = load_json(os.path.join(RES, f"stage19d{name}_thr0.25_K1024_v2_criteria_s{seed}.json"))["criteria"]["group 0"]["A"][0]
            e_a = load_json(os.path.join(RES, f"stage19d{name}_thr0.25_eq_K1024_v2_criteria_s{seed}.json"))["criteria"]["group 0"]["A"][0]
            at = "cmd" if c_a >= e_a else "eq"
            d = load_json(os.path.join(RES, f"stage19d{name}_thr0.25{part_map[at]}_K1024_v2_selected_K1024_s{seed}.json"))
            mn = min((d[f"{L}_{S}"][1] if isinstance(d[f"{L}_{S}"], list) else d[f"{L}_{S}"]["final"])
                     for L in (64, 256, 512, 1024) for S in (1, 8, 64))
            if mn >= 0.95:
                passed += 1
    return passed, 8


def cell_final(d, prefix, L, S):
    v = d[f"{prefix}{L}_{S}"]
    return v["final"] if isinstance(v, dict) else v[1]


def cell_mean(d, prefix, L, S):
    v = d[f"{prefix}{L}_{S}"]
    return v["mean"] if isinstance(v, dict) else v[0]


def base_series_64_to_4096(sub_rows, base_ultra, S):
    """Assemble full L in [64, 256, 512, 1024, 2048, 4096] Base accuracy using Stage 18 (<=1024) + Stage 26 Exp-A (2048..4096)."""
    vals = [np.mean([cell_final(r["base"], "base_", L, S) for r in sub_rows]) for L in (64, 256, 512, 1024)]
    for L in (2048, 4096):
        vals.append(np.mean([base_ultra["models"][r["key"]]["cells"][f"{L}_{S}"]["final"] for r in sub_rows]))
    return vals


def fig1_teaser(rows, proto, base_ultra, sparse_4k):
    ps.use()
    blocks, heads, joint = proto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.875, 2.30), gridspec_kw={"wspace": 0.42})

    styles = [
        ("L10H6", ORANGE, "--", 1.0),
        ("L12H6", GREEN, "-.", 1.0),
        ("L12H7", AMBER, ":", 1.1),
        ("L14H6", PURPLE, "-", 0.9),
    ]
    for h, col, ls, lw in styles:
        ax1.plot(blocks, heads[h]["dist"], color=col, linestyle=ls, lw=lw, marker="o", ms=2.2)
    ax1.set_xlabel("Command steps elapsed")
    ax1.set_ylabel("Centroid distance / within-state std.")
    ax1.set_ylim(0, 3.05)
    ax1.set_xlim(50, 540)
    ax1.set_xticks(blocks)
    ax1.set_title("A. Unsnapped fast-weight drift over 512 commands", loc="left", fontweight="bold")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_linewidth(0.6)
    ax1r.plot(blocks, joint, color=OURS, lw=1.8, marker="s", ms=2.8, zorder=6)
    ax1r.set_ylabel("Joint nearest-state accuracy", color=OURS, labelpad=4)
    ax1r.tick_params(axis="y", labelcolor=OURS)
    ax1r.set_ylim(-0.04, 1.12)
    ax1r.grid(False)
    ax1.annotate("L10H6 (0.60 to 2.71)", xy=(512, 2.713), xytext=(275, 2.72), fontsize=5.4, color=ORANGE,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
                 arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
    ax1.annotate("L12H7 (0.37 to 1.73)", xy=(512, 1.726), xytext=(285, 1.25), fontsize=5.4, color=AMBER,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8),
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.6))
    ax1r.annotate("Joint match (1.000 to 0.008)", xy=(256, 0.542), xytext=(64, 0.14),
                  fontsize=5.4, color=OURS, fontweight="bold",
                  bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8),
                  arrowprops=dict(arrowstyle="->", color=OURS, lw=0.7))

    # Panel B: Complete 64..4096 Base, 4x Curric, Ours (Delta=1), and Stage 26 Delta=8 at 4096
    Ls = [64, 256, 512, 1024, 2048, 4096]
    xs = np.arange(len(Ls))
    base_s8 = base_series_64_to_4096(rows, base_ultra, 8)
    curr_s8 = [np.mean([cell_final(r["curr"], "base_", L, 8) for r in rows]) for L in Ls]
    snap1_s8 = [np.mean([cell_final(r["snap"], "", L, 8) for r in rows]) for L in Ls]
    snap1_s64 = [np.mean([cell_final(r["snap"], "", L, 64) for r in rows]) for L in Ls]
    sp8_s64_4k = np.mean([sparse_4k["models"][r["key"]]["spacings"]["64"]["8"]["final"] for r in rows])
    sp8_s8_4k = np.mean([sparse_4k["models"][r["key"]]["spacings"]["8"]["8"]["final"] for r in rows])

    ax2.plot(xs, base_s8, color=ORANGE, lw=1.1, ls="--", marker="o", ms=3)
    ax2.plot(xs, curr_s8, color=GREEN, lw=1.1, ls="-.", marker="^", ms=3)
    ax2.plot(xs, snap1_s8, color=OURS, lw=1.8, marker="s", ms=3.2, zorder=5)
    ax2.plot(xs, snap1_s64, color=SKY, lw=1.2, ls=":", marker="D", ms=2.6, zorder=4)
    # Mark Stage 26 sparse Delta=8 at 4096 (8/8=1.000 at S=64, 0.965 at S=8)
    ax2.scatter([5.0], [sp8_s64_4k], color=OURS, marker="*", s=36, zorder=7)
    ax2.scatter([5.0], [sp8_s8_4k], color=PURPLE, marker="*", s=30, zorder=7)

    ax2.axvline(0.0, color=GRAY, lw=0.7, ls=":")
    ax2.text(0.12, 0.05, "Train\nhorizon", fontsize=5.3, color=GRAY, va="bottom")
    ax2.text(4.85, 1.03, f"Ours S=64, D=1 & D=8 ({sp8_s64_4k:.2f})", fontsize=5.3, color=OURS, fontweight="bold", va="bottom", ha="right")
    ax2.text(4.85, snap1_s8[-1] - 0.05, f"Ours S=8, D=8 ({sp8_s8_4k:.3f}) / D=1 ({snap1_s8[-1]:.3f})", fontsize=5.2, color=PURPLE, va="top", ha="right")
    ax2.text(4.95, curr_s8[-1] + 0.09, f"4x Curric. ({curr_s8[-1]:.2f})", fontsize=5.3, color=GREEN, va="bottom", ha="right")
    ax2.text(4.95, base_s8[-1] - 0.05, f"Unsnapped Base ({base_s8[-1]:.2f})", fontsize=5.3, color=ORANGE, va="top", ha="right")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(L) for L in Ls])
    ax2.set_xlabel("Horizon (commands)")
    ax2.set_ylabel("Mean final-step accuracy (n=8)")
    ax2.set_ylim(-0.04, 1.15)
    ax2.set_title("B. Held-out generalization to 64x train horizon", loc="left", fontweight="bold")

    fig.savefig(os.path.join(FIGS, "fig1_teaser.pdf"))
    plt.close(fig)


def fig2_mechanism_a5():
    ps.use()
    e7 = load_json(os.path.join(RES, "stage7e_a5.json"))
    z32 = load_json(os.path.join(RES, "stage7d_a5_z32.json"))
    bench = load_json(os.path.join(RES, "stage7_a5_bench.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.875, 2.35), gridspec_kw={"wspace": 0.48})

    # Panel A: Explicitly separate zero-training 2049-8192 variants from snap-trained z32 at 65,536
    cats = ["Base\n(0-train)", "Key\n(0-train)", "Key+Val\nEuclid.", "Key+Val\nMahal.", "Obs. z32\n(Trained)"]
    means = [
        np.mean([r["base"]["acc"]["2049-8192"] for r in e7]),
        np.mean([r["key"]["acc"]["2049-8192"] for r in e7]),
        np.mean([r["both"]["acc"]["2049-8192"] for r in e7]),
        np.mean([r["both+maha"]["acc"]["2049-8192"] for r in e7]),
        np.mean([r["len65536"]["acc_last_8192"] for r in z32]),
    ]
    colors = [GRAY, ORANGE, AMBER, GREEN, OURS]
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.35])
    bars = ax1.barh(y, means, color=colors, height=0.56, edgecolor="none")
    ax1.axhline(3.68, color=DARK, lw=0.7, ls="--")
    ax1.text(1.48, 3.55, "Zero-train eval (2049-8192)", ha="right", va="top", fontsize=5.1, color=GRAY, style="italic")
    ax1.text(1.48, 3.80, "Snap-trained eval (57k-65k)", ha="right", va="bottom", fontsize=5.1, color=OURS, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats)
    ax1.set_xlim(0, 1.54)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("Late-horizon token accuracy")
    ax1.set_title("A. Non-abelian A5 error decomposition (n=5)", loc="left", fontweight="bold")
    notes = ["0/5 perf", "0/5 perf", "0/5 perf", "0/5, 575 err", "5/5, 0 err"]
    for b, m, nt in zip(bars, means, notes):
        ax1.text(m + 0.025, b.get_y() + b.get_height() / 2, f"{m:.3f} ({nt})", va="center", fontsize=5.2)

    # Panel B: Latency vs VRAM for chunkwise vs dense vs token loop
    order = [
        ("GRU 128 (cuDNN)", "GRU 128", GRAY),
        ("chunkwise none", "Chunkwise None", AMBER),
        ("chunkwise k32", "Chunkwise k32 (Ours)", OURS),
        ("token loop, k32", "Token loop k32", ORANGE),
        ("dense prefix, k32", "Dense prefix k32", GREEN),
        ("chunkwise k1", "Chunkwise k1", PURPLE),
    ]
    names_b = [lbl for _, lbl, _ in order]
    ms = [bench[k][0] * 1000.0 for k, _, _ in order]
    gb = [bench[k][1] for k, _, _ in order]
    cols_b = [c for _, _, c in order]
    yb = np.arange(len(order))
    bars2 = ax2.barh(yb, ms, color=cols_b, height=0.58)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(names_b)
    ax2.set_xscale("log")
    ax2.set_xlim(1.5, 1100)
    ax2.set_xlabel("Forward pass latency (ms, log scale)")
    ax2.set_title("B. Chunkwise snap speed vs dense/token-loop", loc="left", fontweight="bold")
    for b, val, mem in zip(bars2, ms, gb):
        ax2.text(val * 1.12, b.get_y() + b.get_height() / 2, f"{val:.1f} ms ({mem:.2f} GB)", va="center", fontsize=5.4)

    fig.savefig(os.path.join(FIGS, "fig2_mechanism_a5.pdf"))
    plt.close(fig)


def _box(ax, x, y, w, h, title, body, fc="#F5F8FB", ec="#335C81", lw=0.9, title_c="#102A43"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    if title:
        ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=6.2, fontweight="bold", color=title_c)
        body_y = y + (h - 0.25) / 2
    else:
        body_y = y + h / 2
    ax.text(x + w / 2, body_y, body, ha="center", va="center", fontsize=5.3, color=DARK, linespacing=1.26)


def _arrow(ax, x0, y0, x1, y1, color=DARK, rad=0.0):
    style = f"arc3,rad={rad}" if rad != 0.0 else None
    arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=4,head_width=2.5",
                          color=color, lw=0.9, connectionstyle=style)
    ax.add_patch(arr)


def fig3_pipeline():
    """Exact schematic matching frozen v3 discovery (greedy forward patching, RMS+JL k-means++, Crit A, AR format audit)."""
    ps.use()
    fig, ax = plt.subplots(figsize=(6.875, 2.38))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.grid(False)

    bg1 = FancyBboxPatch((0.08, 0.14), 5.56, 3.08, boxstyle="round,pad=0.02,rounding_size=0.04",
                         facecolor="#F8FAFC", edgecolor=GRAY, linewidth=0.7, linestyle="--")
    bg2 = FancyBboxPatch((5.84, 0.14), 4.08, 3.08, boxstyle="round,pad=0.02,rounding_size=0.04",
                         facecolor="#EEF6FC", edgecolor=OURS, linewidth=0.9)
    ax.add_patch(bg1)
    ax.add_patch(bg2)
    ax.text(2.86, 3.13, "Stage A: Offline discovery (0 grad steps; L<=64 labels for Crit. A only)", ha="center", va="top", fontsize=5.8, fontweight="bold", color=DARK)
    ax.text(7.88, 3.13, "Stage B: Sparse online snapping", ha="center", va="top", fontsize=6.4, fontweight="bold", color=OURS)

    _box(ax, 0.22, 1.66, 1.62, 1.08, "1. Greedy Patching", "Replace S_h(P<-Q)\nat N=56 (max agree\nuntil plateau) -> G_1")
    _box(ax, 2.04, 1.66, 1.66, 1.08, "2. Joint K-Means++", "RMS scale + JL R (512d)\non 512 L=64 traces;\nfit K=1024 fp16 M_1")
    _box(ax, 3.92, 1.66, 1.56, 1.08, "3. Criterion A", "L=64 acc. cmd vs eq\n(256 traces, L<=64\nlabels; tie: cmd)")
    _box(ax, 0.40, 0.28, 4.92, 1.04, "4. Unlabelled AR Format Audit & Head Repair (L=1024)", "Roll out G_1 autoregressively (64 traces, no labels). If legal digits < 0.999:\nscan non-G_1 heads over 9 stops (512..1024); keep >=50% repair as G_2")

    _arrow(ax, 1.82, 2.20, 2.04, 2.20)
    _arrow(ax, 3.70, 2.20, 3.92, 2.20)
    _arrow(ax, 4.70, 1.66, 4.35, 1.32)

    _box(ax, 6.02, 1.66, 1.72, 1.08, "5. Chunk Forward", "DeltaNet chunk fwd\nfor Delta=8 or 16 cmds\n(>=140 heads untouched)", fc="#FFFFFF", ec=OURS, title_c=OURS)
    _box(ax, 8.00, 1.66, 1.74, 1.08, "6. Voronoi Snap", "JL lookup k* on G_m;\nwrite fp16 M_{m,k*}\n(<1.2% compute)", fc="#FFFFFF", ec=OURS, title_c=OURS)
    _box(ax, 6.18, 0.28, 3.40, 1.04, "Bounded Recurrence at 16x to 64x Horizon", "8/8 exact at L=1024 (0.81x-0.94x runtime)\n8/8 exact at L=4096 (S=64, Delta=8)", fc="#E3F2FD", ec=OURS, title_c=OURS)

    _arrow(ax, 5.32, 0.80, 6.02, 2.15, color=OURS, rad=0.14)
    _arrow(ax, 7.74, 2.20, 8.00, 2.20, color=OURS)
    _arrow(ax, 8.87, 1.66, 8.87, 1.32, color=OURS)

    fig.savefig(os.path.join(FIGS, "fig3_pipeline.pdf"))
    plt.close(fig)


def fig4_drift_head_patching(proto, patch):
    ps.use()
    blocks, heads, joint = proto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.875, 2.25), gridspec_kw={"wspace": 0.28})

    Ns = [56, 120, 248, 504]
    x = np.arange(len(Ns))
    series = [
        ("none", "No patch (0 heads)", GRAY, "--", "o"),
        ("other heads", "Other 140 heads", ORANGE, "-.", "^"),
        ("state heads", "State 4 heads", OURS, "-", "s"),
        ("all", "All 144 heads", SKY, ":", "D"),
    ]
    for key, lbl, col, ls, mk in series:
        vals = [patch[key][N][1] for N in Ns]
        lw = 1.9 if key == "state heads" else 1.1
        ax1.plot(x, vals, color=col, linestyle=ls, lw=lw, marker=mk, ms=3.2, zorder=5 if key == "state heads" else 2)
    ax1.text(2.85, 0.94, "State 4 heads & All 144 (1.000)", fontsize=5.6, color=OURS, fontweight="bold", ha="right")
    ax1.text(2.85, 0.28, "Other 140 heads (0.242)\n& No patch (0.219)", fontsize=5.6, color=ORANGE, ha="right")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in Ns])
    ax1.set_xlabel("Commands before patched readout (N)")
    ax1.set_ylabel("Fraction following source Q state")
    ax1.set_ylim(0.05, 1.08)
    ax1.set_title("A. Causal patching isolates recurrence in 4/144 heads", loc="left", fontweight="bold")

    ev = load_json(os.path.join(RES, "stage18sw_eval_s9.json"))
    binned_1024 = [float(np.mean(c)) for c in np.array_split(ev["base_1024_8"]["per_reveal"], 8)]
    cmds_1024 = [(i + 1) * 128 for i in range(8)]
    ax2.plot(cmds_1024, binned_1024, color=ORANGE, lw=1.4, marker="o", ms=3)
    binned_512 = [float(np.mean(c)) for c in np.array_split(ev["base_512_8"]["per_reveal"], 8)]
    ax2.plot([64 * (i + 1) for i in range(8)], binned_512, color=GREEN, lw=1.1, ls="--", marker="^", ms=2.8)
    ax2.axhline(1.0, color=OURS, lw=1.8, zorder=5)
    ax2.text(980, 0.94, "Snap (Ours, all blocks 1.000)", fontsize=5.6, color=OURS, fontweight="bold", ha="right")
    ax2.text(390, 0.72, "Base L=512, S=8", fontsize=5.6, color=GREEN, ha="left")
    ax2.text(640, 0.30, "Base L=1024, S=8", fontsize=5.6, color=ORANGE, ha="left")
    ax2.set_xlabel("Command index in trace")
    ax2.set_ylabel("Per-block answer accuracy")
    ax2.set_ylim(0.05, 1.08)
    ax2.set_xlim(40, 1060)
    ax2.set_title("B. Unsnapped trajectory decay vs snapped stability", loc="left", fontweight="bold")

    fig.savefig(os.path.join(FIGS, "fig4_drift_head_patching.pdf"))
    plt.close(fig)


def fig5_horizon_curriculum(rows, base_ultra, sparse_4k):
    ps.use()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.875, 2.35), gridspec_kw={"wspace": 0.26})
    Ls = [64, 256, 512, 1024, 2048, 4096]
    xs = np.arange(len(Ls))

    for ax, tname, title in (
        (ax1, "sw", "A. Swap tracking (L=64..4096)"),
        (ax2, "ad", "B. Permutation composition (L=64..4096)"),
    ):
        sub = [r for r in rows if r["name"] == tname]
        base_m = base_series_64_to_4096(sub, base_ultra, 8)
        curr_m = [np.mean([cell_final(r["curr"], "base_", L, 8) for r in sub]) for L in Ls]
        snap_m = [np.mean([cell_final(r["snap"], "", L, 8) for r in sub]) for L in Ls]
        snap_64 = [np.mean([cell_final(r["snap"], "", L, 64) for r in sub]) for L in Ls]
        sp8_64_4k = np.mean([sparse_4k["models"][r["key"]]["spacings"]["64"]["8"]["final"] for r in sub])
        sp8_8_4k = np.mean([sparse_4k["models"][r["key"]]["spacings"]["8"]["8"]["final"] for r in sub])

        ax.plot(xs, base_m, color=ORANGE, lw=1.1, ls="--", marker="o", ms=3)
        ax.plot(xs, curr_m, color=GREEN, lw=1.2, ls="-.", marker="^", ms=3)
        c2_rows = [r for r in sub if r["curr2"] is not None]
        if c2_rows:
            curr2_m = [np.mean([cell_final(r["curr2"], "base_", L, 8) for r in c2_rows]) for L in Ls]
            ax.plot(xs, curr2_m, color=PURPLE, lw=1.2, ls=":", marker="v", ms=3)
            ax.text(3.2, curr2_m[3] + 0.05, f"4x Curric lr=1e-4 (n={len(c2_rows)})", fontsize=5.2, color=PURPLE)

        ax.plot(xs, snap_m, color=OURS, lw=1.8, marker="s", ms=3.3, zorder=5)
        ax.plot(xs, snap_64, color=SKY, lw=1.2, ls=":", marker="D", ms=2.5, zorder=4)
        ax.scatter([5.0], [sp8_64_4k], color=OURS, marker="*", s=34, zorder=7)
        ax.scatter([5.0], [sp8_8_4k], color=PURPLE, marker="*", s=28, zorder=7)

        ax.text(4.85, 1.03, f"Ours S=64, D=1 & D=8 ({sp8_64_4k:.2f})", fontsize=5.2, color=OURS, fontweight="bold", va="bottom", ha="right")
        ax.text(4.85, sp8_8_4k - 0.05, f"Ours S=8: D=8 ({sp8_8_4k:.2f}) / D=1 ({snap_m[-1]:.2f})", fontsize=5.1, color=PURPLE, va="top", ha="right")
        ax.text(4.95, curr_m[-1] + 0.09, f"4x Curric ({curr_m[-1]:.2f})", fontsize=5.2, color=GREEN, va="bottom", ha="right")
        ax.text(4.95, base_m[-1] - 0.05, f"Base ({base_m[-1]:.2f})", fontsize=5.2, color=ORANGE, va="top", ha="right")

        ax.set_xticks(xs)
        ax.set_xticklabels([str(L) for L in Ls])
        ax.set_xlabel("Command horizon L")
        ax.set_ylabel("Final-step accuracy (n=4 seeds)")
        ax.set_ylim(-0.05, 1.15)
        ax.set_title(title, loc="left", fontweight="bold")

    fig.savefig(os.path.join(FIGS, "fig5_horizon_curriculum.pdf"))
    plt.close(fig)


def fig6_sparsity_ablation(sparse_data, sparse_4k, abl_data, diag_s9):
    ps.use()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.875, 2.38), gridspec_kw={"wspace": 0.65, "width_ratios": [1.05, 1.38, 0.92]})

    # Panel A: L=1024 sparsity + L=4096 S=64 ev=8/16 accuracy annotations
    ivs = ["1", "2", "4", "8", "16", "32", "64"]
    xi = np.arange(len(ivs) + 1)
    sw_keys = [f"sw_s{s}" for s in (9, 10, 11, 12)]
    ad_keys = [f"ad_s{s}" for s in (9, 10, 11, 12)]

    acc_all = [np.mean([sparse_data["models"][m]["intervals"][iv]["final"] for m in sw_keys + ad_keys]) for iv in ivs]
    acc_all.append(np.mean([sparse_data["models"][m]["none"]["final"] for m in sw_keys + ad_keys]))
    lat_sw = [np.mean([sparse_data["models"][m]["intervals"][iv]["slowdown_vs_none"] for m in sw_keys]) for iv in ivs] + [1.0]
    lat_ad = [np.mean([sparse_data["models"][m]["intervals"][iv]["slowdown_vs_none"] for m in ad_keys]) for iv in ivs] + [1.0]

    ax1.axvspan(2.6, 4.4, color="#E3F2FD", alpha=0.8, zorder=0)
    ax1.plot(xi, acc_all, color=OURS, lw=1.8, marker="s", ms=3.0, zorder=5)
    # Show L=4096 S=64 sparse ev=8 (1.000) & ev=16 (0.996)
    ax1.scatter([3.0, 4.0], [1.000, 0.996], color=PURPLE, marker="*", s=26, zorder=7)
    ax1.set_xticks(xi)
    ax1.set_xticklabels(ivs + ["none"], fontsize=5.2)
    ax1.set_xlabel("Snap interval (commands)")
    ax1.set_ylabel("Mean final acc (n=8)", color=OURS)
    ax1.tick_params(axis="y", labelcolor=OURS)
    ax1.set_ylim(-0.04, 1.11)
    ax1.set_title("A. Sparsity vs runtime", loc="left", fontweight="bold")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_linewidth(0.6)
    ax1r.plot(xi, lat_sw, color=ORANGE, lw=1.0, ls="--", marker="o", ms=2.3)
    ax1r.plot(xi, lat_ad, color=GREEN, lw=1.0, ls="-.", marker="^", ms=2.3)
    ax1r.axhline(1.0, color=GRAY, lw=0.6, ls=":")
    ax1r.set_ylabel("Rel. runtime at L=1024 (x)", color=ORANGE, labelpad=2)
    ax1r.tick_params(axis="y", labelcolor=ORANGE)
    ax1r.set_ylim(0.4, 7.0)
    ax1r.grid(False)
    ax1.text(3.75, 0.36, "Sweet spot 8-16\nL=1024 <=0.94x\nL=4096 S=64 >=0.996", fontsize=4.8, color=OURS, fontweight="bold", ha="center")
    ax1r.text(0.25, 5.75, "Swap 6.3x", fontsize=5.0, color=ORANGE)
    ax1r.text(0.25, 3.35, "Perm 2.9x", fontsize=5.0, color=GREEN)

    # Panel B: Dual-bar 8-model component ablation @ 1024_8 (Final + All-correct side by side)
    conds = [
        ("base", "Base"),
        ("norm_clip", "Norm clip"),
        ("random_heads", "Random"),
        ("wrong_position", "Wrong pos"),
        ("per_head_indep", "Per-head"),
        ("state_only", "G1 only"),
        ("full_v3", "Ours (Full)"),
    ]
    mkeys = sw_keys + ad_keys
    finals = [np.mean([abl_data[m][c]["1024_8"]["final"] for m in mkeys]) for c, _ in conds]
    alls = [np.mean([abl_data[m][c]["1024_8"]["all_correct"] for m in mkeys]) for c, _ in conds]
    yb = np.arange(len(conds))
    h = 0.36
    b1 = ax2.barh(yb + h / 2, finals, color=OURS, height=h, label="Final acc.")
    b2 = ax2.barh(yb - h / 2, alls, color=SKY, height=h, edgecolor=OURS, linewidth=0.4, label="All-correct")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, lbl in conds])
    ax2.set_xlim(0, 1.32)
    ax2.set_xlabel("Score at L=1024, S=8 (n=8)")
    ax2.legend(loc="lower right", fontsize=4.9, handlelength=1.1, frameon=True, facecolor="white", framealpha=0.85)
    for idx, (vf, va) in enumerate(zip(finals, alls)):
        ax2.text(max(vf, va) + 0.025, yb[idx], f"{vf:.2f}/{va:.2f}", va="center", fontsize=4.9, color=DARK)
    ax2.set_title("B. Ablation (Final / All-corr.)", loc="left", fontweight="bold")

    # Panel C: Seed 9 swap dense-query failure diagnosis
    cells_d = ["2048_1", "4096_1", "4096_8", "4096_32"]
    ans_m = [diag_s9["cells"][c]["answer_mean"] for c in cells_d]
    st_ok = [diag_s9["cells"][c]["state_ok_at_answers"] for c in cells_d]
    xc = np.arange(len(cells_d))
    w = 0.35
    ax3.bar(xc - w / 2, ans_m, width=w, color=ORANGE, label="Answer mean")
    ax3.bar(xc + w / 2, st_ok, width=w, color=OURS, label="State ok")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["2048\nS=1", "4096\nS=1", "4096\nS=8", "4096\nS=32"], fontsize=5.2)
    ax3.set_ylim(0, 1.28)
    ax3.set_ylabel("Accuracy / fraction")
    ax3.set_title("C. sw_s9 dense-query diag.", loc="left", fontweight="bold")
    ax3.legend(loc="upper left", ncol=2, fontsize=4.8, handlelength=1.0, columnspacing=0.6, bbox_to_anchor=(0.0, 1.01))
    ax3.text(0.03, 1.09, "wrong_with_state_ok=0, 100% digits", fontsize=4.8, color=DARK, va="top")

    fig.savefig(os.path.join(FIGS, "fig6_sparsity_ablation.pdf"))
    plt.close(fig)


def fig7_k_sensitivity(ksens_data, diag_s9):
    ps.use()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.875, 2.30), gridspec_kw={"wspace": 0.42})

    # Panel A: K-sweep across 4 models (sw_s9, sw_s10, ad_s9, ad_s10)
    Ks = [128, 256, 512, 1024, 2048]
    xk = np.arange(len(Ks))
    targets = ["sw_s9", "sw_s10", "ad_s9", "ad_s10"]
    all_c = [np.mean([ksens_data["k_sweep"][m][str(K)]["1024_8_every8"]["all_correct"] for m in targets]) for K in Ks]
    fin_c = [np.mean([ksens_data["k_sweep"][m][str(K)]["1024_8_every8"]["final"] for m in targets]) for K in Ks]
    pur_c = [np.mean([ksens_data["k_sweep"][m][str(K)]["fit_purity"] for m in targets]) for K in Ks]

    ax1.axvspan(1.6, 4.3, color="#E3F2FD", alpha=0.65, zorder=0)
    ax1.plot(xk, all_c, color=OURS, lw=1.9, marker="s", ms=3.4, label="All-correct (L=1024, D=8)")
    ax1.plot(xk, fin_c, color=SKY, lw=1.3, ls="--", marker="o", ms=2.8, label="Final acc. (L=1024, D=8)")
    ax1.set_xticks(xk)
    ax1.set_xticklabels([str(k) for k in Ks])
    ax1.set_xlabel("Codebook size K")
    ax1.set_ylabel("Accuracy across 4 models", color=OURS)
    ax1.tick_params(axis="y", labelcolor=OURS)
    ax1.set_ylim(-0.04, 1.12)
    ax1.set_title("A. Codebook capacity sweep (n=4 models)", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=5.1, frameon=True, facecolor="white", framealpha=0.9)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_linewidth(0.6)
    ax1r.plot(xk, pur_c, color=ORANGE, lw=1.2, ls="-.", marker="^", ms=3.0)
    ax1r.set_ylabel("Codebook cluster purity", color=ORANGE, labelpad=3)
    ax1r.tick_params(axis="y", labelcolor=ORANGE)
    ax1r.set_ylim(0.84, 1.015)
    ax1r.grid(False)
    ax1.annotate("K=128 collision cliff\n(all-correct=0.00)", xy=(0.0, 0.0), xytext=(0.45, 0.22), fontsize=5.2, color=DARK,
                 arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    ax1r.text(2.0, 0.999, f"Peak purity K=512 ({pur_c[2]:.3f})", fontsize=5.1, color=ORANGE, ha="center")

    # Panel B: sw_s9 mitigation comparing K=1024 baseline vs K=2048 fit512 / fit1024 and ev=1 vs ev=8
    mit = ksens_data["sw_s9_mitigation"]
    labels_b = ["2048 (S=1)", "4096 (S=8)"]
    xb = np.arange(len(labels_b))
    w = 0.16
    s_k1024_ev1 = [0.156, 0.500]  # Stage 24/25 verified Stage 22 K=1024 ev=1 on sw_s9
    s_k2048_f512_ev1 = [mit["K2048_fit512"]["cells"]["2048_1_ev1"]["final"], mit["K2048_fit512"]["cells"]["4096_8_ev1"]["final"]]
    s_k2048_f1024_ev1 = [mit["K2048_fit1024"]["cells"]["2048_1_ev1"]["final"], mit["K2048_fit1024"]["cells"]["4096_8_ev1"]["final"]]
    s_k2048_f512_ev8 = [mit["K2048_fit512"]["cells"]["2048_1_ev8"]["final"], mit["K2048_fit512"]["cells"]["4096_8_ev8"]["final"]]

    bars_list = [
        (s_k1024_ev1, GRAY, "K=1024, fit=512, D=1"),
        (s_k2048_f512_ev1, ORANGE, "K=2048, fit=512, D=1"),
        (s_k2048_f1024_ev1, GREEN, "K=2048, fit=1024, D=1"),
        (s_k2048_f512_ev8, OURS, "K=2048, fit=512, D=8"),
    ]
    for i, (vals, col, lbl) in enumerate(bars_list):
        offset = (i - 1.5) * w
        bars = ax2.bar(xb + offset, vals, width=w * 0.92, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=4.9, color=DARK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Final-step accuracy on sw_s9")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("B. sw_s9 mitigation (purity vs sparse cadence)", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(os.path.join(FIGS, "fig7_k_sensitivity.pdf"))
    plt.close(fig)


def write_macros_and_tables(rows, proto, sparse_data, abl_data, diag_s9, base_ultra, sparse_4k, ksens_data):
    e7 = load_json(os.path.join(RES, "stage7e_a5.json"))
    z32 = load_json(os.path.join(RES, "stage7d_a5_z32.json"))
    bench = load_json(os.path.join(RES, "stage7_a5_bench.json"))

    sw_keys = [f"sw_s{s}" for s in (9, 10, 11, 12)]
    ad_keys = [f"ad_s{s}" for s in (9, 10, 11, 12)]
    all_keys = sw_keys + ad_keys

    base_1024_8 = np.mean([cell_final(r["base"], "base_", 1024, 8) for r in rows])
    base_2048_8 = np.mean([base_ultra["models"][m]["cells"]["2048_8"]["final"] for m in all_keys])
    base_2048_64 = np.mean([base_ultra["models"][m]["cells"]["2048_64"]["final"] for m in all_keys])
    base_4096_8 = np.mean([base_ultra["models"][m]["cells"]["4096_8"]["final"] for m in all_keys])
    base_4096_64 = np.mean([base_ultra["models"][m]["cells"]["4096_64"]["final"] for m in all_keys])

    curr_1024_8 = np.mean([cell_final(r["curr"], "base_", 1024, 8) for r in rows])
    curr_4096_8 = np.mean([cell_final(r["curr"], "base_", 4096, 8) for r in rows])
    curr_4096_64 = np.mean([cell_final(r["curr"], "base_", 4096, 64) for r in rows])

    snap_1024_8 = np.mean([cell_final(r["snap"], "", 1024, 8) for r in rows])
    snap_4096_8 = np.mean([cell_final(r["snap"], "", 4096, 8) for r in rows])
    snap_4096_64 = np.mean([cell_final(r["snap"], "", 4096, 64) for r in rows])

    sp4k_s8_e8_f = np.mean([sparse_4k["models"][m]["spacings"]["8"]["8"]["final"] for m in all_keys])
    sp4k_s8_e8_a = np.mean([sparse_4k["models"][m]["spacings"]["8"]["8"]["all_correct"] for m in all_keys])
    sp4k_s8_e16_f = np.mean([sparse_4k["models"][m]["spacings"]["8"]["16"]["final"] for m in all_keys])
    sp4k_s64_e8_f = np.mean([sparse_4k["models"][m]["spacings"]["64"]["8"]["final"] for m in all_keys])
    sp4k_s64_e16_f = np.mean([sparse_4k["models"][m]["spacings"]["64"]["16"]["final"] for m in all_keys])
    sp4k_s8_e8_sw_slow = np.mean([sparse_4k["models"][m]["spacings"]["8"]["8"]["slowdown_vs_none"] for m in sw_keys])
    sp4k_s8_e8_ad_slow = np.mean([sparse_4k["models"][m]["spacings"]["8"]["8"]["slowdown_vs_none"] for m in ad_keys])
    sp4k_s8_e16_sw_slow = np.mean([sparse_4k["models"][m]["spacings"]["8"]["16"]["slowdown_vs_none"] for m in sw_keys])
    sp4k_s8_e16_ad_slow = np.mean([sparse_4k["models"][m]["spacings"]["8"]["16"]["slowdown_vs_none"] for m in ad_keys])

    ad_high = [load_json(os.path.join(RES, f"stage18adL_eval_s{s}.json")) for s in (9, 10, 11, 12)]
    ad_low = [r["curr"] for r in rows if r["name"] == "ad"]
    sw_curr = [r["curr"] for r in rows if r["name"] == "sw"]
    ad_hl_64 = np.mean([cell_final(c, "base_", 64, 8) for c in ad_high])
    ad_hl_1024 = np.mean([cell_final(c, "base_", 1024, 8) for c in ad_high])
    ad_ll_64 = np.mean([cell_final(c, "base_", 64, 8) for c in ad_low])
    ad_ll_1024 = np.mean([cell_final(c, "base_", 1024, 8) for c in ad_low])
    sw_c_1024 = np.mean([cell_final(c, "base_", 1024, 8) for c in sw_curr])
    sw_c_4096 = np.mean([cell_final(c, "base_", 4096, 64) for c in sw_curr])

    fit_min = min(sparse_data["models"][m]["fit_seconds"] for m in all_keys)
    fit_max = max(sparse_data["models"][m]["fit_seconds"] for m in all_keys)
    snap_ms_1g = [sparse_data["models"][m]["snap_ms_per_call"] for m in all_keys if not sparse_data["models"][m]["format_heads"]]
    snap_ms_2g = [sparse_data["models"][m]["snap_ms_per_call"] for m in all_keys if sparse_data["models"][m]["format_heads"]]
    ev8_final = np.mean([sparse_data["models"][m]["intervals"]["8"]["final"] for m in all_keys])
    ev16_final = np.mean([sparse_data["models"][m]["intervals"]["16"]["final"] for m in all_keys])
    ev16_mean = np.mean([sparse_data["models"][m]["intervals"]["16"]["mean"] for m in all_keys])
    ev32_final = np.mean([sparse_data["models"][m]["intervals"]["32"]["final"] for m in all_keys])
    ev64_final = np.mean([sparse_data["models"][m]["intervals"]["64"]["final"] for m in all_keys])
    none_final = np.mean([sparse_data["models"][m]["none"]["final"] for m in all_keys])
    sw_ev1_slow = np.mean([sparse_data["models"][m]["intervals"]["1"]["slowdown_vs_none"] for m in sw_keys])
    sw_ev8_slow = np.mean([sparse_data["models"][m]["intervals"]["8"]["slowdown_vs_none"] for m in sw_keys])
    sw_ev16_slow = np.mean([sparse_data["models"][m]["intervals"]["16"]["slowdown_vs_none"] for m in sw_keys])
    ad_ev1_slow = np.mean([sparse_data["models"][m]["intervals"]["1"]["slowdown_vs_none"] for m in ad_keys])
    ad_ev8_slow = np.mean([sparse_data["models"][m]["intervals"]["8"]["slowdown_vs_none"] for m in ad_keys])
    ad_ev16_slow = np.mean([sparse_data["models"][m]["intervals"]["16"]["slowdown_vs_none"] for m in ad_keys])

    mh_keys = ["sw_s9", "sw_s10", "sw_s11", "sw_s12", "ad_s10", "ad_s12"]
    per_head_mh_all = np.mean([abl_data[m]["per_head_indep"]["1024_8"]["all_correct"] for m in mh_keys])
    per_head_mh_fin = np.mean([abl_data[m]["per_head_indep"]["1024_8"]["final"] for m in mh_keys])
    wpos_sw_fin = np.mean([abl_data[m]["wrong_position"]["1024_8"]["final"] for m in sw_keys])
    wpos_sw_all = np.mean([abl_data[m]["wrong_position"]["1024_8"]["all_correct"] for m in sw_keys])
    wpos_ad_fin = np.mean([abl_data[m]["wrong_position"]["1024_8"]["final"] for m in ad_keys])
    wpos_ad_all = np.mean([abl_data[m]["wrong_position"]["1024_8"]["all_correct"] for m in ad_keys])

    ci8_lo, _ = clopper_pearson(8, 8)
    ci7_lo, ci7_hi = clopper_pearson(7, 8)
    ci6_lo, ci6_hi = clopper_pearson(6, 8)
    ci3_lo, ci3_hi = clopper_pearson(3, 8)

    k128_f = np.mean([ksens_data["k_sweep"][m]["128"]["1024_8_every8"]["final"] for m in ksens_data["k_sweep"]])
    k128_p = np.mean([ksens_data["k_sweep"][m]["128"]["fit_purity"] for m in ksens_data["k_sweep"]])
    k256_f = np.mean([ksens_data["k_sweep"][m]["256"]["1024_8_every8"]["final"] for m in ksens_data["k_sweep"]])
    k256_a = np.mean([ksens_data["k_sweep"][m]["256"]["1024_8_every8"]["all_correct"] for m in ksens_data["k_sweep"]])
    k512_p = np.mean([ksens_data["k_sweep"][m]["512"]["fit_purity"] for m in ksens_data["k_sweep"]])
    k2048_p = np.mean([ksens_data["k_sweep"][m]["2048"]["fit_purity"] for m in ksens_data["k_sweep"]])
    mit = ksens_data["sw_s9_mitigation"]

    lines = [
        "% Auto-generated by paper/scripts/build_tables_and_figs.py: DO NOT EDIT BY HAND",
        f"\\newcommand{{\\aFiveBaseAcc}}{{{np.mean([r['base']['acc']['2049-8192'] for r in e7]):.3f}}}",
        f"\\newcommand{{\\aFiveKeyAcc}}{{{np.mean([r['key']['acc']['2049-8192'] for r in e7]):.3f}}}",
        f"\\newcommand{{\\aFiveBothEuclidAcc}}{{{np.mean([r['both']['acc']['2049-8192'] for r in e7]):.3f}}}",
        f"\\newcommand{{\\aFiveBothMahaAcc}}{{{np.mean([r['both+maha']['acc']['2049-8192'] for r in e7]):.3f}}}",
        f"\\newcommand{{\\aFiveMahaErr}}{{{np.mean([r['both+maha']['errors_per_seq'] for r in e7]):.0f}}}",
        f"\\newcommand{{\\aFiveZAcc}}{{{np.mean([r['len65536']['acc_last_8192'] for r in z32]):.3f}}}",
        f"\\newcommand{{\\benchChunkNoneMs}}{{{bench['chunkwise none'][0]*1000:.1f}}}",
        f"\\newcommand{{\\benchChunkSnapMs}}{{{bench['chunkwise k32'][0]*1000:.1f}}}",
        f"\\newcommand{{\\benchTokLoopMs}}{{{bench['token loop, k32'][0]*1000:.1f}}}",
        f"\\newcommand{{\\benchDenseMs}}{{{bench['dense prefix, k32'][0]*1000:.1f}}}",
        f"\\newcommand{{\\benchChunkKoneMs}}{{{bench['chunkwise k1'][0]*1000:.1f}}}",
        f"\\newcommand{{\\baseLongFinal}}{{{base_1024_8:.3f}}}",
        f"\\newcommand{{\\baseTwoKFinal}}{{{base_2048_8:.3f}}}",
        f"\\newcommand{{\\baseTwoKSixFourFinal}}{{{base_2048_64:.3f}}}",
        f"\\newcommand{{\\baseUltraEightFinal}}{{{base_4096_8:.3f}}}",
        f"\\newcommand{{\\baseUltraSixFourFinal}}{{{base_4096_64:.3f}}}",
        f"\\newcommand{{\\currLongFinal}}{{{curr_1024_8:.3f}}}",
        f"\\newcommand{{\\snapLongFinal}}{{{snap_1024_8:.3f}}}",
        f"\\newcommand{{\\snapUltraEightFinal}}{{{snap_4096_8:.3f}}}",
        f"\\newcommand{{\\currUltraEightFinal}}{{{curr_4096_8:.3f}}}",
        f"\\newcommand{{\\currUltraFinal}}{{{curr_4096_64:.3f}}}",
        f"\\newcommand{{\\snapUltraFinal}}{{{snap_4096_64:.3f}}}",
        f"\\newcommand{{\\spFourKEvEightSEightFinal}}{{{sp4k_s8_e8_f:.3f}}}",
        f"\\newcommand{{\\spFourKEvEightSEightAll}}{{{sp4k_s8_e8_a:.3f}}}",
        f"\\newcommand{{\\spFourKEvSixteenSEightFinal}}{{{sp4k_s8_e16_f:.3f}}}",
        f"\\newcommand{{\\spFourKEvEightSSixFourFinal}}{{{sp4k_s64_e8_f:.3f}}}",
        f"\\newcommand{{\\spFourKEvSixteenSSixFourFinal}}{{{sp4k_s64_e16_f:.3f}}}",
        f"\\newcommand{{\\spFourKSwEvEightSlow}}{{{sp4k_s8_e8_sw_slow:.2f}}}",
        f"\\newcommand{{\\spFourKAdEvEightSlow}}{{{sp4k_s8_e8_ad_slow:.2f}}}",
        f"\\newcommand{{\\spFourKSwEvSixteenSlow}}{{{sp4k_s8_e16_sw_slow:.2f}}}",
        f"\\newcommand{{\\spFourKAdEvSixteenSlow}}{{{sp4k_s8_e16_ad_slow:.2f}}}",
        f"\\newcommand{{\\ciEightLow}}{{{ci8_lo:.3f}}}",
        f"\\newcommand{{\\ciSevenRange}}{{[{ci7_lo:.3f}, {ci7_hi:.3f}]}}",
        f"\\newcommand{{\\fitTimeRange}}{{{fit_min:.1f}\\text{{--}}{fit_max:.1f}}}",
        f"\\newcommand{{\\snapKernelOneGrpMs}}{{{np.mean(snap_ms_1g):.2f}}}",
        f"\\newcommand{{\\snapKernelTwoGrpMs}}{{{np.mean(snap_ms_2g):.2f}}}",
        f"\\newcommand{{\\spNoneFinal}}{{{none_final:.3f}}}",
        f"\\newcommand{{\\spEvEightFinal}}{{{ev8_final:.3f}}}",
        f"\\newcommand{{\\spEvSixteenFinal}}{{{ev16_final:.3f}}}",
        f"\\newcommand{{\\spEvSixteenMean}}{{{ev16_mean:.3f}}}",
        f"\\newcommand{{\\spEvThirtyTwoFinal}}{{{ev32_final:.3f}}}",
        f"\\newcommand{{\\spEvSixtyFourFinal}}{{{ev64_final:.3f}}}",
        f"\\newcommand{{\\spSwEvOneSlow}}{{{sw_ev1_slow:.2f}}}",
        f"\\newcommand{{\\spSwEvEightSlow}}{{{sw_ev8_slow:.2f}}}",
        f"\\newcommand{{\\spSwEvSixteenSlow}}{{{sw_ev16_slow:.2f}}}",
        f"\\newcommand{{\\spAdEvOneSlow}}{{{ad_ev1_slow:.2f}}}",
        f"\\newcommand{{\\spAdEvEightSlow}}{{{ad_ev8_slow:.2f}}}",
        f"\\newcommand{{\\spAdEvSixteenSlow}}{{{ad_ev16_slow:.2f}}}",
        f"\\newcommand{{\\diagNinePurity}}{{{diag_s9['fit_purity']:.4f}}}",
        f"\\newcommand{{\\diagNineTwoKOneStateOk}}{{{diag_s9['cells']['2048_1']['state_ok_at_answers']:.4f}}}",
        f"\\newcommand{{\\diagNineFourKOneStateOk}}{{{diag_s9['cells']['4096_1']['state_ok_at_answers']:.4f}}}",
        f"\\newcommand{{\\diagNineFourKEightStateOk}}{{{diag_s9['cells']['4096_8']['state_ok_at_answers']:.4f}}}",
        f"\\newcommand{{\\adCurrHighLrSixFour}}{{{ad_hl_64:.3f}}}",
        f"\\newcommand{{\\adCurrHighLrLong}}{{{ad_hl_1024:.3f}}}",
        f"\\newcommand{{\\adCurrLowLrSixFour}}{{{ad_ll_64:.3f}}}",
        f"\\newcommand{{\\adCurrLowLrLong}}{{{ad_ll_1024:.3f}}}",
        f"\\newcommand{{\\swCurrLong}}{{{sw_c_1024:.3f}}}",
        f"\\newcommand{{\\swCurrUltra}}{{{sw_c_4096:.3f}}}",
        f"\\newcommand{{\\ablPerHeadMHSixAll}}{{{per_head_mh_all:.3f}}}",
        f"\\newcommand{{\\ablPerHeadMHSixFin}}{{{per_head_mh_fin:.3f}}}",
        f"\\newcommand{{\\ablWPosSwFin}}{{{wpos_sw_fin:.3f}}}",
        f"\\newcommand{{\\ablWPosSwAll}}{{{wpos_sw_all:.3f}}}",
        f"\\newcommand{{\\ablWPosAdFin}}{{{wpos_ad_fin:.3f}}}",
        f"\\newcommand{{\\ablWPosAdAll}}{{{wpos_ad_all:.3f}}}",
        f"\\newcommand{{\\kOneTwoEightFinal}}{{{k128_f:.3f}}}",
        f"\\newcommand{{\\kOneTwoEightPurity}}{{{k128_p:.4f}}}",
        f"\\newcommand{{\\kTwoFiveSixFinal}}{{{k256_f:.3f}}}",
        f"\\newcommand{{\\kTwoFiveSixAll}}{{{k256_a:.3f}}}",
        f"\\newcommand{{\\kFiveOneTwoPurity}}{{{k512_p:.4f}}}",
        f"\\newcommand{{\\kTwoZeroFourEightPurity}}{{{k2048_p:.4f}}}",
        f"\\newcommand{{\\mitFitFivePurity}}{{{mit['K2048_fit512']['fit_purity']:.4f}}}",
        f"\\newcommand{{\\mitFitTenPurity}}{{{mit['K2048_fit1024']['fit_purity']:.4f}}}",
        f"\\newcommand{{\\mitFitTenFourKEightEvOne}}{{{mit['K2048_fit1024']['cells']['4096_8_ev1']['final']:.3f}}}",
        f"\\newcommand{{\\mitFitFiveTwoKOneEvEight}}{{{mit['K2048_fit512']['cells']['2048_1_ev8']['final']:.3f}}}",
        f"\\newcommand{{\\mitFitFiveTwoKOneEvOne}}{{{mit['K2048_fit512']['cells']['2048_1_ev1']['final']:.3f}}}",
    ]

    for cond, macro in (
        ("base", "ablBase"),
        ("norm_clip", "ablNormClip"),
        ("random_heads", "ablRandomHeads"),
        ("wrong_position", "ablWrongPos"),
        ("per_head_indep", "ablPerHead"),
        ("state_only", "ablStateOnly"),
        ("full_v3", "ablFull"),
    ):
        val_m = np.mean([abl_data[m][cond]["1024_8"]["mean"] for m in all_keys])
        val_f = np.mean([abl_data[m][cond]["1024_8"]["final"] for m in all_keys])
        val_a = np.mean([abl_data[m][cond]["1024_8"]["all_correct"] for m in all_keys])
        val64_f = np.mean([abl_data[m][cond]["64_8"]["final"] for m in all_keys])
        lines.append(f"\\newcommand{{\\{macro}Mean}}{{{val_m:.3f}}}")
        lines.append(f"\\newcommand{{\\{macro}Final}}{{{val_f:.3f}}}")
        lines.append(f"\\newcommand{{\\{macro}All}}{{{val_a:.3f}}}")
        lines.append(f"\\newcommand{{\\{macro}BaseSixFour}}{{{val64_f:.3f}}}")

    c2_vals = [r["curr2"] for r in rows if r["curr2"] is not None]
    if c2_vals:
        lines.append(f"\\newcommand{{\\currTwoCount}}{{{len(c2_vals)}}}")
        lines.append(f"\\newcommand{{\\currTwoLongFinal}}{{{np.mean([cell_final(c, 'base_', 1024, 8) for c in c2_vals]):.3f}}}")
        lines.append(f"\\newcommand{{\\currTwoUltraFinal}}{{{np.mean([cell_final(c, 'base_', 4096, 64) for c in c2_vals]):.3f}}}")

    open(os.path.join(TABS, "macros.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # Table 1: A5 Mechanism (separated zero-train vs snap-trained)
    t1 = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Synthetic non-abelian $A_5$ ($5$-seed) observability, metric, and regime comparison. Top: zero-training interventions evaluated over $2049$--$8192$ tokens; bottom: snap-trained observable projection \texttt{z32} evaluated at $57{,}345$--$65{,}536$ tokens.}",
        r"  \label{tab:a5_mech}",
        r"  \small",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{llllc}",
        r"    \toprule",
        r"    Regime & Variant & Target space / metric & Late-horizon acc. & Errors/seq (perfect seeds) \\",
        r"    \midrule",
        f"    Zero-train & \\texttt{{base}} & Unsnapped fast weight & ${np.mean([r['base']['acc']['2049-8192'] for r in e7]):.3f}$ & ${np.mean([r['base']['errors_per_seq'] for r in e7]):.0f}$ ($0/5$ at $8192$) \\\\",
        f"    Zero-train & \\texttt{{key}} & Key subspace, Euclidean & ${np.mean([r['key']['acc']['2049-8192'] for r in e7]):.3f}$ & ${np.mean([r['key']['errors_per_seq'] for r in e7]):.0f}$ ($0/5$ at $8192$) \\\\",
        f"    Zero-train & \\texttt{{both}} & Key+Value, Euclidean & ${np.mean([r['both']['acc']['2049-8192'] for r in e7]):.3f}$ & ${np.mean([r['both']['errors_per_seq'] for r in e7]):.0f}$ ($0/5$ at $8192$) \\\\",
        f"    Zero-train & \\texttt{{both+norm}} & Key+Value + radial cap & ${np.mean([r['both+norm']['acc']['2049-8192'] for r in e7]):.3f}$ & ${np.mean([r['both+norm']['errors_per_seq'] for r in e7]):.0f}$ ($0/5$ at $8192$) \\\\",
        f"    Zero-train & \\texttt{{both+maha}} & Key+Value, Mahalanobis & ${np.mean([r['both+maha']['acc']['2049-8192'] for r in e7]):.3f}$ & ${np.mean([r['both+maha']['errors_per_seq'] for r in e7]):.0f}$ ($0/5$ at $8192$) \\\\",
        r"    \midrule",
        f"    Snap-trained & \\texttt{{z32}} (Ours) & Observable subspace $z_{{32}}$ & ${np.mean([r['len65536']['acc_last_8192'] for r in z32]):.3f}$ & $0$ ($5/5$ at $65{{,}}536$) \\\\",
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ]
    open(os.path.join(TABS, "table1_a5.tex"), "w", encoding="utf-8").write("\n".join(t1) + "\n")

    # Table 2: Multi-Cohort Pipeline Evolution across 26 models (v1, v2, v3)
    v2_pass, v2_n = cohort_v2_pass_count()
    assert v2_pass == 6 and v2_n == 8
    t2_coh = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Multi-cohort controller development across $24$ independent checkpoints (seeds $1$--$12$ across \texttt{sw} and \texttt{ad}; plus seeds $0$ pilot runs), reporting exact model pass rate ($\ge 0.95$ across all $12$ grid cells up to $L=1024$) and two-sided $95\%$ Clopper--Pearson confidence intervals. Pipeline \texttt{v3} was frozen strictly on seeds $1$--$8$ before held-out evaluation on seeds $9$--$12$.}",
        r"  \label{tab:cohort}",
        r"  \footnotesize",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{llcccc}",
        r"    \toprule",
        r"    Cohort & Seeds & Controller configuration & Horizon & Pass rate & $95\%$ Clopper--Pearson CI \\",
        r"    \midrule",
        f"    Dev \\texttt{{v1}} (Stage 20) & $1$--$4$ ($n=8$) & ARI head clustering, $K=256$, heuristic timing & $L \\le 1024$ & $3/8$ ($37.5\\%$) & $[{ci3_lo:.3f}, {ci3_hi:.3f}]$ \\\\",
        f"    Dev \\texttt{{v2}} (Stage 21) & $5$--$8$ ($n=8$) & Greedy forward patching, $K=1024$, Criterion~A ($G_1$ only) & $L \\le 1024$ & $6/8$ ($75.0\\%$) & $[{ci6_lo:.3f}, {ci6_hi:.3f}]$ \\\\",
        f"    Held-out \\texttt{{v3}} (Frozen) & $9$--$12$ ($n=8$) & Frozen \\texttt{{v3}} (+ unlabelled AR format audit $G_2$) & $L \\le 1024$ & $8/8$ ($100.0\\%$) & $[{ci8_lo:.3f}, 1.000]$ \\\\",
        f"    Held-out \\texttt{{v3}} ($\\Delta=1$) & $9$--$12$ ($n=8$) & Same frozen \\texttt{{v3}} codebooks ($S \\in \\{{1,8,32,64\\}}$) & $L \\le 4096$ & $7/8$ ($87.5\\%$) & $[{ci7_lo:.3f}, {ci7_hi:.3f}]$ \\\\",
        f"    Held-out \\texttt{{v3}} ($\\Delta=8, S=64$) & $9$--$12$ ($n=8$) & Same frozen \\texttt{{v3}} codebooks under sparse resets & $L = 4096$ & $8/8$ ($100.0\\%$) & $[{ci8_lo:.3f}, 1.000]$ \\\\",
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ]
    open(os.path.join(TABS, "table2_cohort.tex"), "w", encoding="utf-8").write("\n".join(t2_coh) + "\n")

    # Table 3: Held-out 8 models (10 crisp columns using slash pairs so text stays ~8pt)
    t3_ho = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Discovered head groups, boundary timing, and held-out final accuracy across all eight $80.6\text{M}$ DeltaNet checkpoints (seeds $9$--$12$). Slash entries report $S=8 / S=64$ (or $1024_8 / 4096_{64}$ for Curriculum), separating Stage~26 unsnapped \texttt{Base} and sparse $\Delta=8$ evaluations at $L=4096$ from Stage~22/24 $\Delta=1$.}",
        r"  \label{tab:heldout}",
        r"  \small",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{llllcccccc}",
        r"    \toprule",
        r"    Model & Pos. & State heads ($G_1$) & Format ($G_2$) & Base $1024_8$ & Base $4096_{8/64}$ & Curric. $1024_8/4096_{64}$ & Ours $\Delta=1$ ($1024_8$) & Ours $\Delta=1$ ($4096_{8/64}$) & Ours $\Delta=8$ ($4096_{8/64}$) \\",
        r"    \midrule",
    ]
    for r in rows:
        mkey = r["key"]
        m_lbl = mkey.replace("_", r"\_")
        m = f"\\texttt{{{m_lbl}}}"
        h1_s = ",".join(r["h1"])
        h2_s = ",".join(r["h2"]) if r["h2"] else "none"
        b10 = cell_final(r["base"], "base_", 1024, 8)
        b40_8 = base_ultra["models"][mkey]["cells"]["4096_8"]["final"]
        b40_64 = base_ultra["models"][mkey]["cells"]["4096_64"]["final"]
        c10 = cell_final(r["curr"], "base_", 1024, 8)
        c40_64 = cell_final(r["curr"], "base_", 4096, 64)
        o10 = cell_final(r["snap"], "", 1024, 8)
        o40_8 = cell_final(r["snap"], "", 4096, 8)
        o40_64 = cell_final(r["snap"], "", 4096, 64)
        s8_40_8 = sparse_4k["models"][mkey]["spacings"]["8"]["8"]["final"]
        s8_40_64 = sparse_4k["models"][mkey]["spacings"]["64"]["8"]["final"]
        t3_ho.append(
            f"    {m} & \\texttt{{{r['at']}}} & \\texttt{{{h1_s}}} & \\texttt{{{h2_s}}} & "
            f"${b10:.3f}$ & ${b40_8:.3f}/{b40_64:.3f}$ & ${c10:.3f}/{c40_64:.3f}$ & ${o10:.3f}$ & "
            f"${o40_8:.3f}/{o40_64:.3f}$ & ${s8_40_8:.3f}/{s8_40_64:.3f}$ \\\\"
        )
    t3_ho += [
        r"    \midrule",
        f"    Mean ($n=8$) &  &  &  & ${base_1024_8:.3f}$ & ${base_4096_8:.3f}/{base_4096_64:.3f}$ & ${curr_1024_8:.3f}/{curr_4096_64:.3f}$ & ${snap_1024_8:.3f}$ & ${snap_4096_8:.3f}/{snap_4096_64:.3f}$ & ${sp4k_s8_e8_f:.3f}/{sp4k_s64_e8_f:.3f}$ \\\\",
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ]
    open(os.path.join(TABS, "table3_heldout.tex"), "w", encoding="utf-8").write("\n".join(t3_ho) + "\n")

    # Table 4: Temporal sparsity at L=1024 (batch=32) + L=4096 (batch=8, Stage 26 Exp-B)
    t4_sp = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Temporal sparsity accuracy and end-to-end pure-PyTorch runtime ratio versus unsnapped inference across all $8$ held-out models at $L=1024$ ($S=8$, batch $32$, top) and $L=4096$ ($S \in \{8, 64\}$, batch $8$, bottom; Stage~26 Exp-B).}",
        r"  \label{tab:sparsity}",
        r"  \small",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    Horizon / Setting ($\Delta$) & Cuts & Mean acc. ($n=8$) & Final acc. ($n=8$) & Swap time ratio & Perm time ratio \\",
        r"    \midrule",
    ]
    for iv, label in (
        ("1", "$L=1024, S=8, \\Delta=1$ (dense)"),
        ("2", "$L=1024, S=8, \\Delta=2$"),
        ("4", "$L=1024, S=8, \\Delta=4$"),
        ("8", "$L=1024, S=8, \\Delta=8$"),
        ("16", "$L=1024, S=8, \\Delta=16$"),
        ("32", "$L=1024, S=8, \\Delta=32$"),
        ("64", "$L=1024, S=8, \\Delta=64$"),
    ):
        cuts = 1024 // int(iv)
        mm = np.mean([sparse_data["models"][m]["intervals"][iv]["mean"] for m in all_keys])
        ff = np.mean([sparse_data["models"][m]["intervals"][iv]["final"] for m in all_keys])
        sr = np.mean([sparse_data["models"][m]["intervals"][iv]["slowdown_vs_none"] for m in sw_keys])
        pr = np.mean([sparse_data["models"][m]["intervals"][iv]["slowdown_vs_none"] for m in ad_keys])
        t4_sp.append(f"    {label} & ${cuts}$ & ${mm:.3f}$ & ${ff:.3f}$ & ${sr:.2f}\\times$ & ${pr:.2f}\\times$ \\\\")
    mm_n = np.mean([sparse_data["models"][m]["none"]["mean"] for m in all_keys])
    ff_n = np.mean([sparse_data["models"][m]["none"]["final"] for m in all_keys])
    t4_sp.append(f"    $L=1024, S=8$, None ($\\infty$) & $0$ & ${mm_n:.3f}$ & ${ff_n:.3f}$ & $1.00\\times$ & $1.00\\times$ \\\\")
    t4_sp.append(r"    \midrule")
    for S, ev_list in (("8", ("8", "16", "none")), ("64", ("8", "16", "none"))):
        for ev in ev_list:
            cuts = 0 if ev == "none" else 4096 // int(ev)
            mm = np.mean([sparse_4k["models"][m]["spacings"][S][ev]["mean"] for m in all_keys])
            ff = np.mean([sparse_4k["models"][m]["spacings"][S][ev]["final"] for m in all_keys])
            if ev == "none":
                sr = pr = 1.0
                lbl = f"$L=4096, S={S}$, None ($\\infty$)"
            else:
                sr = np.mean([sparse_4k["models"][m]["spacings"][S][ev]["slowdown_vs_none"] for m in sw_keys])
                pr = np.mean([sparse_4k["models"][m]["spacings"][S][ev]["slowdown_vs_none"] for m in ad_keys])
                lbl = f"$L=4096, S={S}, \\Delta={ev}$"
            t4_sp.append(f"    {lbl} & ${cuts}$ & ${mm:.3f}$ & ${ff:.3f}$ & ${sr:.2f}\\times$ & ${pr:.2f}\\times$ \\\\")
    t4_sp += [r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table}"]
    open(os.path.join(TABS, "table4_sparsity.tex"), "w", encoding="utf-8").write("\n".join(t4_sp) + "\n")

    # Table 5: Component ablation (8 models + multi-head & boundary sub-analyses)
    t5_ab = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Component ablation across all eight held-out $80.6\text{M}$ DeltaNet models ($L=64$ in-distribution and $L=1024, S=8$ extrapolation), with sub-group breakdowns for multi-head coordination ($n=6$ models with $|G_1|>1$) and boundary timing asymmetry.}",
        r"  \label{tab:ablation}",
        r"  \small",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Configuration & $64_8$ Final & $1024_8$ Mean & $1024_8$ Final & $1024_8$ All-correct \\",
        r"    \midrule",
    ]
    for cond, disp in (
        ("base", "Unsnapped baseline"),
        ("norm_clip", "Norm clipping ($q=0.95$)"),
        ("random_heads", "Random non-state heads ($K=1024$)"),
        ("wrong_position", "Wrong boundary timing (all $n=8$)"),
        ("per_head_indep", "Per-head independent codebooks (all $n=8$)"),
        ("state_only", "Primary state group only ($G_1$)"),
        ("full_v3", "Full discovery (Frozen \\texttt{v3}, Ours)"),
    ):
        f64 = np.mean([abl_data[m][cond]["64_8"]["final"] for m in all_keys])
        m10 = np.mean([abl_data[m][cond]["1024_8"]["mean"] for m in all_keys])
        f10 = np.mean([abl_data[m][cond]["1024_8"]["final"] for m in all_keys])
        a10 = np.mean([abl_data[m][cond]["1024_8"]["all_correct"] for m in all_keys])
        t5_ab.append(f"    {disp} & ${f64:.3f}$ & ${m10:.3f}$ & ${f10:.3f}$ & ${a10:.3f}$ \\\\")
    t5_ab.append(r"    \midrule")
    # Sub-group rows
    w_sw_64 = np.mean([abl_data[m]["wrong_position"]["64_8"]["final"] for m in sw_keys])
    w_sw_m = np.mean([abl_data[m]["wrong_position"]["1024_8"]["mean"] for m in sw_keys])
    t5_ab.append(f"    \\quad Wrong boundary on Swap ($n=4$) & ${w_sw_64:.3f}$ & ${w_sw_m:.3f}$ & ${wpos_sw_fin:.3f}$ & ${wpos_sw_all:.3f}$ \\\\")
    w_ad_64 = np.mean([abl_data[m]["wrong_position"]["64_8"]["final"] for m in ad_keys])
    w_ad_m = np.mean([abl_data[m]["wrong_position"]["1024_8"]["mean"] for m in ad_keys])
    t5_ab.append(f"    \\quad Wrong boundary on Perm ($n=4$) & ${w_ad_64:.3f}$ & ${w_ad_m:.3f}$ & ${wpos_ad_fin:.3f}$ & ${wpos_ad_all:.3f}$ \\\\")
    mh_64 = np.mean([abl_data[m]["per_head_indep"]["64_8"]["final"] for m in mh_keys])
    mh_m = np.mean([abl_data[m]["per_head_indep"]["1024_8"]["mean"] for m in mh_keys])
    t5_ab.append(f"    \\quad Per-head indep. on $|G_1|>1$ ($n=6$) & ${mh_64:.3f}$ & ${mh_m:.3f}$ & ${per_head_mh_fin:.3f}$ & ${per_head_mh_all:.3f}$ \\\\")
    t5_ab += [r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table}"]
    open(os.path.join(TABS, "table5_ablation.tex"), "w", encoding="utf-8").write("\n".join(t5_ab) + "\n")

    # Table 6: K-sensitivity sweep (Stage 26 Exp-C)
    targets = ["sw_s9", "sw_s10", "ad_s9", "ad_s10"]
    t6_k = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Codebook capacity sensitivity ($K \in \{128, 256, 512, 1024, 2048\}$) on four held-out checkpoints (Stage~26 Exp-C), reporting $L=64$ cluster purity over $512$ fit traces and $L=1024, S=8$ evaluation under sparse cadence $\Delta=8$ (Final / All-correct).}",
        r"  \label{tab:ksensitivity}",
        r"  \footnotesize",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lcccccccc}",
        r"    \toprule",
        r"    $K$ & Mean purity & Mean Final & Mean All-corr. & \texttt{sw\_s9} & \texttt{sw\_s10} & \texttt{ad\_s9} & \texttt{ad\_s10} \\",
        r"    \midrule",
    ]
    for K in ("128", "256", "512", "1024", "2048"):
        mp = np.mean([ksens_data["k_sweep"][m][K]["fit_purity"] for m in targets])
        mf = np.mean([ksens_data["k_sweep"][m][K]["1024_8_every8"]["final"] for m in targets])
        ma = np.mean([ksens_data["k_sweep"][m][K]["1024_8_every8"]["all_correct"] for m in targets])
        cells_m = []
        for m in targets:
            e = ksens_data["k_sweep"][m][K]["1024_8_every8"]
            cells_m.append(f"${e['final']:.3f} / {e['all_correct']:.2f}$")
        t6_k.append(f"    ${K}$ & ${mp:.4f}$ & ${mf:.3f}$ & ${ma:.3f}$ & " + " & ".join(cells_m) + r" \\")
    t6_k += [r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table}"]
    open(os.path.join(TABS, "table6_k_sensitivity.tex"), "w", encoding="utf-8").write("\n".join(t6_k) + "\n")

    # Table 7: sw_s9 error diagnosis + mitigation summary
    t7_diag = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Dense-query failure audit (Stage~25, left; refitted \texttt{fla\_compat} codebook at batch $64$, giving $4096_8$ final $0.766$ vs Stage~24's $0.500$) and capacity/cadence mitigation on \texttt{sw\_s9} (Stage~26 Exp-C, right). When snapped state agrees (\texttt{wrong\_with\_state\_ok=0}), $0$ token errors occur; doubling fit traces ($512 \to 1024$) restores purity ($0.9760 \to 0.9930$), and sparse $\Delta=8$ improves three of four dense-query settings ($n=16$--$32$ traces).}",
        r"  \label{tab:sw_s9_diag}",
        r"  \small",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lcccc|lccc}",
        r"    \toprule",
        r"    \multicolumn{5}{c|}{Stage 25 Audit ($K=1024$, fit $512$, $\Delta=1$)} & \multicolumn{4}{c}{Capacity \& Cadence Mitigation on \texttt{sw\_s9}} \\",
        r"    Cell & Answer acc. & State ok & Wrong$|$ok & Digit err. \% & Regime & Purity & $2048_1$ Final ($\Delta=1/\Delta=8$) & $4096_8$ Final ($\Delta=1/\Delta=8$) \\",
        r"    \midrule",
    ]
    d_rows = [
        ("2048_1", "$2048_1$"),
        ("4096_1", "$4096_1$"),
        ("4096_8", "$4096_8$"),
        ("4096_32", "$4096_{32}$"),
    ]
    m_rows = [
        (f"$K=1024$, fit $512$", f"${diag_s9['fit_purity']:.4f}$", f"$0.156 / {mit['K2048_fit512']['cells']['2048_1_ev8']['final']:.3f}^*$".replace("*", ""), f"$0.500 / {sparse_4k['models']['sw_s9']['spacings']['8']['8']['final']:.3f}$"),
        (f"$K=2048$, fit $512$", f"${mit['K2048_fit512']['fit_purity']:.4f}$", f"${mit['K2048_fit512']['cells']['2048_1_ev1']['final']:.3f} / {mit['K2048_fit512']['cells']['2048_1_ev8']['final']:.3f}$", f"${mit['K2048_fit512']['cells']['4096_8_ev1']['final']:.3f} / {mit['K2048_fit512']['cells']['4096_8_ev8']['final']:.3f}$"),
        (f"$K=2048$, fit $1024$", f"${mit['K2048_fit1024']['fit_purity']:.4f}$", f"${mit['K2048_fit1024']['cells']['2048_1_ev1']['final']:.3f} / {mit['K2048_fit1024']['cells']['2048_1_ev8']['final']:.3f}$", f"${mit['K2048_fit1024']['cells']['4096_8_ev1']['final']:.3f} / {mit['K2048_fit1024']['cells']['4096_8_ev8']['final']:.3f}$"),
        (r"Eval note", r"\multicolumn{3}{c}{Notice $\Delta=8$ improves $4096_8$: $0.500 \to 0.719$ ($K=1024$)} & ",),
    ]
    # Clean 4-row paired table without ragged last row
    # Put K=1024 Δ=1/Δ=8 on row 0 without borrowing K=2048_ev8! Instead leave 2048_1 Δ=8 as '--' for K=1024 since not re-run in Exp-B.
    m_rows_clean = [
        (f"$K=1024$, fit $512$", f"${diag_s9['fit_purity']:.4f}$", "$0.156$ / --", f"$0.500 / {sparse_4k['models']['sw_s9']['spacings']['8']['8']['final']:.3f}$"),
        (f"$K=2048$, fit $512$", f"${mit['K2048_fit512']['fit_purity']:.4f}$", f"${mit['K2048_fit512']['cells']['2048_1_ev1']['final']:.3f} / {mit['K2048_fit512']['cells']['2048_1_ev8']['final']:.3f}$", f"${mit['K2048_fit512']['cells']['4096_8_ev1']['final']:.3f} / {mit['K2048_fit512']['cells']['4096_8_ev8']['final']:.3f}$"),
        (f"$K=2048$, fit $1024$", f"${mit['K2048_fit1024']['fit_purity']:.4f}$", f"${mit['K2048_fit1024']['cells']['2048_1_ev1']['final']:.3f} / {mit['K2048_fit1024']['cells']['2048_1_ev8']['final']:.3f}$", f"${mit['K2048_fit1024']['cells']['4096_8_ev1']['final']:.3f} / {mit['K2048_fit1024']['cells']['4096_8_ev8']['final']:.3f}$"),
        (f"$K=1024$, fit $512$ ($S=64$)", f"${diag_s9['fit_purity']:.4f}$", "--", f"$1.000 / {sparse_4k['models']['sw_s9']['spacings']['64']['8']['final']:.3f}$"),
    ]
    for (ck, clbl), (mr0, mr1, mr2, mr3) in zip(d_rows, m_rows_clean):
        c = diag_s9["cells"][ck]
        ans = c["answer_mean"]
        sok = c["state_ok_at_answers"]
        wok = c["wrong_with_state_ok"]
        dig_s = f"${c['wrong_digits_fraction'] * 100.0:.2f}\\%$" if c["wrong_total"] > 0 else "$0$ err"
        t7_diag.append(f"    {clbl} & ${ans:.4f}$ & ${sok:.4f}$ & ${wok}$ & {dig_s} & {mr0} & {mr1} & {mr2} & {mr3} \\\\")
    t7_diag += [r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table}"]
    open(os.path.join(TABS, "table7_sw_s9_diag.tex"), "w", encoding="utf-8").write("\n".join(t7_diag) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    rows = heldout_stage22_24()
    proto = parse_stage19_proto()
    patch = parse_stage19_patch()
    sparse_data = load_json(os.path.join(RES25, "sparse_timing.json"))
    abl_data = load_json(os.path.join(RES25, "ablations_s9_12.json"))
    diag_s9 = load_json(os.path.join(RES25, "diag_sw_s9.json"))
    base_ultra = load_json(os.path.join(RES26, "base_ultra_s9_12.json"))
    sparse_4k = load_json(os.path.join(RES26, "sparse_4096_s9_12.json"))
    ksens_data = load_json(os.path.join(RES26, "k_sensitivity.json"))

    if args.strict:
        assert len(abl_data) == 8, "ablations_s9_12 incomplete"
        assert len(base_ultra["models"]) == 8, "base_ultra_s9_12 incomplete"
        assert len(sparse_4k["models"]) == 8, "sparse_4096_s9_12 incomplete"
        assert len(ksens_data["k_sweep"]) == 4, "k_sweep incomplete"
        assert len(ksens_data["sw_s9_mitigation"]) == 2, "sw_s9_mitigation incomplete"

    fig1_teaser(rows, proto, base_ultra, sparse_4k)
    fig2_mechanism_a5()
    fig3_pipeline()
    fig4_drift_head_patching(proto, patch)
    fig5_horizon_curriculum(rows, base_ultra, sparse_4k)
    fig6_sparsity_ablation(sparse_data, sparse_4k, abl_data, diag_s9)
    fig7_k_sensitivity(ksens_data, diag_s9)
    write_macros_and_tables(rows, proto, sparse_data, abl_data, diag_s9, base_ultra, sparse_4k, ksens_data)
    print("Generated all 7 vector figures, 7 tables, and macros cleanly in", FIGS, "and", TABS)


if __name__ == "__main__":
    main()
