#!/usr/bin/env python3
"""Generate dark-theme 3-Branch NSA Paged-KV v2.4 performance, capacity, and quality chart."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# GitHub-dark palette matching benchmarks.py and bench-v15-photon-fitq.py
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BORDER = "#30363d"

C_BASE = "#6e7681"     # muted gray (Dense BF16)
C_BLUE = "#58a6ff"     # cool blue (Target-PHOTON lossless BF16)
C_VIOLET = "#a371f7"   # violet (Dense FP8)
C_TEAL = "#39c5cf"     # cyan/teal (Target-PHOTON lossless FP8)
C_GOLD = "#f0b429"     # amber gold (NSA Paged-KV v2.4 C=8 K=120)
C_GREEN = "#3fb950"    # emerald green (NSA pass / callout highlight)
C_CORAL = "#f85149"    # subtle coral (OOM markers)

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(True, axis=grid_axis, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def build_chart():
    fig = plt.figure(figsize=(18.2, 7.1), dpi=220)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.10, 1.12, 1.04], wspace=0.40,
        left=0.105, right=0.985, top=0.79, bottom=0.145,
    )

    fig.suptitle(
        "Inkling-2-Mini on 1x 80 GiB CMP 170HX (180 W): 3-Branch NSA Paged-KV v2.4 (--nsa-paged-kv)",
        fontsize=14.8, fontweight="bold", color=TEXT, y=0.945,
    )
    fig.text(
        0.5, 0.892,
        "PCIe Gen4 x16 zero-copy UVA + Tensor-Core Dual-Set Quest (all 8/8 global visits, frozen weights)  |  LOCAL:0 spills across 15 nsa:: kernels",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel 1: Verified Single-Card 80 GiB Resident Capacity (100% Recall)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "x")
    cap_labels = [
        "Dense BF16\n(32 MiB/pg)",
        "Target-PHOTON BF16\n(21.5 MiB/pg)",
        "Dense FP8\n(16 MiB/pg)",
        "Target-PHOTON FP8\n(10.75 MiB/pg)",
        "NSA v2.4 C=8 (8x)\n(4.0 MiB/pg)",
    ]
    cap_mtok = [1.02, 1.93, 2.04, 3.79, 7.95]
    cap_desc = [
        "1.02M (1x1M · 68.3G)",
        "1.93M (2x963K · 71.5G)",
        "2.04M (2x1M · 66.9G)",
        "3.79M (16x237K · 75.8G)",
        "7.95M (8x994K)\n61.3 GiB HBM",
    ]
    cap_cols = [C_BASE, C_BLUE, C_VIOLET, C_TEAL, C_GOLD]
    y1 = np.arange(len(cap_labels))

    bars1 = ax1.barh(y1, cap_mtok, height=0.58, color=cap_cols, zorder=3)
    for bar, mtok, desc, col in zip(bars1, cap_mtok, cap_desc, cap_cols):
        ax1.text(
            mtok + 0.16, bar.get_y() + bar.get_height() / 2,
            desc, va="center", ha="left",
            fontsize=8.0, fontweight="bold", color=col if col != C_BASE else TEXT,
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(cap_labels, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.4)
    ax1.set_xlabel("Verified Distinct Resident Tokens on 1x 80 GiB Card (Millions)", fontsize=8.8)
    ax1.set_title("Single-Card 80 GiB Residency (100% Recall)", fontsize=10.8, fontweight="bold", pad=12)
    ax1.text(
        0.97, 0.96,
        "NSA C=8: 7,948,751 distinct tok\n0 prefix sharing · 99.99% P2 hit\n8/8 recall · 212.3 tok/s c=8\nNSA C=16: 2.0 MiB/pg (16x HBM)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.4,
        color=TEXT, bbox=dict(boxstyle="round,pad=0.38", facecolor=BG, edgecolor=BORDER, alpha=0.94),
    )

    # ------------------------------------------------------------------
    # Panel 2: 524K & 1.00M Long-Context Decode Throughput (180 W)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    ctx_labels = ["524K\nT1 Needle", "524K\nT2 Warm", "1.00M\nT1 Needle", "1.00M\nT2 Warm", "8x1.00M\nc=8 Agg"]
    dense_bf16 = [164.7, 111.5, 114.9, 71.6, 0.0]
    tph_bf16 = [195.8, 129.7, 140.3, 92.5, 0.0]
    nsa_v24 = [186.3, 110.5, 176.4, 83.9, 212.3]

    x2 = np.arange(len(ctx_labels))
    w2 = 0.26
    ax2.bar(x2 - w2, dense_bf16, w2, color=C_BASE, label="Dense BF16 (32 MiB/pg)", zorder=3)
    ax2.bar(x2, tph_bf16, w2, color=C_BLUE, label="Target-PHOTON lossless BF16 (21.5 MiB/pg)", zorder=3)
    ax2.bar(x2 + w2, nsa_v24, w2, color=C_GOLD, label="NSA Paged-KV v2.4 C=8 (4.0 MiB/pg, 8x)", zorder=3)

    # OOM annotations on 8x1M for Dense & Target-PHOTON
    ax2.text(x2[4] - w2, 8, "OOM", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL, rotation=90)
    ax2.text(x2[4], 8, "OOM", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL, rotation=90)

    # Highlight key NSA numbers with zero overlap against neighboring bars
    nsa_specs = [
        ("186", (6, 4)),
        ("111", (4, 4)),
        ("176\n+53.5%", (2, 5)),
        ("84\n+17.2%", (10, 10)),
        ("212\n8/8 PASS", (0, 5)),
    ]
    for i, (val, (note, offs)) in enumerate(zip(nsa_v24, nsa_specs)):
        ax2.annotate(
            note, (x2[i] + w2, val),
            xytext=offs, textcoords="offset points",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GOLD, zorder=6,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ctx_labels, fontsize=8.4)
    ax2.set_ylim(0, 280)
    ax2.set_ylabel("Decode Throughput (tok/s, 180 W)", fontsize=9.1)
    ax2.set_title("524K & 1.00M Decode Speed (1x 80 GiB)", fontsize=10.8, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel 3: Full Qualification Scorecard (NSA v2.4 vs Dense BF16)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "x")
    q_labels = [
        "248K Zig Gate\n(31/31)",
        "4K-232K Suite\n(34/34)",
        "Easy-54 c=8\n(54/54 · 101s)",
        "Suite 12 med\n(9/12 · 56/61)",
        "Leviathan sdist\n(40/40 · 0 zprob)",
        "8x1M Recall\n(8/8 content)",
    ]
    q_dense = [100.0, 100.0, 100.0, 75.0, 100.0, 0.0]
    q_nsa = [100.0, 100.0, 100.0, 75.0, 100.0, 100.0]
    y3 = np.arange(len(q_labels))
    h3 = 0.34

    ax3.barh(y3 - h3 / 2, q_dense, height=h3, color=C_BASE, label="Dense BF16 (Derisked)", zorder=3)
    ax3.barh(y3 + h3 / 2, q_nsa, height=h3, color=C_GREEN, label="NSA v2.4 C=8 K=120", zorder=3)

    ax3.text(3.0, y3[5] - h3 / 2, "OOM (~256 GiB KV)", va="center", ha="left",
             fontsize=7.3, fontweight="bold", color=C_CORAL)

    for i, val in enumerate(q_nsa):
        tag = "9/12 (parity)" if i == 3 else "100%"
        ax3.text(val + 1.8, y3[i] + h3 / 2, tag, va="center", ha="left",
                 fontsize=7.8, fontweight="bold", color=C_GREEN)

    ax3.set_yticks(y3)
    ax3.set_yticklabels(q_labels, fontsize=8.0)
    ax3.invert_yaxis()
    ax3.set_ylim(5.8, -1.15)
    ax3.set_xlim(0, 130)
    ax3.set_xticks([0, 25, 50, 75, 100])
    ax3.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax3.set_xlabel("Pass Rate (%) across Gates 1-4", fontsize=8.9)
    ax3.set_title("Quality & Invariance Parity (180 W)", fontsize=10.8, fontweight="bold", pad=12)
    ax3.legend(loc="upper center", ncol=2, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.4)

    fig.text(
        0.5, 0.024,
        "Short-ctx zero regression (slots=16, 1M max-len, 180 W): c=1 521.7/342.3/220.9 | c=8 1,805.1/964.5/862.4 | c=16 2,555.1/1,375.6/1,259.9 tok/s  |  <1024: 5/5 bit-exact  |  ink-spec greedy: 12.5/10k PASS  |  DUNNO: 5/5 PASS",
        ha="center", fontsize=8.4, color=MUTED,
    )

    for ext in ("png", "svg"):
        out = OUT_DIR / f"bench-nsa-paged-kv.{ext}"
        fig.savefig(out, dpi=220, facecolor=BG)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build_chart()
