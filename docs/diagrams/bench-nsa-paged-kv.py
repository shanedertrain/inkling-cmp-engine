#!/usr/bin/env python3
"""Generate dark-theme 2x2 3-Branch NSA Paged-KV v2.4 capacity, cold-prefill tradeoff, decode, and quality chart."""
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
C_CORAL = "#f85149"    # subtle coral (OOM / tradeoff callout)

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
    fig = plt.figure(figsize=(16.8, 10.6), dpi=220)
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.08, 1.0], height_ratios=[1.0, 1.0],
        wspace=0.30, hspace=0.36,
        left=0.135, right=0.975, top=0.865, bottom=0.095,
    )

    fig.suptitle(
        "Inkling-2-Mini on 1x 80 GiB CMP 170HX (180 W): 3-Branch NSA Paged-KV v2.4 & KV Mode Tradeoffs",
        fontsize=15.0, fontweight="bold", color=TEXT, y=0.962,
    )
    fig.text(
        0.5, 0.922,
        "With DFlash2 B=16 (WiSE70-BF16) speculative decode + lookup 8  |  Dense BF16 (default), --kv-fp8, --target-photon, and --nsa-paged-kv (LOCAL:0 spills)",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): Single-Card 80 GiB Residency & Hardware Fit
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "x")
    cap_labels = [
        "Dense BF16 (default)\n32 MiB/pg · HBM-only",
        "Target-PHOTON BF16\n21.5 MiB/pg · HBM-only",
        "Dense FP8 (--kv-fp8)\n16 MiB/pg · HBM-only",
        "Target-PHOTON FP8\n10.75 MiB/pg · HBM-only",
        "NSA v2.4 C=8 (8x HBM)\n4.0 MiB/pg · PCIe4+RAM",
    ]
    cap_mtok = [1.02, 1.93, 2.04, 3.79, 7.95]
    cap_desc = [
        "1.02M (1x1M · 68.3G)",
        "1.93M (2x963K · 71.5G)",
        "2.04M (2x1M · 66.9G)",
        "3.79M (16x237K · 75.8G)",
        "7.95M (8x994K)\n61.3 GiB HBM + 256G RAM",
    ]
    cap_cols = [C_BASE, C_BLUE, C_VIOLET, C_TEAL, C_GOLD]
    y1 = np.arange(len(cap_labels))

    bars1 = ax1.barh(y1, cap_mtok, height=0.58, color=cap_cols, zorder=3)
    for bar, mtok, desc, col in zip(bars1, cap_mtok, cap_desc, cap_cols):
        ax1.text(
            mtok + 0.16, bar.get_y() + bar.get_height() / 2,
            desc, va="center", ha="left",
            fontsize=8.2, fontweight="bold", color=col if col != C_BASE else TEXT,
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(cap_labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 12.2)
    ax1.set_xlabel("Verified Distinct Resident Tokens on 1x 80 GiB Card (Millions)", fontsize=9.0)
    ax1.set_title("1. Single-Card 80 GiB Residency & Hardware Requirement", fontsize=11.0, fontweight="bold", pad=10)
    ax1.text(
        0.97, 0.96,
        "Hardware tradeoff:\n"
        "• Dense / FP8 / TPH: 0 host RAM, PCIe x1 riser-safe\n"
        "• NSA: needs 32 MiB/pg pinned NUMA RAM + PCIe x16\n"
        "• NSA C=16: 2.0 MiB/pg (16x HBM, host-RAM bound)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.6,
        color=TEXT, bbox=dict(boxstyle="round,pad=0.40", facecolor=BG, edgecolor=BORDER, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): Honest Cold Prefill Tradeoff (4K -> 1.00M)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "y")
    pf_labels = ["4K Cold Prefill\n(short prompt)", "524K Cold Prefill\n(474K-521K tok)", "1.00M Cold Prefill\n(916K-1.00M tok)"]
    # Verified 180W single-card measurements (GPU 7/6 106 SM for Dense & Target-PHOTON; GPU 4 112 SM for NSA)
    pf_dense = [10693, 3645, 2213]
    pf_tph = [10577, 4622, 2955]
    pf_nsa = [8918, 2790, 1779]

    x2 = np.arange(len(pf_labels))
    w2 = 0.25
    ax2.bar(x2 - w2, pf_dense, w2, color=C_BASE, label="Dense BF16 (default, HBM-only)", zorder=3)
    ax2.bar(x2, pf_tph, w2, color=C_BLUE, label="Target-PHOTON lossless BF16 (.tpkv, HBM-only)", zorder=3)
    ax2.bar(x2 + w2, pf_nsa, w2, color=C_GOLD, label="NSA v2.4 C=8 (PCIe BF16 spill + 3-branch pf)", zorder=3)

    for i in range(len(pf_labels)):
        ax2.annotate(f"{pf_dense[i]:,}", (x2[i] - w2, pf_dense[i]), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.6, color=TEXT)
        ax2.annotate(f"{pf_tph[i]:,}", (x2[i], pf_tph[i]), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
        delta_dense = 100.0 * (pf_nsa[i] - pf_dense[i]) / pf_dense[i]
        ax2.annotate(f"{pf_nsa[i]:,}\n({delta_dense:+.0f}%)", (x2[i] + w2, pf_nsa[i]), xytext=(2, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_GOLD)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(pf_labels, fontsize=8.6)
    ax2.set_ylim(0, 13400)
    ax2.set_ylabel("Cold Prefill Throughput (tok/s, 180 W)", fontsize=9.0)
    ax2.set_title("2. Cold Prefill Tradeoff (Why Dense / TPH Stay Relevant)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.6)
    ax2.text(
        0.97, 0.56,
        "NSA cold prefill is -17% to -23% vs Dense\n"
        "(-40% vs TPH at 1M) due to PCIe BF16\n"
        "host spill + 3-branch Quest/sparse prefill.\n"
        "Warm multi-turn hits 99.99% (0.77-1.56s TTFT).",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.5,
        color=TEXT, bbox=dict(boxstyle="round,pad=0.38", facecolor=BG, edgecolor=C_CORAL, alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Left): 524K & 1.00M Long-Context Decode Speed
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "y")
    ctx_labels = ["524K\nT1 Needle", "524K\nT2 Warm", "1.00M\nT1 Needle", "1.00M\nT2 Warm", "8x1.00M\nc=8 Agg"]
    dense_dec = [164.7, 111.5, 114.9, 71.6, 0.0]
    tph_dec = [195.8, 129.7, 140.3, 92.5, 0.0]
    nsa_dec = [186.3, 110.5, 176.4, 83.9, 212.3]

    x3 = np.arange(len(ctx_labels))
    w3 = 0.26
    ax3.bar(x3 - w3, dense_dec, w3, color=C_BASE, label="Dense BF16 (32 MiB/pg)", zorder=3)
    ax3.bar(x3, tph_dec, w3, color=C_BLUE, label="Target-PHOTON lossless BF16 (21.5 MiB/pg)", zorder=3)
    ax3.bar(x3 + w3, nsa_dec, w3, color=C_GOLD, label="NSA Paged-KV v2.4 C=8 (4.0 MiB/pg, 8x)", zorder=3)

    ax3.text(x3[4] - w3, 8, "OOM", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_CORAL, rotation=90)
    ax3.text(x3[4], 8, "OOM", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_CORAL, rotation=90)

    nsa_specs = [
        ("186", (6, 4)),
        ("111", (4, 4)),
        ("176\n+53.5%", (2, 5)),
        ("84\n+17.2%", (10, 10)),
        ("212\n8/8 PASS", (0, 5)),
    ]
    for i, (val, (note, offs)) in enumerate(zip(nsa_dec, nsa_specs)):
        ax3.annotate(
            note, (x3[i] + w3, val),
            xytext=offs, textcoords="offset points",
            ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_GOLD, zorder=6,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(ctx_labels, fontsize=8.5)
    ax3.set_ylim(0, 275)
    ax3.set_ylabel("Speculative Decode (tok/s, WiSE70 B=16, 180 W)", fontsize=8.8)
    ax3.set_title("3. 524K & 1.00M Speculative Decode (WiSE70 B=16, 1x 80 GiB)", fontsize=10.6, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel 4 (Bottom-Right): Full Qualification Scorecard
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "x")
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
    y4 = np.arange(len(q_labels))
    h4 = 0.34

    ax4.barh(y4 - h4 / 2, q_dense, height=h4, color=C_BASE, label="Dense BF16 (0/8K greedy diffs)", zorder=3)
    ax4.barh(y4 + h4 / 2, q_nsa, height=h4, color=C_GREEN, label="NSA v2.4 C=8 (12.5/10k PASS)", zorder=3)

    ax4.text(3.0, y4[5] - h4 / 2, "OOM (~256 GiB KV)", va="center", ha="left",
             fontsize=7.6, fontweight="bold", color=C_CORAL)

    for i, val in enumerate(q_nsa):
        tag = "9/12 (parity)" if i == 3 else "100%"
        ax4.text(val + 1.8, y4[i] + h4 / 2, tag, va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_GREEN)

    ax4.set_yticks(y4)
    ax4.set_yticklabels(q_labels, fontsize=8.2)
    ax4.invert_yaxis()
    ax4.set_ylim(5.8, -1.15)
    ax4.set_xlim(0, 130)
    ax4.set_xticks([0, 25, 50, 75, 100])
    ax4.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax4.set_xlabel("Pass Rate (%) across Gates 1-4", fontsize=9.0)
    ax4.set_title("4. Quality & Invariance Parity (180 W)", fontsize=11.0, fontweight="bold", pad=10)
    ax4.legend(loc="upper center", ncol=2, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.4)

    fig.text(
        0.5, 0.036,
        "Short-ctx WiSE70 B=16 spec decode (slots=16, 1M max-len, 180 W): c=1 521.7/342.3/220.9 | c=8 1,805.1/964.5/862.4 | c=16 2,555.1/1,375.6/1,259.9 tok/s  |  <1024: 5/5 bit-exact",
        ha="center", fontsize=8.5, color=MUTED,
    )
    fig.text(
        0.5, 0.015,
        "Mode guide: Dense BF16 = default / riser-safe / bit-exact  |  --kv-fp8 = 2x HBM riser-safe  |  --target-photon = fastest 1M cold prefill  |  --nsa-paged-kv = 8x-16x HBM on PCIe x16 + high-RAM hosts",
        ha="center", fontsize=8.5, fontweight="bold", color=TEXT,
    )

    for ext in ("png", "svg"):
        out = OUT_DIR / f"bench-nsa-paged-kv.{ext}"
        fig.savefig(out, dpi=220, facecolor=BG)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build_chart()
