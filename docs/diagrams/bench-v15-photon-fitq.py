#!/usr/bin/env python3
"""Generate dark-theme v1.5 / FITQ v1.0.3 + WiSE70 + PHOTON performance chart."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# GitHub-dark palette matching benchmarks.py
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BORDER = "#30363d"

C_BASE = "#6e7681"     # muted gray (E00 / baseline)
C_BLUE = "#58a6ff"     # cool blue (v103-opt / Full Global)
C_VIOLET = "#a371f7"   # violet (v103-df16-opt WiSE70)
C_GOLD = "#f0b429"     # amber gold (v103-df16-kopt 180W winner)
C_GREEN = "#3fb950"    # emerald green (PHOTON C=8 / Stock ref)
C_CORAL = "#f85149"    # subtle dashed ref (250W prev)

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
    fig = plt.figure(figsize=(17.2, 6.9), dpi=220)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.20, 0.96, 1.06], wspace=0.33,
        left=0.048, right=0.985, top=0.80, bottom=0.145,
    )

    fig.suptitle(
        "Inkling-2-Mini on 1x CMP 170HX (180 W): FITQ v1.0.3 + WiSE70 B=16 + Kernel Opts & PHOTON C=8",
        fontsize=14.8, fontweight="bold", color=TEXT, y=0.945,
    )
    fig.text(
        0.5, 0.892,
        "Solo-chassis verified benchmarks (80 GiB 1728 MHz HBM, 180 W air-cooled) | Lossless quality gates: Easy-54 54/54, CORE6 5/6 (37/38), 0/9,600 PHOTON diffs",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel 1: FITQ v1.0.3-selfcalib Decode Hill-Climb (180 W, GPU 3)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "y")
    labels = ["c=1\nStruct", "c=8\nCode", "c=8\nProse", "c=8\nStruct", "c=16\nStruct\n(16x128K)"]
    e00 = [336.8, 541.2, 574.3, 1004.0, 0.0]
    v_opt = [381.6, 652.8, 765.8, 1261.3, 1520.7]
    v_df16 = [394.8, 711.2, 738.8, 1255.4, 1621.5]
    v_kopt = [421.7, 753.3, 800.1, 1337.2, 1785.1]

    x = np.arange(len(labels))
    w = 0.19
    b0 = ax1.bar(x - 1.5 * w, e00, w, color=C_BASE, label="E00 Baseline (420bd93, 64G)", zorder=3)
    b1 = ax1.bar(x - 0.5 * w, v_opt, w, color=C_BLUE, label="v103-opt (TOK=16 MoE)", zorder=3)
    b2 = ax1.bar(x + 0.5 * w, v_df16, w, color=C_VIOLET, label="v103-df16-opt (WiSE70 B=16)", zorder=3)
    b3 = ax1.bar(x + 1.5 * w, v_kopt, w, color=C_GOLD, label="v103-df16-kopt (Graphs+Fused)", zorder=3)

    # Peak markers cleanly placed above bars with zero overlap
    ax1.scatter([x[3] + 1.5 * w, x[4] + 1.5 * w], [1448.2, 1875.2],
                color=TEXT, s=20, zorder=5, marker="^")

    for i, val in enumerate(v_kopt):
        if i == 3:
            ax1.annotate(
                "1,337\n(pk 1,448)", (x[i] + 1.5 * w, 1448.2),
                xytext=(0, 6), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_GOLD, zorder=6,
            )
        elif i == 4:
            ax1.annotate(
                "1,785\n(pk 1,875)", (x[i] + 1.5 * w, 1875.2),
                xytext=(-2, 6), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_GOLD, zorder=6,
            )
        else:
            ax1.annotate(
                f"{val:,.0f}", (x[i] + 1.5 * w, val),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=C_GOLD, zorder=6,
            )

    # Reference line for old 250W c=16 median (1,830.2), cleanly to the left of the gold bar
    ax1.hlines(1830.2, x[4] - 0.36, x[4] + 0.06, colors=C_CORAL, linestyles=":", lw=1.4, zorder=4)
    ax1.text(x[4] - 0.38, 1830.2, "old 250W\n1,830", ha="right", va="center", fontsize=7.3, color=C_CORAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, 2240)
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.2)
    ax1.set_title("FITQ 4.70 bpw v1.0.3 Decode Progression (180 W)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.7)

    # ------------------------------------------------------------------
    # Panel 2: Easy-54 Coding Agent Throughput (54/54 Lossless)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "x")
    e54_labels = [
        "FITQ v1.0.0\n(54/54 · 151.6s)",
        "v103-opt\n(54/54 · 109.9s)",
        "v103-df16-opt\n(54/54 · 106.9s)",
        "v103-df16-kopt\n(54/54 · 89.5s)",
        "inkling-cmp-engine\nStock NVFP4\n(53.7/54 · 82.3s)",
    ]
    e54_rates = [21.37, 29.49, 30.32, 36.19, 39.10]
    e54_cols = [C_BASE, C_BLUE, C_VIOLET, C_GOLD, C_GREEN]
    y2 = np.arange(len(e54_labels))

    bars2 = ax2.barh(y2, e54_rates, height=0.58, color=e54_cols, zorder=3)
    for bar, rate, col in zip(bars2, e54_rates, e54_cols):
        ax2.text(
            rate + 0.7, bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}/m", va="center", ha="left",
            fontsize=8.6, fontweight="bold", color=col if col != C_BASE else TEXT,
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(e54_labels, fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 50.0)
    ax2.set_xlabel("Tasks Passed per Minute (c=8, low reasoning)", fontsize=9.0)
    ax2.set_title("Easy-54 End-to-End Coding Suite (180 W)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.text(
        0.97, 0.96,
        "v1.0.3-selfcalib vs v1.0.0:\n-21% med KL (72/84 wins)\ndPPL +0.04% | CORE6 5/6",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.5,
        color=TEXT, bbox=dict(boxstyle="round,pad=0.36", facecolor=BG, edgecolor=BORDER, alpha=0.94),
    )

    # ------------------------------------------------------------------
    # Panel 3: Target-Anchored PHOTON C=8 Long-Context Drafter (256K)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "y")
    p_labels = ["4x256K", "8x256K", "10x256K", "12x256K", "16x131K"]
    full_g = [555.4, 527.5, 570.2, 0.0, 885.2]
    ph_c8 = [562.6, 536.0, 630.1, 546.1, 904.9]
    x3 = np.arange(len(p_labels))
    w3 = 0.34

    ax3.bar(x3 - w3 / 2, full_g, w3, color=C_BLUE, label="Full Global s3_l13 (2.03 GiB KV)", zorder=3)
    ax3.bar(x3 + w3 / 2, ph_c8, w3, color=C_GREEN, label="PHOTON C=8 (0.254 GiB KV, 8x less)", zorder=3)

    # Annotate OOM on 12x256K baseline
    ax3.text(x3[3] - w3 / 2, 26, "OOM", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color=C_CORAL, rotation=90)

    deltas = ["+1.3%", "+1.6%", "+10.5%\n3.21x draft", "Unlocked!", "+2.2%"]
    for i, (val, dl) in enumerate(zip(ph_c8, deltas)):
        ax3.annotate(
            f"{val:.0f}\n{dl}", (x3[i] + w3 / 2, val),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_GREEN,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(p_labels, fontsize=8.6)
    ax3.set_ylim(0, 1100)
    ax3.set_ylabel("Aggregate Speculative Throughput (tok/s)", fontsize=9.2)
    ax3.set_title("inkling-cmp-engine: Target-Anchored PHOTON C=8", fontsize=10.8, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.7)

    fig.text(
        0.5, 0.025,
        "GPU 1 (64 GiB 1458 MHz, 180 W) v103-df16-kopt: c=1 398/281/237 | c=8 1,363/710/756 | 4K/32K prefill 9,471/9,157 tok/s  |  1M context (2x1M, --prompt-cache-gib 32): 100% needle PASS",
        ha="center", fontsize=8.6, color=MUTED,
    )

    for ext in ("png", "svg"):
        out = OUT_DIR / f"bench-v15-photon-fitq.{ext}"
        fig.savefig(out, dpi=220, facecolor=BG)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build_chart()
