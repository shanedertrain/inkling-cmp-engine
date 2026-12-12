#!/usr/bin/env python3
"""Generate dark-theme Speed vs Concurrency & Per-User Pareto comparison chart (180 W & 250 W)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BORDER = "#30363d"

C_B16    = "#3fb950"   # emerald green: inkling-cmp-engine B=16 + SLOTS=16 (NVFP4, 80G 124SM, 180W)
C_V14    = "#58a6ff"   # cool blue: inkling-cmp-engine v1.4.0 (NVFP4, SLOTS=8, 180W fleet avg)
C_KOPT   = "#f0b429"   # amber gold: FITQ v1.0.3 + WiSE70 kopt (80G 122SM, 180W)
C_W250   = "#c084fc"   # bright violet: FITQ v1.0.3 + WiSE70 pre-kopt (80G 122SM, 250W)
C_CFGB   = "#6e7681"   # muted gray: vLLM Config B (70 SM, 140W)
C_PEAK   = "#7ee787"   # bright mint accent for c=16 Derisked / s3_l13 peak callout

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


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(True, axis=grid_axis, alpha=0.52, zorder=0)
    ax.set_axisbelow(True)


# Verified single-card measurements (aggregate tok/s)
DATA = {
    "structured": {
        "title": "Structured Output",
        # GPU 2 (80G 124SM, lossless BF16 KV, WiSE70 B=16, SLOTS=16, 180W; GPU 3 c=1 = 560.9)
        "eng_b16":    ([1, 4, 8, 12, 16],     [534.1, 1151.3, 1801.0, 2163.8, 2470.4]),
        "eng_peak":   (16, 2624.1, "s3_l13: 2,624\nDerisk: 2,608"),
        "eng_v14":    ([1, 2, 4, 8],          [456.1, 699.8, 1109.2, 1704.8]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [421.7, 889.7, 1337.2, 1571.3, 1785.1]),
        "fitq_250":   ([1, 4, 8, 12, 16],     [445.3, 956.2, 1505.6, 1636.5, 1830.2]),
        "cfgb_140":   ([1, 2, 4, 8],          [281.9, 421.1, 660.0, 984.7]),
        "ymax_agg": 3080,
        "ymax_usr": 620,
        "xmax_par": 2920,
    },
    "code": {
        "title": "Code Generation",
        "eng_b16":    ([1, 4, 8, 12, 16],     [330.2, 665.0, 1038.8, 1230.9, 1441.2]),
        "eng_peak":   (16, 1444.1, "64G FP8: 1,444"),
        "eng_v14":    ([1, 2, 4, 8],          [309.9, 448.0, 667.4, 1009.5]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [296.6, 479.2, 753.3, 868.6, 954.5]),
        "fitq_250":   ([1, 4, 8, 12, 16],     [320.7, 507.7, 806.9, 960.1, 1090.1]),
        "cfgb_140":   ([1, 2, 4, 8],          [176.8, 303.6, 369.5, 559.6]),
        "ymax_agg": 1750,
        "ymax_usr": 415,
        "xmax_par": 1720,
    },
    "prose": {
        "title": "Technical Prose",
        "eng_b16":    ([1, 4, 8, 12, 16],     [235.6, 562.9, 891.0, 1105.1, 1284.2]),
        "eng_peak":   (16, 1332.4, "s3_l13: 1,332"),
        "eng_v14":    ([1, 2, 4, 8],          [212.7, 347.4, 557.5, 905.3]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [256.1, 518.0, 800.1, 956.5, 1066.3]),
        "fitq_250":   ([1, 4, 8, 12, 16],     [292.4, 529.7, 790.6, 1051.1, 1140.3]),
        "cfgb_140":   ([1, 2, 4, 8],          [110.5, 171.8, 272.4, 407.7]),
        "ymax_agg": 1620,
        "ymax_usr": 355,
        "xmax_par": 1560,
    },
}


def build_chart():
    fig = plt.figure(figsize=(17.0, 9.0), dpi=220)
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.08, 1.0], hspace=0.35, wspace=0.22,
        left=0.052, right=0.985, top=0.815, bottom=0.10,
    )

    fig.suptitle(
        "Inkling-2-Mini on 1x CMP 170HX (180 W vs 250 W): Native NVFP4 B=16 + SLOTS=16 vs FITQ v1.0.3",
        fontsize=14.6, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.text(
        0.5, 0.912,
        "Single-card aggregate throughput from c=1 to c=16 (top) and per-user speed vs aggregate Pareto frontier (bottom)",
        ha="center", fontsize=10.0, color=MUTED,
    )

    cats = ["structured", "code", "prose"]
    x_ticks = [1, 4, 8, 12, 16]

    handles_for_legend = []
    labels_for_legend = []

    for col, cat in enumerate(cats):
        cfg = DATA[cat]

        # ---------------- TOP ROW: Aggregate tok/s vs Concurrency ----------------
        ax = fig.add_subplot(gs[0, col])
        style_ax(ax, "y")

        l_cfgb, = ax.plot(*cfg["cfgb_140"], color=C_CFGB, ls="-.", marker="x", lw=1.6, ms=5.5,
                          label="vLLM Config B (70 SM, 140W)", zorder=2)
        l_kopt, = ax.plot(*cfg["kopt_180"], color=C_KOPT, ls="-",  marker="o", lw=2.2, ms=5.8,
                          label="FITQ v1.0.3 + WiSE70 kopt (80G, 180W)", zorder=4)
        l_w250, = ax.plot(*cfg["fitq_250"], color=C_W250, ls="--", marker="^", lw=2.1, ms=5.8,
                          label="FITQ v1.0.3 + WiSE70 pre-kopt (80G, 250W)", zorder=5)
        l_v14,  = ax.plot(*cfg["eng_v14"],  color=C_V14,  ls=":",  marker="s", lw=2.0, ms=5.0,
                          label="inkling-cmp-engine v1.4 (SLOTS=8, 180W)", zorder=4)
        l_b16,  = ax.plot(*cfg["eng_b16"],  color=C_B16,  ls="-",  marker="D", lw=2.9, ms=6.6,
                          label="inkling-cmp-engine B=16 + SLOTS=16 (BF16 KV, 180W)", zorder=7)

        if col == 0:
            handles_for_legend = [l_b16, l_v14, l_w250, l_kopt, l_cfgb]
            labels_for_legend = [h.get_label() for h in handles_for_legend]

        b16_x, b16_y = cfg["eng_b16"]
        kopt_x, kopt_y = cfg["kopt_180"]
        w250_x, w250_y = cfg["fitq_250"]
        px, py, plbl = cfg["eng_peak"]

        if cat == "structured":
            ax.annotate(f"{b16_y[0]:.0f}", (1, b16_y[0]), xytext=(2, 12), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=C_B16)
            ax.annotate(f"{b16_y[2]:,.0f}", (8, b16_y[2]), xytext=(-8, 12), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_B16)
            ax.scatter([px], [py], color=C_PEAK, marker="*", s=68, zorder=8)
            ax.annotate(plbl, (px, py), xytext=(-8, 9), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_PEAK)
            ax.annotate(f"180W: {b16_y[-1]:,.0f}", (16, b16_y[-1]), xytext=(-4, -18), textcoords="offset points",
                        ha="right", va="top", fontsize=8.3, fontweight="bold", color=C_B16)
            ax.annotate(f"250W FITQ: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(-4, 9), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=C_W250)
            ax.annotate(f"180W FITQ: {kopt_y[-1]:,.0f}", (16, kopt_y[-1]), xytext=(0, -18), textcoords="offset points",
                        ha="right", va="top", fontsize=7.5, fontweight="bold", color=C_KOPT)
        elif cat == "code":
            ax.annotate(f"{b16_y[0]:.0f}", (1, b16_y[0]), xytext=(2, 12), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=C_B16)
            ax.annotate(f"{b16_y[2]:,.0f}", (8, b16_y[2]), xytext=(-8, 12), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_B16)
            ax.annotate(f"180W: {b16_y[-1]:,.0f}\n(+51% vs FITQ)", (16, b16_y[-1]), xytext=(-4, 10),
                        textcoords="offset points", ha="right", va="bottom", fontsize=8.1, fontweight="bold", color=C_B16)
            ax.annotate(f"250W FITQ: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(4, 7), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=C_W250)
            ax.annotate(f"180W FITQ: {kopt_y[-1]:,.0f}", (16, kopt_y[-1]), xytext=(0, -16), textcoords="offset points",
                        ha="right", va="top", fontsize=7.5, fontweight="bold", color=C_KOPT)
        else:  # prose
            ax.annotate(f"{w250_y[0]:.0f}", (1, w250_y[0]), xytext=(2, 12), textcoords="offset points",
                        ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250)
            ax.annotate(f"{b16_y[2]:,.0f}", (8, b16_y[2]), xytext=(-8, 12), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_B16)
            ax.scatter([px], [py], color=C_PEAK, marker="*", s=64, zorder=8)
            ax.annotate(f"180W: {b16_y[-1]:,.0f}\n({plbl})", (px, py), xytext=(-6, 10), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.9, fontweight="bold", color=C_B16)
            ax.annotate(f"180W FITQ: {kopt_y[-1]:,.0f}", (16, kopt_y[-1]), xytext=(0, -15), textcoords="offset points",
                        ha="right", va="top", fontsize=7.5, fontweight="bold", color=C_KOPT)
            ax.annotate(f"250W FITQ: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(0, -45), textcoords="offset points",
                        ha="right", va="top", fontsize=7.5, fontweight="bold", color=C_W250,
                        arrowprops=dict(arrowstyle="-", color=C_W250, lw=0.75, alpha=0.85))

        ax.set_title(cfg["title"], fontsize=11.4, fontweight="bold", pad=8)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"c={c}" for c in x_ticks], fontsize=8.8)
        ax.set_xlim(0.3, 17.0)
        ax.set_ylim(0, cfg["ymax_agg"])
        if col == 0:
            ax.set_ylabel("Aggregate Decode (tok/s)", fontsize=9.6)

        # ---------------- BOTTOM ROW: Per-User Speed vs Aggregate Pareto ----------------
        ax2 = fig.add_subplot(gs[1, col])
        style_ax(ax2, "both")

        def plot_pareto(cs, aggs, **kw):
            per_u = [a / c for a, c in zip(aggs, cs)]
            ax2.plot(aggs, per_u, **kw)
            return per_u

        plot_pareto(*cfg["cfgb_140"], color=C_CFGB, ls="-.", marker="x", lw=1.5, ms=5.0, zorder=2)
        p_kopt = plot_pareto(*cfg["kopt_180"], color=C_KOPT, ls="-",  marker="o", lw=2.1, ms=5.5, zorder=4)
        p_w250 = plot_pareto(*cfg["fitq_250"], color=C_W250, ls="--", marker="^", lw=2.0, ms=5.5, zorder=5)
        plot_pareto(*cfg["eng_v14"],  color=C_V14,  ls=":",  marker="s", lw=1.9, ms=4.8, zorder=4)
        p_b16  = plot_pareto(*cfg["eng_b16"],  color=C_B16,  ls="-",  marker="D", lw=2.8, ms=6.2, zorder=7)

        # c=1 top-left marker
        if cat != "prose":
            ax2.annotate(f"c=1 ({p_b16[0]:.0f}/u)", (b16_y[0], p_b16[0]), xytext=(8, 4), textcoords="offset points",
                         ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=C_B16)
        else:
            ax2.annotate(f"c=1 ({p_w250[0]:.0f}/u)", (w250_y[0], p_w250[0]), xytext=(8, 4), textcoords="offset points",
                         ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250)

        # c=8 & c=16 on emerald B=16 frontier
        ax2.annotate(f"c=8 ({p_b16[2]:.0f}/u)", (b16_y[2], p_b16[2]), xytext=(4, 12), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_B16, zorder=8)
        ax2.annotate(f"c=16 ({p_b16[-1]:.0f}/u)", (b16_y[-1], p_b16[-1]), xytext=(4, 14), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_B16, zorder=8)

        # c=16 on 180W FITQ cleanly below
        ax2.annotate(f"FITQ 180W\nc=16 ({p_kopt[-1]:.0f}/u)", (kopt_y[-1], p_kopt[-1]),
                     xytext=(-4, -14), textcoords="offset points", ha="right", va="top",
                     fontsize=7.5, fontweight="bold", color=C_KOPT, zorder=8)

        ax2.text(
            0.97, 0.94, "Better: up & right", transform=ax2.transAxes,
            ha="right", va="top", fontsize=7.6, color=MUTED, style="italic",
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=BORDER, alpha=0.85),
        )

        ax2.set_xlim(0, cfg["xmax_par"])
        ax2.set_ylim(0, cfg["ymax_usr"])
        ax2.set_xlabel("Aggregate Throughput (tok/s)", fontsize=9.2)
        if col == 0:
            ax2.set_ylabel("Per-User Speed (tok/s / user)", fontsize=9.6)

    fig.legend(
        handles_for_legend, labels_for_legend,
        loc="upper center", bbox_to_anchor=(0.5, 0.89),
        ncol=3, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.2,
        columnspacing=1.2, handlelength=2.2,
    )

    fig.text(
        0.5, 0.014,
        "Notes: inkling-cmp-engine B=16 + SLOTS=16 measured on GPU 2 (80G 124 SM, lossless BF16 KV, WiSE70-BF16, --lookup 8, 180 W; GPU 3 122 SM: c=1 561/344/246, c=16 2,419/1,392/1,205).\n"
        "FITQ TensorFold measured on GPU 3 (80G 122 SM, int8 KV, WiSE70 B=16, no lookup; 250 W pre-kopt). Star markers show GPU 2 c=16 peaks (s3_l13 B=8 & Inkling-2-Mini-Derisked).",
        ha="center", fontsize=7.8, color=MUTED, linespacing=1.35,
    )

    for ext in ("png", "svg"):
        out = OUT_DIR / f"bench-speed-concurrency.{ext}"
        fig.savefig(out, dpi=220, facecolor=BG)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build_chart()
