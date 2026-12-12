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

C_ENGINE = "#3fb950"   # emerald green: inkling-cmp-engine v1.4.0 (180 W, NVFP4/MXFP8)
C_KOPT   = "#f0b429"   # amber gold: FITQ v1.0.3 + WiSE70 kopt (80 GiB, 180 W)
C_W250   = "#c084fc"   # bright violet: FITQ v1.0.3 + WiSE70 pre-kopt (80 GiB, 250 W)
C_E00    = "#58a6ff"   # cool blue: FITQ E00 baseline (420bd93, 64 GiB, 180 W)
C_CFGB   = "#6e7681"   # muted gray: vLLM Config B (70 SM, 140 W)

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
        "engine_180": ([1, 2, 4, 8],          [456.1, 699.8, 1109.2, 1704.8]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [421.7, 889.7, 1337.2, 1571.3, 1785.1]),
        "kopt_peak":  (16, 1875.2),
        "fitq_250":   ([1, 4, 8, 12, 16],     [445.3, 956.2, 1505.6, 1636.5, 1830.2]),
        "e00_180":    ([1, 4, 8],             [336.8, 565.0, 1004.0]),
        "cfgb_140":   ([1, 2, 4, 8],          [281.9, 421.1, 660.0, 984.7]),
        "ymax_agg": 2220,
        "ymax_usr": 535,
        "xmax_par": 2340,
    },
    "code": {
        "title": "Code Generation",
        "engine_180": ([1, 2, 4, 8],          [309.9, 448.0, 667.4, 1009.5]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [296.6, 479.2, 753.3, 868.6, 954.5]),
        "kopt_peak":  (16, 1000.6),
        "fitq_250":   ([1, 4, 8, 12, 16],     [320.7, 507.7, 806.9, 960.1, 1090.1]),
        "e00_180":    ([1, 4, 8],             [254.0, 354.0, 541.0]),
        "cfgb_140":   ([1, 2, 4, 8],          [176.8, 303.6, 369.5, 559.6]),
        "ymax_agg": 1300,
        "ymax_usr": 385,
        "xmax_par": 1440,
    },
    "prose": {
        "title": "Technical Prose",
        "engine_180": ([1, 2, 4, 8],          [212.7, 347.4, 557.5, 905.3]),
        "kopt_180":   ([1, 4, 8, 12, 16],     [256.1, 518.0, 800.1, 956.5, 1066.3]),
        "kopt_peak":  None,
        "fitq_250":   ([1, 4, 8, 12, 16],     [292.4, 529.7, 790.6, 1051.1, 1140.3]),
        "e00_180":    ([1, 4, 8],             [219.6, 385.0, 574.0]),
        "cfgb_140":   ([1, 2, 4, 8],          [110.5, 171.8, 272.4, 407.7]),
        "ymax_agg": 1360,
        "ymax_usr": 355,
        "xmax_par": 1500,
    },
}


def build_chart():
    fig = plt.figure(figsize=(16.8, 8.9), dpi=220)
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.06, 1.0], hspace=0.35, wspace=0.22,
        left=0.052, right=0.985, top=0.815, bottom=0.10,
    )

    fig.suptitle(
        "Inkling-2-Mini on 1x CMP 170HX (180 W vs 250 W): Decode Speed & Interactivity vs Concurrency",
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
        l_e00,  = ax.plot(*cfg["e00_180"],  color=C_E00,  ls=":",  marker="s", lw=1.9, ms=5.0,
                          label="FITQ E00 Baseline (420bd93, 64G, 180W)", zorder=3)
        l_w250, = ax.plot(*cfg["fitq_250"], color=C_W250, ls="--", marker="^", lw=2.3, ms=6.2,
                          label="FITQ v1.0.3 + WiSE70 pre-kopt (80G, 250W)", zorder=5)
        l_kopt, = ax.plot(*cfg["kopt_180"], color=C_KOPT, ls="-",  marker="o", lw=2.7, ms=6.6,
                          label="FITQ v1.0.3 + WiSE70 kopt (80G, 180W)", zorder=6)
        l_eng,  = ax.plot(*cfg["engine_180"], color=C_ENGINE, ls="-", marker="D", lw=2.6, ms=6.2,
                          label="inkling-cmp-engine v1.4 (NVFP4, 180W avg)", zorder=5)

        if col == 0:
            handles_for_legend = [l_eng, l_kopt, l_w250, l_e00, l_cfgb]
            labels_for_legend = [h.get_label() for h in handles_for_legend]

        eng_x, eng_y = cfg["engine_180"]
        kopt_x, kopt_y = cfg["kopt_180"]
        w250_x, w250_y = cfg["fitq_250"]

        # Clean, zero-overlap annotations tailored per category
        if cat == "structured":
            # c=1 top value
            ax.annotate(f"{eng_y[0]:.0f}", (1, eng_y[0]), xytext=(0, 14), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_ENGINE)
            # c=8 engine, 250W, 180W kopt
            ax.annotate(f"{eng_y[-1]:,.0f}", (8, eng_y[-1]), xytext=(-6, 8), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_ENGINE)
            ax.annotate(f"250W: {w250_y[2]:,.0f}", (8, w250_y[2]), xytext=(10, 18), textcoords="offset points",
                        ha="left", va="bottom", fontsize=7.7, fontweight="bold", color=C_W250,
                        arrowprops=dict(arrowstyle="-", color=C_W250, lw=0.7, alpha=0.75))
            ax.annotate(f"180W: {kopt_y[2]:,.0f}", (8, kopt_y[2]), xytext=(6, -14), textcoords="offset points",
                        ha="left", va="top", fontsize=7.7, fontweight="bold", color=C_KOPT)
            # c=16 peak + 250W + 180W kopt cleanly stacked with zero crossing
            px, py = cfg["kopt_peak"]
            ax.scatter([px], [py], color=TEXT, marker="^", s=24, zorder=7)
            ax.annotate(f"180W pk {py:,.0f}", (px, py), xytext=(0, 11), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=TEXT)
            ax.annotate(f"250W: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(-72, 12), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250,
                        arrowprops=dict(arrowstyle="-", color=C_W250, lw=0.8, alpha=0.85))
            ax.annotate(f"180W: {kopt_y[-1]:,.0f}", (16, kopt_y[-1]), xytext=(-2, -14), textcoords="offset points",
                        ha="right", va="top", fontsize=8.4, fontweight="bold", color=C_KOPT)

        elif cat == "code":
            ax.annotate(f"{w250_y[0]:.0f}", (1, w250_y[0]), xytext=(0, 12), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250)
            ax.annotate(f"{eng_y[-1]:,.0f}", (8, eng_y[-1]), xytext=(-6, 8), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_ENGINE)
            ax.annotate(f"250W: {w250_y[2]:,.0f}", (8, w250_y[2]), xytext=(6, 18), textcoords="offset points",
                        ha="left", va="bottom", fontsize=7.7, fontweight="bold", color=C_W250,
                        arrowprops=dict(arrowstyle="-", color=C_W250, lw=0.7, alpha=0.75))
            ax.annotate(f"180W: {kopt_y[2]:,.0f}", (8, kopt_y[2]), xytext=(6, -14), textcoords="offset points",
                        ha="left", va="top", fontsize=7.7, fontweight="bold", color=C_KOPT)
            px, py = cfg["kopt_peak"]
            ax.scatter([px], [py], color=TEXT, marker="^", s=22, zorder=7)
            ax.annotate(f"250W: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(-2, 10), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.3, fontweight="bold", color=C_W250)
            ax.annotate(f"180W: {kopt_y[-1]:,.0f}\n(pk {py:,.0f})", (16, kopt_y[-1]), xytext=(-2, -12),
                        textcoords="offset points", ha="right", va="top", fontsize=8.0, fontweight="bold", color=C_KOPT)

        else:  # prose
            ax.annotate(f"{w250_y[0]:.0f}", (1, w250_y[0]), xytext=(0, 12), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250)
            ax.annotate(f"{eng_y[-1]:,.0f}", (8, eng_y[-1]), xytext=(-6, 8), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=C_ENGINE)
            ax.annotate(f"180W: {kopt_y[2]:,.0f}", (8, kopt_y[2]), xytext=(7, -12), textcoords="offset points",
                        ha="left", va="top", fontsize=7.7, fontweight="bold", color=C_KOPT)
            ax.annotate(f"250W: {w250_y[-1]:,.0f}", (16, w250_y[-1]), xytext=(-2, 10), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8.3, fontweight="bold", color=C_W250)
            ax.annotate(f"180W: {kopt_y[-1]:,.0f}", (16, kopt_y[-1]), xytext=(-2, -13), textcoords="offset points",
                        ha="right", va="top", fontsize=8.3, fontweight="bold", color=C_KOPT)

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

        plot_pareto(*cfg["cfgb_140"],   color=C_CFGB,   ls="-.", marker="x", lw=1.5, ms=5.0, zorder=2)
        plot_pareto(*cfg["e00_180"],    color=C_E00,    ls=":",  marker="s", lw=1.8, ms=4.8, zorder=3)
        p_w250 = plot_pareto(*cfg["fitq_250"],   color=C_W250,   ls="--", marker="^", lw=2.2, ms=5.8, zorder=5)
        p_kopt = plot_pareto(*cfg["kopt_180"],   color=C_KOPT,   ls="-",  marker="o", lw=2.6, ms=6.2, zorder=6)
        p_eng  = plot_pareto(*cfg["engine_180"], color=C_ENGINE, ls="-",  marker="D", lw=2.5, ms=6.0, zorder=5)

        # Clean concurrency callouts on Pareto curves (zero line collision)
        # c=1 top-left point
        if cat == "structured":
            ax2.annotate("c=1", (eng_y[0], p_eng[0]), xytext=(8, 4), textcoords="offset points",
                         ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=C_ENGINE)
        else:
            ax2.annotate("c=1", (w250_y[0], p_w250[0]), xytext=(8, 2), textcoords="offset points",
                         ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=C_W250)

        # c=8 on engine (highest interactivity at high throughput)
        ax2.annotate(
            f"c=8 ({p_eng[-1]:.0f}/u)", (eng_y[-1], p_eng[-1]),
            xytext=(0, 10), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_ENGINE, zorder=8,
        )

        # c=16 on 250W (cleanly to the right/above-right in open space) and 180W kopt (cleanly below)
        ax2.annotate(
            f"250W\nc=16 ({p_w250[-1]:.0f}/u)", (w250_y[-1], p_w250[-1]),
            xytext=(10, 14), textcoords="offset points",
            ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=C_W250, zorder=8,
            arrowprops=dict(arrowstyle="-", color=C_W250, lw=0.75, alpha=0.8),
        )
        ax2.annotate(
            f"180W c=16 ({p_kopt[-1]:.0f}/u)", (kopt_y[-1], p_kopt[-1]),
            xytext=(-4, -15), textcoords="offset points",
            ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_KOPT, zorder=8,
        )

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
        ncol=5, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.3,
        columnspacing=1.15, handlelength=2.2,
    )

    fig.text(
        0.5, 0.022,
        "Notes: inkling-cmp-engine v1.4.0 uses MiaAI-Lab T=0 (400-tok cap, DFlash2-Global + --lookup 8, 8-card fleet avg). "
        "FITQ TensorFold uses bench_speed.py T=0 (8x256K for c=1..8, 16x128K for c=12,16; no lookup; 180W 16x128K c=8 kopt = 1,421 / 735 / 767; 250W measured pre-kopt).",
        ha="center", fontsize=8.0, color=MUTED,
    )

    for ext in ("png", "svg"):
        out = OUT_DIR / f"bench-speed-concurrency.{ext}"
        fig.savefig(out, dpi=220, facecolor=BG)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build_chart()
