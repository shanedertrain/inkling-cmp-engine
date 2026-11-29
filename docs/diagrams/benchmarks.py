#!/usr/bin/env python3
"""Generate publication-grade dark-theme benchmark charts for inkling-cmp-engine README."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "docs/benchmarks/2026-11-28-ff-unlock-adaptive.json"
OUT_DIR = Path(__file__).resolve().parent

data = json.loads(SUMMARY.read_text())

# GitHub-dark friendly palette
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BORDER = "#30363d"

C_CONFIGB = "#6e7681"   # muted gray
C_V10_70  = "#58a6ff"   # cool blue (70 SM v1.0 140W)
C_FF_140  = "#3fb950"   # emerald green (FF-unlock 140W)
C_FF_180  = "#f0b429"   # amber gold (FF-unlock 180W)
C_80G     = "#f0b429"
C_64G     = "#a371f7"   # violet accent for 64G / FP8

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
    "font.size": 10,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(True, axis="y", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)


# =============================================================================
# Chart 1: Decode Scaling (n=1,2,4,8 across categories) + 8-GPU Fleet Breakdown
# =============================================================================
def build_decode_chart():
    fig = plt.figure(figsize=(15.5, 7.6), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.26,
                          left=0.055, right=0.98, top=0.86, bottom=0.09)

    fig.suptitle(
        "Inkling-2-Mini Decode Performance on FF-Unlocked CMP 170HX (v1.4.0, DFlash2)",
        fontsize=15.5, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.text(
        0.5, 0.912,
        "MiaAI-Lab T=0 protocol (400-tok cap) · 8-card heterogeneous fleet (6× 80 GiB 106–124 SM + 2× 64 GiB 126–128 SM) · 140 W vs 180 W",
        ha="center", fontsize=10.5, color=MUTED,
    )

    # Top row: 3 panels (Structured, Code, Prose) showing single-card scaling n=1,2,4,8
    # Baseline reference values from README (6D/67 midpoint on 70-SM CMP 170HX @ 140W)
    ref_cfgb = {
        "structured": [281.9, 421.1, 660.0, 984.7],
        "code":       [176.8, 303.6, 369.5, 559.6],
        "prose":      [110.5, 171.8, 272.4, 407.7],
    }
    ref_v10 = {
        "structured": [353.2, 538.6, 732.8, 1015.4],
        "code":       [223.1, 328.5, 438.6, 593.3],
        "prose":      [144.5, 229.8, 341.3, 491.5],
    }

    ns = [1, 2, 4, 8]
    x = np.arange(len(ns))
    cats = [("structured", "Structured Output"), ("code", "Python Code"), ("prose", "Technical Prose")]

    def fleet_avg_and_max(cap, cat):
        avgs, maxs = [], []
        for n in ns:
            vals = [data["mia"][cap][str(g)]["metrics"][f"n{n}_{cat}"]["agg"] for g in range(8)]
            avgs.append(sum(vals) / len(vals))
            maxs.append(max(vals))
        return avgs, maxs

    for idx, (cat, title) in enumerate(cats):
        ax = fig.add_subplot(gs[0, idx])
        style_ax(ax)

        avg140, _ = fleet_avg_and_max("140w", cat)
        avg180, max180 = fleet_avg_and_max("180w", cat)

        ax.plot(x, ref_cfgb[cat], color=C_CONFIGB, ls="--", marker="o", lw=1.8, ms=5,
                label="vLLM Config B (70 SM, 140 W)")
        ax.plot(x, ref_v10[cat], color=C_V10_70, ls="-.", marker="s", lw=2.0, ms=5.5,
                label="Engine v1.0 DSpark (70 SM, 140 W)")
        ax.plot(x, avg140, color=C_FF_140, ls="-", marker="^", lw=2.4, ms=6.5,
                label="v1.4.0 FF-Unlock (140 W avg)")
        ax.plot(x, avg180, color=C_FF_180, ls="-", marker="D", lw=2.8, ms=6.8,
                label="v1.4.0 FF-Unlock (180 W avg)")

        # Annotate 180W (above) and 140W (cleanly offset above/right or below)
        ymax = max(avg180) * 1.24
        ax.set_ylim(0, ymax)
        for xi, (y140, y180, yb) in enumerate(zip(avg140, avg180, ref_cfgb[cat])):
            ax.annotate(f"{y180:.0f}", (xi, y180), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9.2, fontweight="bold", color=C_FF_180)
            if xi in (0, 3):
                # Place 140W label cleanly inside the green-gold gap at n=8, and slightly right/below at n=1
                off = (14, -14) if xi == 0 else (-2, 8)
                ax.annotate(f"{y140:.0f}", (xi, y140), xytext=off, textcoords="offset points",
                            ha="center", fontsize=8.5, fontweight="bold", color=C_FF_140,
                            bbox=dict(boxstyle="round,pad=0.14", fc=PANEL, ec="none", alpha=0.85))
            if xi == 3:
                mult = y180 / yb
                ax.annotate(f"{mult:.2f}× vs Config B", (xi, y180), xytext=(-10, 22),
                            textcoords="offset points", ha="right", fontsize=8.3,
                            color=TEXT, bbox=dict(boxstyle="round,pad=0.22", fc="#21262d", ec=C_FF_180, lw=0.8))

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"n={n}" for n in ns], fontsize=9.5)
        if idx == 0:
            ax.set_ylabel("Aggregate tok/s (1 card)", fontsize=10)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.0)

    # Bottom-left (span 2 cols): Per-card 8-GPU heterogeneous fleet @ n=8 (140W vs 180W)
    ax_fleet = fig.add_subplot(gs[1, :2])
    style_ax(ax_fleet)

    gpus = list(range(8))
    labels = []
    v140_n8, v180_n8 = [], []
    for g in gpus:
        info = data["mia"]["180w"][str(g)]
        labels.append(f"GPU {g}\n{info['sm']} SM · {info['vram_gib']}G")
        v140_n8.append(data["mia"]["140w"][str(g)]["metrics"]["n8_structured"]["agg"])
        v180_n8.append(info["metrics"]["n8_structured"]["agg"])

    gx = np.arange(8)
    w = 0.37
    b140 = ax_fleet.bar(gx - w/2, v140_n8, width=w, color=C_FF_140, alpha=0.88, label="140 W cap (8-card sum: 10,287 tok/s)")
    b180 = ax_fleet.bar(gx + w/2, v180_n8, width=w, color=C_FF_180, alpha=0.95, label="180 W cap (8-card sum: 13,638 tok/s · +32.6%)")

    # Highlight 64 GiB cards subtly with hatching on 180W bar
    for g in (4, 6):
        b180[g].set_edgecolor(C_64G)
        b180[g].set_linewidth(1.8)

    for rect, val in zip(b140, v140_n8):
        ax_fleet.text(rect.get_x() + rect.get_width()/2, val + 22, f"{val:.0f}",
                      ha="center", va="bottom", fontsize=7.8, color=C_FF_140)
    for rect, val in zip(b180, v180_n8):
        ax_fleet.text(rect.get_x() + rect.get_width()/2, val + 22, f"{val:.0f}",
                      ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_FF_180)

    ax_fleet.set_ylim(0, 2260)
    ax_fleet.set_xticks(gx)
    ax_fleet.set_xticklabels(labels, fontsize=8.5)
    ax_fleet.set_ylabel("n=8 Structured tok/s", fontsize=10)
    ax_fleet.set_title("Per-Card Silicon Lottery & Power Scaling (n=8 Structured · violet border = 64 GiB 8-FBP)",
                       fontsize=11, fontweight="bold", pad=8)
    ax_fleet.legend(loc="upper center", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.5, ncol=2)

    # Bottom-right (1 col): 8-GPU Cluster Totals (n=8 x 8 = 64 streams) & 180W efficiency note
    ax_sum = fig.add_subplot(gs[1, 2])
    style_ax(ax_sum)

    sum_cats = ["Structured", "Code", "Prose"]
    s_keys = ["n8_structured", "n8_code", "n8_prose"]
    s140 = [sum(data["mia"]["140w"][str(g)]["metrics"][k]["agg"] for g in range(8)) for k in s_keys]
    s180 = [sum(data["mia"]["180w"][str(g)]["metrics"][k]["agg"] for g in range(8)) for k in s_keys]
    sx = np.arange(3)
    bw = 0.35

    r1 = ax_sum.bar(sx - bw/2, [v/1000 for v in s140], width=bw, color=C_FF_140, alpha=0.88, label="140 W (1,120 W GPUs)")
    r2 = ax_sum.bar(sx + bw/2, [v/1000 for v in s180], width=bw, color=C_FF_180, alpha=0.95, label="180 W (1,440 W GPUs)")

    for rect, v in zip(r1, s140):
        ax_sum.text(rect.get_x() + rect.get_width()/2, v/1000 + 0.25, f"{v/1000:.2f}K",
                    ha="center", va="bottom", fontsize=8.5, color=C_FF_140)
    for rect, v, v0 in zip(r2, s180, s140):
        pct = (v / v0 - 1) * 100
        ax_sum.text(rect.get_x() + rect.get_width()/2, v/1000 + 0.25, f"{v/1000:.2f}K\n(+{pct:.0f}%)",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_FF_180)

    ax_sum.set_ylim(0, 16.5)
    ax_sum.set_xticks(sx)
    ax_sum.set_xticklabels(sum_cats, fontsize=9.5)
    ax_sum.set_ylabel("8-Card Cluster tok/s (thousands)", fontsize=10)
    ax_sum.set_title("8-Card Cluster Goodput (64 Streams)\nSuper-linear +33% gain for +28.6% W", fontsize=10.5, fontweight="bold", pad=8)
    ax_sum.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.2)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"bench-decode-scaling.{ext}", dpi=200, facecolor=BG)
    plt.close(fig)


# =============================================================================
# Chart 2: Cold Prefill Curve (4K..120K) + Hardware-Adaptive KV Cache Capacity
# =============================================================================
def build_prefill_kv_chart():
    fig, (ax_pf, ax_kv) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200,
                                       gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.24,
                                                    "left": 0.06, "right": 0.975, "top": 0.82, "bottom": 0.14})

    fig.suptitle(
        "Cold Prefill Scaling (4K–120K) & Hardware-Adaptive Auto-Sized KV Capacity",
        fontsize=15, fontweight="bold", color=TEXT, y=0.945,
    )
    fig.text(
        0.5, 0.888,
        "GPU 7 (124 SM, 80 GiB, chunk=8192, prof=0) vs 70-SM baselines · Auto-sized KV pages across 40–96 GiB CMP 170HX silicon outcomes",
        ha="center", fontsize=10.2, color=MUTED,
    )

    # Left panel: Cold prefill curve
    style_ax(ax_pf)
    ctxs = ["4096", "8192", "16384", "32768", "65536", "122880"]
    ctx_labels = ["4K", "8K", "16K", "32K", "64K", "120K"]
    x = np.arange(len(ctxs))

    pf_cfgb = [5745, 5480, 5277, 4880, 4187, 3307]
    pf_v10  = [7621, 7302, 7048, 6646, 5976, 5056]
    pf_140  = [data["prefill_g7"]["140w"][c]["tok_per_s"] for c in ctxs]
    pf_180  = [data["prefill_g7"]["180w"][c]["tok_per_s"] for c in ctxs]
    ttft_180 = [data["prefill_g7"]["180w"][c]["seconds"] for c in ctxs]

    ax_pf.plot(x, [v/1000 for v in pf_cfgb], color=C_CONFIGB, ls="--", marker="o", lw=1.9, ms=5.5,
               label="vLLM Config B (70 SM, 140 W)")
    ax_pf.plot(x, [v/1000 for v in pf_v10], color=C_V10_70, ls="-.", marker="s", lw=2.0, ms=5.5,
               label="Engine v1.0 (70 SM, 140 W)")
    ax_pf.plot(x, [v/1000 for v in pf_140], color=C_FF_140, ls="-", marker="^", lw=2.5, ms=6.8,
               label="v1.4.0 (124 SM 80G, 140 W)")
    ax_pf.plot(x, [v/1000 for v in pf_180], color=C_FF_180, ls="-", marker="D", lw=2.9, ms=7.2,
               label="v1.4.0 (124 SM 80G, 180 W · +40–44%)")

    for xi, (y140, y180, t180, yb) in enumerate(zip(pf_140, pf_180, ttft_180, pf_cfgb)):
        ax_pf.annotate(f"{y180/1000:.2f}K\n({t180:.2f}s)" if t180 < 10 else f"{y180/1000:.2f}K\n({t180:.1f}s)",
                       (xi, y180/1000), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=8.3, fontweight="bold", color=C_FF_180)
        ax_pf.annotate(f"{y140/1000:.2f}K", (xi, y140/1000), xytext=(0, 8),
                       textcoords="offset points", ha="center", fontsize=8.1, fontweight="bold", color=C_FF_140)

    # Callout box for 4x45K long-ctx decode + 120K speedup
    ax_pf.text(
        0.025, 0.045,
        "4×45K spec-decode (GPU 7):  140 W = 785 rows/s (40.8 ms)  →  180 W = 1,114 rows/s (28.3 ms, +42.0%, 58 °C)\n"
        "120K cold prefill @ 180 W:  7,657 tok/s (16.05 s TTFT)  =  2.32× faster than vLLM Config B",
        transform=ax_pf.transAxes, fontsize=8.3, color=TEXT,
        bbox=dict(boxstyle="round,pad=0.38", fc="#0d1117", ec=BORDER, lw=1.0),
    )

    ax_pf.set_ylim(0, 16.4)
    ax_pf.set_xticks(x)
    ax_pf.set_xticklabels(ctx_labels, fontsize=9.8)
    ax_pf.set_xlabel("Cold Prompt Context Length (tokens)", fontsize=10)
    ax_pf.set_ylabel("Prefill Throughput (K tok/s)", fontsize=10)
    ax_pf.set_title("Cold Prompt Prefill (1 Card, 0 Prefix Cache Hits)", fontsize=11.5, fontweight="bold", pad=10)
    ax_pf.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.3)

    # Right panel: Auto-sized KV cache capacity by VRAM tier (40 / 48 / 64 / 80 / 96 GiB)
    style_ax(ax_kv)
    tiers = [40, 48, 64, 80, 96]
    bf16_pages = [288, 512, 960, 1408, 1856]
    fp8_pages  = [512, 912, 1728, 2528, 3328]
    bf16_mtok = [p * 1024 / 1e6 for p in bf16_pages]
    fp8_mtok  = [p * 1024 / 1e6 for p in fp8_pages]

    tx = np.arange(len(tiers))
    bw = 0.36
    b_bf = ax_kv.bar(tx - bw/2 - 0.02, bf16_mtok, width=bw, color=C_FF_140, alpha=0.92,
                     label="Default Lossless BF16 KV (~2.3 GiB headroom)")
    b_fp = ax_kv.bar(tx + bw/2 + 0.02, fp8_mtok, width=bw, color=C_64G, alpha=0.92,
                     label="Opt-in --kv-fp8 (E4M3 global KV)")

    for rect, p, m in zip(b_bf, bf16_pages, bf16_mtok):
        ax_kv.text(rect.get_x() + rect.get_width()/2, m + 0.06, f"{m:.2f}M\n({p}p)",
                   ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_FF_140)
    for rect, p, m in zip(b_fp, fp8_pages, fp8_mtok):
        ax_kv.text(rect.get_x() + rect.get_width()/2, m + 0.06, f"{m:.2f}M\n({p}p)",
                   ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_64G)

    ax_kv.text(
        0.03, 0.68,
        "8-card cluster auto-sized total (6× 80G + 2× 64G):\n"
        "• BF16 lossless:  10,368 pages  =  10.62M cached tokens\n"
        "• --kv-fp8 mode:  18,624 pages  =  19.07M cached tokens",
        transform=ax_kv.transAxes, fontsize=8.4, color=TEXT,
        bbox=dict(boxstyle="round,pad=0.4", fc="#0d1117", ec=C_FF_140, lw=0.9),
    )

    ax_kv.set_ylim(0, 4.3)
    ax_kv.set_xticks(tx)
    ax_kv.set_xticklabels([f"{t} GiB" for t in tiers], fontsize=9.8)
    ax_kv.set_xlabel("Unlocked CMP 170HX VRAM Tier (ECC On, DFlash2, SLOTS=8)", fontsize=10)
    ax_kv.set_ylabel("Auto-Sized KV Pool (Million Tokens / Card)", fontsize=10)
    ax_kv.set_title("Hardware-Adaptive KV Pool Sizing (PAGES=auto)", fontsize=11.5, fontweight="bold", pad=10)
    ax_kv.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.4)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"bench-prefill-kv.{ext}", dpi=200, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    build_decode_chart()
    build_prefill_kv_chart()
    print("Generated bench-decode-scaling.{png,svg} and bench-prefill-kv.{png,svg}")
