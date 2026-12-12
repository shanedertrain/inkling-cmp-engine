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
# Chart 2: Cold Prefill Scaling (4K..1M, 140-250 W) + Adaptive KV Capacity
# =============================================================================
def build_prefill_kv_chart():
    fig, (ax_pf, ax_kv) = plt.subplots(
        1, 2, figsize=(16.6, 6.2), dpi=220,
        gridspec_kw={"width_ratios": [1.34, 0.96], "wspace": 0.21,
                     "left": 0.055, "right": 0.98, "top": 0.815, "bottom": 0.13},
    )

    fig.suptitle(
        "Cold Prefill Scaling (4K–1M Context, 140–250 W) & Hardware-Adaptive KV Capacity",
        fontsize=14.6, fontweight="bold", color=TEXT, y=0.952,
    )
    fig.text(
        0.5, 0.895,
        "1x FF-unlocked CMP 170HX · Native NVFP4/MXFP8 (4K–1.02M, lossless BF16 & FP8 KV) & Companion FITQ v1.0.3 (4K–1.00M) · Auto-sized KV (40–96 GiB)",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # Consistent palette with bench-speed-concurrency.py
    c_eng_180 = "#3fb950"   # emerald green: inkling-cmp-engine 180 W
    c_eng_140 = "#58a6ff"   # cool blue: inkling-cmp-engine 140 W
    c_fitq_180 = "#f0b429"  # amber gold: FITQ v1.0.3 180 W (full 4K-1M curve)
    c_fitq_250 = "#c084fc"  # bright violet: FITQ v1.0.3 250 W community ref
    c_bf16_1m = "#38bdf8"   # sky cyan: 64G FP8 1M point

    # ---------------- Left panel: Cold Prefill Curve (4K -> 1M, log2 axis) ----------------
    style_ax(ax_pf)
    ax_pf.grid(True, axis="x", alpha=0.35, zorder=0)

    # Shaded extended-context band (>256K to 1M)
    ax_pf.axvspan(np.log2(262144), np.log2(1150000), color="#3fb950", alpha=0.055, zorder=0)
    ax_pf.axvline(np.log2(262144), color=BORDER, ls=":", lw=1.0, zorder=1)
    ax_pf.text(
        np.log2(580000), 15.65, "1M Extended Context\n(Native NVFP4 + FITQ · 100% needle)",
        ha="center", va="top", fontsize=7.9, color=c_eng_180, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#0d1117", ec=c_eng_180, lw=0.75, alpha=0.92),
    )

    # Engine (NVFP4/MXFP8, lossless BF16 KV): 4K..120K on 124 SM + 524K/1M on 106 SM 80G (180 W)
    ctxs_eng = [4096, 8192, 16384, 32768, 65536, 122880]
    x_eng = np.log2(ctxs_eng)
    pf_cfgb = [5745, 5480, 5277, 4880, 4187, 3307]
    pf_140 = [data["prefill_g7"]["140w"][str(c)]["tok_per_s"] for c in ctxs_eng]
    pf_180 = [data["prefill_g7"]["180w"][str(c)]["tok_per_s"] for c in ctxs_eng]
    ttft_180 = [data["prefill_g7"]["180w"][str(c)]["seconds"] for c in ctxs_eng]

    # Native Engine 1M BF16 extension (GPU 6, 106 SM 80G, 180 W, 100% needle PASS)
    ctxs_eng_1m = [122880, 473827, 915631, 1019571]
    pf_eng_1m   = [pf_180[-1], 3644.8, 2212.8, 2029.5]
    x_eng_1m = np.log2(ctxs_eng_1m)

    # FITQ v1.0.3 (GPU 3, 122 SM 80 GiB, int8 KV, 180 W — 4K..1.00M verified)
    ctxs_f180 = [4096, 10114, 32768, 40157, 80137, 160098, 250350, 523771, 999563]
    pf_f180   = [8590,  8393,  8163,  7891,  6788,   5208,   4081,   2476,   1432]
    x_f180 = np.log2(ctxs_f180)

    # FITQ v1.0.3 (GPU 3, 122 SM 80 GiB, int8 KV, 250 W community ref — 4K, 32K, 524K)
    ctxs_f250 = [4096, 32768, 523771]
    pf_f250   = [10984, 10501, 2957]
    x_f250 = np.log2(ctxs_f250)

    # Plot curves
    ax_pf.plot(x_eng, [v / 1000 for v in pf_cfgb], color=C_CONFIGB, ls=":", marker="x", lw=1.7, ms=5.5,
               label="vLLM Config B (70 SM, 140 W)", zorder=3)
    ax_pf.plot(x_eng, [v / 1000 for v in pf_140], color=c_eng_140, ls="-.", marker="^", lw=2.0, ms=5.8,
               label="inkling-cmp-engine (124 SM 80G, 140 W)", zorder=4)
    ax_pf.plot(x_f180, [v / 1000 for v in pf_f180], color=c_fitq_180, ls="-", marker="o", lw=2.3, ms=5.8,
               label="FITQ v1.0.3 int8 KV (80G, 180 W · 4K–1M)", zorder=5)
    ax_pf.plot(x_f250, [v / 1000 for v in pf_f250], color=c_fitq_250, ls="--", marker="s", lw=2.1, ms=6.0,
               label="FITQ v1.0.3 int8 KV (80G, 250 W · 4K/32K/524K)", zorder=6)
    ax_pf.plot(x_eng, [v / 1000 for v in pf_180], color=c_eng_180, ls="-", marker="D", lw=2.8, ms=6.6,
               label="inkling-cmp-engine NVFP4 BF16 KV (80G, 180 W · 4K–1M)", zorder=7)
    ax_pf.plot(x_eng_1m, [v / 1000 for v in pf_eng_1m], color=c_eng_180, ls="--", marker="D", lw=2.4, ms=6.0,
               zorder=7)

    # Native 64G FP8 1M point (GPU 0, 126 SM 64G, 180 W: 1,924 tok/s @ 916K, 84.9 tok/s warm decode)
    ax_pf.scatter([np.log2(915631)], [1.9235], color=c_bf16_1m, marker="*", s=110,
                  edgecolors="#0d1117", linewidths=0.7, zorder=8,
                  label="inkling-cmp-engine 64G FP8 1M (180 W: 1.92K · 85 tok/s dec)")

    # Key annotations on Engine 180 W (top emerald curve)
    eng_ann = [
        (0, (4, 9), "left"),     # 4K
        (1, (0, 9), "center"),   # 8K
        (2, (0, 9), "center"),   # 16K
        (3, (-8, -24), "right"), # 32K
        (4, (6, 8), "left"),     # 64K
        (5, (8, 6), "left"),     # 120K
    ]
    for idx, off, ha in eng_ann:
        y = pf_180[idx] / 1000.0
        t = ttft_180[idx]
        lbl = f"{y:.2f}K\n({t:.2f}s)" if t < 10 else f"{y:.2f}K\n({t:.1f}s)"
        ax_pf.annotate(lbl, (x_eng[idx], y), xytext=off, textcoords="offset points",
                       ha=ha, fontsize=7.8, fontweight="bold", color=c_eng_180)

    # Native Engine 524K & 1M BF16 annotations (cleanly separated in open space above curves)
    ax_pf.annotate("3.64K BF16\n(130s · 106SM)", (np.log2(473827), 3.6448), xytext=(4, 34),
                   textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color=c_eng_180,
                   arrowprops=dict(arrowstyle="-", color=c_eng_180, lw=0.75, alpha=0.85))
    ax_pf.annotate("2.21K BF16\n(414s)", (np.log2(915631), 2.2128), xytext=(12, 34),
                   textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color=c_eng_180,
                   arrowprops=dict(arrowstyle="-", color=c_eng_180, lw=0.75, alpha=0.85))

    # Key annotations on FITQ 250 W (violet: 4K, 32K, 524K)
    ax_pf.annotate("10.98K (250W)", (x_f250[0], pf_f250[0] / 1000.0), xytext=(8, -13),
                   textcoords="offset points", ha="left", fontsize=7.6, fontweight="bold", color=c_fitq_250)
    ax_pf.annotate("10.50K (250W)\n(3.12s)", (x_f250[1], pf_f250[1] / 1000.0), xytext=(6, 10),
                   textcoords="offset points", ha="left", fontsize=7.6, fontweight="bold", color=c_fitq_250)
    ax_pf.annotate("2.96K (250W)", (x_f250[2], pf_f250[2] / 1000.0), xytext=(18, 12),
                   textcoords="offset points", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=c_fitq_250,
                   arrowprops=dict(arrowstyle="-", color=c_fitq_250, lw=0.75, alpha=0.8))

    # Key annotations on FITQ 180 W long-context tail (160K, 250K, 524K, 1.00M)
    ax_pf.annotate("5.21K", (np.log2(160098), 5.208), xytext=(-4, -14),
                   textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=c_fitq_180)
    ax_pf.annotate("4.08K", (np.log2(250350), 4.081), xytext=(-4, -14),
                   textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=c_fitq_180)
    ax_pf.annotate("2.48K FITQ", (np.log2(523771), 2.476), xytext=(0, -16),
                   textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=c_fitq_180)
    ax_pf.annotate("1.43K FITQ\n(698s)", (np.log2(999563), 1.432), xytext=(0, -24),
                   textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color=c_fitq_180)

    # Bottom-left callout box in open space (under Config B 4K..64K)
    ax_pf.text(
        0.02, 0.035,
        "Native Engine Warm Multi-Turn (100% KV hit, 180 W): 524K 0.68s TTFT (192×) · 1M 1.26s BF16 / 1.43s FP8 (330×)\n"
        "Native Engine True 400-tok Decode @ 524K–1M: 111.5 tok/s (524K BF16) · 71.6 (1M BF16) · 84.9 tok/s (64G FP8 1M)\n"
        "FITQ 250 W Ref: 4K 10.98K / 32K 10.50K / 524K 2.96K pf & 170.6 tok/s dec · Native 64G FP8: 11.29K (4K) / 9.87K (32K)",
        transform=ax_pf.transAxes, fontsize=7.4, color=TEXT, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", fc="#0d1117", ec=BORDER, lw=0.95),
    )

    tick_vals = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    tick_lbls = ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]
    ax_pf.set_xticks(np.log2(tick_vals))
    ax_pf.set_xticklabels(tick_lbls, fontsize=9.2)
    ax_pf.set_xlim(np.log2(3400), np.log2(1420000))
    ax_pf.set_ylim(0, 16.5)
    ax_pf.set_xlabel("Cold Prompt Context Length (tokens, log2 scale)", fontsize=9.8)
    ax_pf.set_ylabel("Cold Prefill Throughput (K tok/s)", fontsize=9.8)
    ax_pf.set_title("Cold Prompt Prefill: 4K → 1.02M Context (1 Card, 0 Prefix Hits)", fontsize=11.2, fontweight="bold", pad=10)
    ax_pf.legend(loc="upper right", bbox_to_anchor=(0.72, 0.985), frameon=True,
                 facecolor="#0d1117", edgecolor=BORDER, fontsize=7.35, labelspacing=0.32)

    # ---------------- Right panel: Auto-sized KV cache capacity (40..96 GiB) ----------------
    style_ax(ax_kv)
    tiers = [40, 48, 64, 80, 96]
    bf16_pages = [288, 512, 960, 1408, 1856]
    fp8_pages  = [512, 912, 1728, 2528, 3328]
    bf16_mtok = [p * 1024 / 1e6 for p in bf16_pages]
    fp8_mtok  = [p * 1024 / 1e6 for p in fp8_pages]

    tx = np.arange(len(tiers))
    bw = 0.36
    b_bf = ax_kv.bar(tx - bw / 2 - 0.02, bf16_mtok, width=bw, color=c_eng_180, alpha=0.92,
                     label="Default Lossless BF16 KV (~2.3 GiB headroom)")
    b_fp = ax_kv.bar(tx + bw / 2 + 0.02, fp8_mtok, width=bw, color=C_64G, alpha=0.92,
                     label="Opt-in --kv-fp8 (E4M3 global KV)")

    for rect, p, m in zip(b_bf, bf16_pages, bf16_mtok):
        ax_kv.text(rect.get_x() + rect.get_width() / 2, m + 0.06, f"{m:.2f}M\n({p}p)",
                   ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=c_eng_180)
    for rect, p, m in zip(b_fp, fp8_pages, fp8_mtok):
        ax_kv.text(rect.get_x() + rect.get_width() / 2, m + 0.06, f"{m:.2f}M\n({p}p)",
                   ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_64G)

    ax_kv.text(
        0.028, 0.515,
        "8-Card Cluster (6× 80G + 2× 64G, PAGES=auto):\n"
        "• BF16 lossless:  10,368p = 10.62M cached tok\n"
        "• --kv-fp8 mode:  18,624p = 19.07M cached tok\n\n"
        "Verified 1M & Long-Context Milestones (1 Card):\n"
        "• Native NVFP4 1M: 1×1M BF16 (80G) · 1×1M FP8 (64G)\n"
        "• Native 2×1.02M concurrent FP8 (80G, 67 °C)\n"
        "• PHOTON C=8: 8× smaller drafter KV (12×256K)",
        transform=ax_kv.transAxes, fontsize=7.5, color=TEXT, linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.38", fc="#0d1117", ec=c_eng_180, lw=0.85),
    )

    ax_kv.set_ylim(0, 4.35)
    ax_kv.set_xticks(tx)
    ax_kv.set_xticklabels([f"{t} GiB" for t in tiers], fontsize=9.4)
    ax_kv.set_xlabel("Unlocked CMP 170HX VRAM Tier (ECC On, DFlash2, SLOTS=8)", fontsize=9.6)
    ax_kv.set_ylabel("Auto-Sized KV Pool (Million Tokens / Card)", fontsize=9.6)
    ax_kv.set_title("Hardware-Adaptive KV Pool & 1M / PHOTON Capacity", fontsize=11.2, fontweight="bold", pad=10)
    ax_kv.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor=BORDER, fontsize=8.0)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"bench-prefill-kv.{ext}", dpi=220, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    build_decode_chart()
    build_prefill_kv_chart()
    print("Generated bench-decode-scaling.{png,svg} and bench-prefill-kv.{png,svg}")
