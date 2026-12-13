"""open-diagram script: 3-Branch NSA Paged-KV v2.4 architecture inside inkling-cmp-engine."""
from open_diagram import Diagram, Note, Panel, Tile, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "3-Branch NSA Paged-KV v2.4 (--nsa-paged-kv)",
        subtitle="8x-16x global KV HBM compression across all 8 visits (g0..g7) on frozen weights, 0 stock kernel edits, LOCAL:0 spills",
        note=Note(
            "Invariance & Exactness",
            "Below 1,024 tokens: 100% bit-exact to Dense BF16 (5/5). At R=2..16 verify, Row 0 attends only its anchor partition (bit-exact to R=1 -> 40/40 Leviathan sdist, 0 zero-prob draws), while Rows 1..15 add 128 disjoint supplementary chunks.",
        ),
        theme=dark(),
    )

    (pool,), (br_a, br_b, br_c), (spec,), (out,) = d.columns(
        [
            [
                Panel(
                    "Global KV & Spill",
                    Tiles([
                        "All 8 global visits",
                        "pool_and_spill_kernel",
                        "NUMA-pinned host BF16",
                        "FP8 coarse+Quest index",
                    ], cols=1),
                    sub="Zero retraining",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "Branch A: Local BF16",
                    Tiles([
                        "w_loc = 1,024 ring",
                        "2-page exact BF16",
                        "Stock tph::decode_local",
                    ], cols=1),
                    sub="Bit-exact below 1,024 tok",
                ),
                Panel(
                    "Branch B: Sparse BF16",
                    Tiles([
                        "Exact sink [0..64)",
                        "TC Quest {k_mid, k_rad}",
                        "4-way HBM hot cache",
                        "PCIe 4.0 x16 UVA gather",
                    ], cols=1),
                    sub="4 KiB (C=8) / 8 KiB (C=16) lines",
                    tone="accent",
                ),
                Panel(
                    "Branch C: Coarse FP8",
                    Tiles([
                        "1/C FP8 {k_mean, v_mean}",
                        "Uniform +log2(C) weight",
                        "Binary-search masked",
                    ], cols=1),
                    sub="Zero double-counting",
                ),
            ],
            [
                Panel(
                    "Dual-Set Verify (v2.4)",
                    Tiles([
                        "Row 0: K_anc <= 128",
                        "Rows 1..15: +K_supp <= 128",
                        "Disjoint tail partials",
                        "Zero R=1 overhead",
                    ], cols=1),
                    sub="Partitioned top-256 max",
                ),
            ],
            [
                Panel(
                    "Combine & Footprint",
                    Tiles([
                        "3-branch online softmax",
                        "4.0 MiB/pg (C=8, 8x)",
                        "2.0 MiB/pg (C=16, 16x)",
                        Tile("8x1M = 7.95M on 1 card", status="live"),
                    ], cols=1),
                    sub="61.3 GiB HBM, 8/8 recall",
                    tone="neutral",
                ),
            ],
        ],
        gap=112,
        row_gap=34,
        valign="center",
    )

    d.group("Per-KV-Head 3-Branch Attention (g0..g7)", [br_a, br_b, br_c], sub="15 nsa:: sm_80 kernels, 0 spills")

    d.link(pool, br_a, label="local ring")
    d.link(pool, br_b, label="host + Quest")
    d.link(pool, br_c, label="1/C FP8")
    d.link(br_a, spec, label="exact local")
    d.link(br_b, spec, label="anc + supp")
    d.link(br_c, spec, label="masked far")
    d.link(spec, out, label="merge")
    return d
