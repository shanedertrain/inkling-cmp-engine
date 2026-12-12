"""open-diagram script: Target-Anchored PHOTON drafter architecture inside inkling-cmp-engine."""
from open_diagram import Diagram, Note, Panel, Tile, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "Target-Anchored PHOTON Drafter (C=8 / C=16)",
        subtitle="8x-16x smaller drafter global KV with 0 target diffs inside inkling-cmp-engine (--drafter-arch photon)",
        note=Note(
            "Lossless Guarantee",
            "Only the drafter's L1/L3 global KV is compressed (FP8 E4M3). Target KV and 128-bit Leviathan verification stay 100% bit-exact (0 / 9,600 diffs across 4K-261K).",
        ),
        theme=dark(),
    )

    (target,), (pool, local), (backbone,), (verify,) = d.columns(
        [
            [
                Panel(
                    "Verified Target Taps",
                    Tiles([
                        "Layers [5, 23, 41, 48]",
                        "Exact fc(taps) hidden",
                        "No error compounding",
                    ], cols=1),
                    sub="Zero-drift anchor",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "Coarse Global Path",
                    Tiles([
                        "ChunkPooler (C=8/16)",
                        "CoarseDraftKvPool FP8",
                        "ContextConverter R=4",
                    ], cols=1),
                    sub="0.254 GiB @ 504 pages",
                    tone="accent",
                ),
                Panel(
                    "Local Tail Buffer",
                    Tiles([
                        "LocalChunkRingBuffer",
                        "LOC_WIN=64 BF16",
                        "L2-resident tail",
                    ], cols=1),
                    sub="Uncompressed recency",
                ),
            ],
            [
                Panel(
                    "5L RustPhoton Draft",
                    Tiles([
                        "L0, L2, L4: SWA-2048",
                        "L1, L3: Fused log2 attn",
                        "9 zero-spill CUDA ops",
                        "CUDA-graphed per B",
                    ], cols=1),
                    sub="2.8x-3.2x faster @ 256K",
                ),
            ],
            [
                Panel(
                    "Target Verify & Forge",
                    Tiles([
                        "128-bit Leviathan check",
                        "0 / 9,600 greedy diffs",
                        "Unlocks 12x256K",
                        Tile("Trained via photon-forge", status="live"),
                    ], cols=1),
                    sub="Bit-exact target output",
                    tone="neutral",
                ),
            ],
        ],
        gap=118,
        row_gap=44,
        valign="top",
    )

    d.group("PHOTON Global Memory (L1 & L3)", [pool, local], sub="8x smaller than full E4M3 KV")

    d.link(target, pool, label="per C tok")
    d.link(target, local, label="tail")
    d.link(pool, backbone, label="coarse+R4")
    d.link(local, backbone, label="BF16 tail")
    d.link(backbone, verify, label="draft")
    return d
