"""open-diagram script: Inkling-2-Mini CMP 170HX open-source ecosystem map."""
from open_diagram import Diagram, Note, Panel, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "Inkling-2-Mini CMP 170HX Serving & Distillation Ecosystem",
        subtitle="Native NVFP4 Rust engine, FITQ v1.0.3 TensorFold stack, and the photon-forge toolkit",
        note=Note(
            "When to Use Which",
            "Use inkling-cmp-engine for max speed (2,470-2,624 tok/s c=16), native NVFP4/Derisked weights, 1M BF16/FP8 ctx, --nsa-paged-kv (8x1M = 7.95M on 1x 80G, PCIe x16 + host RAM), --target-photon, and built-in DUNNO controls. Use FITQ v1.0.3 + TensorFold for 15.9 GB checkpoints or 24-48 GB cards.",
        ),
        theme=dark(),
    )

    (base,), (native, fitq), (forge,) = d.columns(
        [
            [
                Panel(
                    "Target Checkpoints",
                    Tiles([
                        "Inkling-2-Mini (TML)",
                        "Derisked (Blackfrost-AI)",
                        "NVFP4 + MXFP8 (19.0G)",
                        "4-tap [5,23,41,48]",
                    ], cols=1),
                    sub="Drop-in Apache-2.0 weights",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "inkling-cmp-engine",
                    Tiles([
                        "Pure-Rust + sm_80 CUDA",
                        "SLOTS=16 + DFlash2 B=16",
                        "NSA Paged-KV: 8x1M (7.95M)",
                        "Target-PHOTON + 1M BF16/FP8",
                        "DUNNO auto-think + loop",
                        "2,470-2,624 tok/s @180W",
                    ], cols=1),
                    sub="shanedertrain/inkling-cmp-engine",
                    tone="accent",
                ),
                Panel(
                    "FITQ v1.0.3 + TensorFold",
                    Tiles([
                        "4.70 bpw self-calib (15.9G)",
                        "WiSE70 B=16 drafter",
                        "TOK=16 + .round graphs",
                        "1,785 tok/s c=16 | 1M ctx",
                    ], cols=1),
                    sub="Morrowmake recipe + upstream PRs",
                    tone="accent",
                ),
            ],
            [
                Panel(
                    "photon-forge Toolkit",
                    Tiles([
                        "4-tap on-policy traces",
                        "DFlash2 B=16 + WiSE-FT",
                        "Target-PHOTON C=8/16",
                        "Core C=2/C=4 research",
                    ], cols=1),
                    sub="shanedertrain/photon-forge",
                    tone="neutral",
                ),
            ],
        ],
        gap=140,
        row_gap=44,
        valign="top",
    )

    d.group("Lossless Production Serving (180 W)", [native, fitq], sub="Easy-54 54/54 | 64-80 GiB CMP 170HX")

    d.link(base, native, label="direct NVFP4")
    d.link(base, fitq, label="fitq v1.0.3")
    d.link(forge, native, start="left", end="right", label="WiSE70 / PHOTON")
    d.link(forge, fitq, start="left", end="right", label="WiSE70 B=16")
    return d
