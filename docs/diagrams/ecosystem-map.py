"""open-diagram script: Inkling-2-Mini CMP 170HX open-source ecosystem map."""
from open_diagram import Diagram, Note, Panel, Tile, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "Inkling-2-Mini CMP 170HX Serving & Distillation Ecosystem",
        subtitle="Two lossless production stacks plus the reusable photon-forge training and distillation toolkit",
        note=Note(
            "When to Use Which",
            "Use inkling-cmp-engine for stock NVFP4 weights (no re-quant) or Target-PHOTON 12x256K. Use FITQ v1.0.3 + TensorFold for 15.9 GB weights, 16x128K, or 1M context.",
        ),
        theme=dark(),
    )

    (base,), (native, fitq), (forge,) = d.columns(
        [
            [
                Panel(
                    "Stock Checkpoint",
                    Tiles([
                        "Inkling-2-Mini 26.4B",
                        "NVFP4 + MXFP8 (20.2G)",
                        "4-tap [5,23,41,48]",
                    ], cols=1),
                    sub="Thinking Machines Lab",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "inkling-cmp-engine",
                    Tiles([
                        "Pure-Rust + sm_80 CUDA",
                        "Stock NVFP4 (0 re-quant)",
                        "PHOTON C=8 drafter",
                        "1,751 tok/s | 12x256K",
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
        gap=90,
        row_gap=44,
        valign="top",
    )

    d.group("Lossless Production Serving (180 W)", [native, fitq], sub="Easy-54 54/54 | 64-80 GiB CMP 170HX")

    d.link(base, native, label="direct load")
    d.link(base, fitq, label="fitq v1.0.3")
    d.link(forge, native, start="left", end="right", label="PHOTON C=8")
    d.link(forge, fitq, start="left", end="right", label="WiSE70 B=16")
    return d
