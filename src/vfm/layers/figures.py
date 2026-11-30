"""Render every video of the post on intermediate layers and copy it into the output folder.

    python -m vfm.layers.figures [NAME ...] [--narrow]

All figures are drawn on the clip ``vfm.layers.render.CLIP`` (``defence`` unless LAYERS_CLIP says otherwise).

Each figure is rendered twice, as in vfm.features.figures: a wide layout with a row per
model and seven tiles to a row, the input first, and a narrow one for phones
with the input once at the top and a row of three tiles per model under its
name (``<name>.mp4`` and ``<name>-narrow.mp4``, each with a ``.jpg`` still).
Both are copied to ``out/vision-foundation-models-layer-by-layer/``.
"""

from __future__ import annotations

import shutil
import sys

from vfm.layers import render as R
from vfm.common import OUT, RENDERS

PUBLIC = OUT / R.SLUG

SSL = ["dinov2", "dinov3", "franca", "lingbot"]
TEXT = ["clip", "siglip2", "aimv2", "pe-core", "pe-spatial", "tipsv2"]
PIXELS = ["mae", "vjepa2", "vjepa21", "deit3", "sam3"]
OTHER = ["cradio", "dune", "mimo-patches", "inkling2-patches", "hy4-patches"]
ALL = SSL + TEXT + PIXELS + OTHER
# The sweep in "Layer by layer": six encoders that differ in what the sections after it measure.
# All twenty are in the four sweeps of the appendix.
PICKED = ["dinov3", "siglip2", "aimv2", "pe-core", "pe-spatial", "hy4-patches"]
# The models of the videos that show every block: a query patch, classes, depth and a replaced patch.
READ = ["dinov3", "lingbot", "tipsv2", "vjepa21", "dune", "sam3", "cradio"]

# name: (kind, models)
FIGURES = {
    "depth-all": ("depth", ALL),
    "sweep": ("sweep", PICKED),
    "sweep-ssl": ("sweep", SSL),
    "sweep-text": ("sweep", TEXT),
    "sweep-pixels": ("sweep", PIXELS),
    "sweep-other": ("sweep", OTHER),
    R.QUERIES[R.POST_CLIP]: ("query", READ),
    "poke": ("poke", READ),
    "semantic": ("semantic", READ),
    "depth-probe": ("depth-probe", READ),
    "eomt": ("eomt", []),
}
# Constant rate factor for x264: lower is sharper and larger.
QUALITY = {"": 27, "-narrow": 28}
# Width at which the page shows each layout, in CSS pixels; sets the label size.
DISPLAY = {"": 1240, "-narrow": 350}
# Three tiles to a row on a phone leave room for about eighteen characters of label.
NARROW_NAMES = {**R.NAMES, "lingbot": "LingBot", "inkling2-patches": "Inkling 2"}


def render(name: str, suffix: str):
    kind, models = FIGURES[name]
    wide = suffix == ""
    out = RENDERS / R.CLIP / "layers" / f"{name}{suffix}.mp4"
    display, crf = DISPLAY[suffix], QUALITY[suffix]
    tile = 256  # on a phone three tiles of 256 pixels make a video about as wide as two of 384
    depths = 5 if wide else 2  # blocks shown between the input and the last tile of a row
    if kind == "depth":
        # On a phone one size smaller than the other videos, so that "PE-Spatial · output" fits a tile.
        return R.depth_morph(models, out, 7 if wide else 3, tile, display if wide else 372, crf,
                             names=None if wide else NARROW_NAMES)
    cols = None if wide else 3  # on a phone a model takes one row of three tiles, the input is shown once
    if kind == "sweep":
        return R.sweep(models, out, depths, tile, display, crf, cols=cols)
    if kind == "query":
        return R.query(models, out, depths, tile, display, crf, cols=cols)
    if kind == "poke":
        return R.poke(models, out, depths, tile, display, crf, cols=cols)
    if kind == "semantic":
        return R.semantic(models, out, depths, tile, display, crf, cols=cols)
    if kind == "depth-probe":
        return R.depth_maps(models, out, depths, tile, display, crf, cols=cols)
    if kind == "eomt":
        return R.eomt(out, 3 if wide else 1, 640 if wide else 704, display, crf)
    raise ValueError(kind)


def main() -> None:
    arguments = sys.argv[1:]
    layouts = ("-narrow",) if "--narrow" in arguments else ("", "-narrow")
    names = [a for a in arguments if not a.startswith("--")] or list(FIGURES)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in names:
        for suffix in layouts:
            info = render(name, suffix)
            out = RENDERS / R.CLIP / "layers" / f"{name}{suffix}.mp4"
            for extension in (".mp4", ".jpg"):
                shutil.copyfile(out.with_suffix(extension), PUBLIC / f"{name}{suffix}{extension}")
            report[f"{name}{suffix}"] = (info["width"], info["height"], info["megabytes"])
    for key, value in report.items():
        print(key, value)
    total = sum(f.stat().st_size for f in PUBLIC.glob("*.mp4")) / 1e6
    print(f"{PUBLIC}: {total:.1f} MB of video in total")


if __name__ == "__main__":
    main()
