"""Render every figure of the blog post and copy it into the output folder.

    python -m vfm.features.figures [NAME ...]

Each figure is rendered twice: a wide layout for desktop and a narrow one for
phones (``<name>.mp4`` and ``<name>-narrow.mp4``, each with a ``.jpg`` still
of the same name). Both are copied to ``out/what-vision-foundation-models-see/``.
"""

from __future__ import annotations

import json
import shutil
import sys

from vfm.common import GRID_H, GRID_W, OUT, RENDERS
from vfm.render import compose

SLUG = "what-vision-foundation-models-see"
PUBLIC = OUT / SLUG
GRID = f"{GRID_W}x{GRID_H}"

INPUT = "clip-frames"
# The overview: the input and every encoder, family by family. V-JEPA is there
# in both of its readings, so the wall has 23 tiles in a 6 by 4 grid.
ALL = [
    INPUT, "dinov2", "dinov3", "franca", "lingbot", "mae",
    "cleandift", "vjepa2", "vjepa2-video", "vjepa21", "vjepa21-video",
    "clip", "siglip2", "pe-core", "pe-spatial", "tipsv2", "aimv2",
    "deit3", "sam3", "cradio", "dune", "mimo", "inkling2",
]  # fmt: skip
WALL = (ALL, 6, 384, 2, 384)

# name: (clip, (tiles, wide columns, wide tile width, narrow columns, narrow tile width), similarity query, still frame)
FIGURES = {
    "defence-all": ("defence", WALL, None, 60),
    "defence-ssl": ("defence", ([INPUT, "dinov2", "dinov3", INPUT, "franca", "lingbot"], 3, 640, 2, 384), None, 60),
    "defence-pixels": ("defence", ([INPUT, "mae", "cleandift"], 3, 640, 1, 640), None, 60),
    "defence-text": (
        "defence",
        ([INPUT, "clip", "siglip2", "aimv2", INPUT, "pe-core", "pe-spatial", "tipsv2"], 4, 512, 2, 384),
        None,
        60,
    ),
    "defence-labels": ("defence", ([INPUT, "deit3", "sam3", "sam3-neck"], 4, 512, 2, 384), None, 60),
    "defence-distilled": ("defence", ([INPUT, "cradio", "dune"], 3, 640, 1, 640), None, 60),
    "defence-video": (
        "defence",
        ([INPUT, "vjepa2", "vjepa21", INPUT, "vjepa2-video", "vjepa21-video"], 3, 640, 2, 384),
        None,
        60,
    ),
    "defence-llm": (
        "defence",
        ([INPUT, "mimo", "mimo-patches", INPUT, "inkling2", "inkling2-patches"], 3, 640, 2, 384),
        None,
        60,
    ),
    "defence-face": ("defence", WALL, "face", None),
}
# Constant rate factor for x264: lower is sharper and larger.
QUALITY = {"": 27, "-narrow": 28}
# Width at which the page shows each layout, in CSS pixels; sets the label size.
DISPLAY = {"": 1240, "-narrow": 350}


def main() -> None:
    names = sys.argv[1:] or list(FIGURES)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in names:
        clip, (tiles, wide_cols, wide_tile, narrow_cols, narrow_tile), query, still = FIGURES[name]
        for suffix, cols, tile in (("", wide_cols, wide_tile), ("-narrow", narrow_cols, narrow_tile)):
            out = RENDERS / clip / f"{name}{suffix}.mp4"
            info = compose(clip, tiles, cols, out, tile, GRID, "dinov3", still, QUALITY[suffix], query,
                           DISPLAY[suffix])
            for extension in (".mp4", ".jpg"):
                shutil.copyfile(out.with_suffix(extension), PUBLIC / f"{name}{suffix}{extension}")
            report[f"{name}{suffix}"] = info
    total = sum(f.stat().st_size for f in PUBLIC.iterdir()) / 1e6
    print(json.dumps({k: (v["width"], v["height"], v["megabytes"]) for k, v in report.items()}, indent=1))
    print(f"{PUBLIC}: {total:.1f} MB in total")


if __name__ == "__main__":
    main()
