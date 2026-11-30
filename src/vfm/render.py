"""Lay feature visualisations out as tiles and encode them as a video.

    python -m vfm.render CLIP --tiles clip-frames dinov2 dinov3 --cols 3 --out ssl
    python -m vfm.render CLIP --tiles clip-frames dinov3 --cols 2 --out pair --no-align
    python -m vfm.render CLIP --tiles clip-frames dinov3 clip --similarity bottle --out bottle

PCA colour (the default). The three projections of each model are scaled to
unit variance and mapped to red, green and blue, clipping each channel at its
1st and 99th percentile over the whole clip. The sign of a principal component
is arbitrary, and the components of two models do not correspond, so by
default each model's three axes are rotated (an orthogonal 3x3 matrix, found
by Procrustes analysis) to agree as well as possible with those of a reference
model. The rotation changes which colour a structure gets. It does not change
which structure is visible, because the same three-dimensional subspace is
shown, but a colour is then a mix of the three components and no longer one
of them. ``--no-align`` turns it off.

Similarity (``--similarity NAME``, after vfm.features.similarity). Cosine similarity to
one query patch, drawn on a single-hue scale from the page background (0 or
below) to light (1). The query point is ringed on the input tile for the
first second.

``--caption TEXT`` puts one line under a PCA figure, in the place where a
similarity figure has its scale, so the two come out the same size.

Tiles are upscaled with nearest-neighbour sampling, so each square in the
picture is exactly one patch token.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vfm import encoders
from vfm.common import ASSETS, CLIPS, FEATURES, GRID_H, GRID_W, RENDERS
from vfm.features.pca import OUTLIER_FACTOR

BACKGROUND = (16, 23, 21)  # the blog's page background, --bg
TEXT = (241, 240, 232)  # --text
SUBTLE = (146, 161, 149)  # --subtle
LINE = (50, 64, 56)  # --line
AURORA = (147, 230, 198)  # --aurora, the hue of the similarity scale
FONT_FILES = [
    ASSETS / "ibm-plex-mono-latin-500-normal.woff",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
]

SHORT_NAMES = {
    "clip-frames": "Input clip",
    "dinov2": "DINOv2 L/14",
    "dinov3": "DINOv3 L/16",
    "franca": "Franca L/14",
    "franca-rasa": "Franca · after RASA",
    "lingbot": "LingBot-Vision L/16",
    "mae": "MAE L/16",
    "vjepa2": "V-JEPA 2 · per frame",
    "vjepa2-video": "V-JEPA 2 · video",
    "vjepa21": "V-JEPA 2.1 · per frame",
    "vjepa21-video": "V-JEPA 2.1 · video",
    "clip": "CLIP L/14",
    "siglip2": "SigLIP 2 So400m",
    "siglip2-512": "SigLIP 2 · fixed 512",
    "pe-core": "PE-Core L/14",
    "pe-spatial": "PE-Spatial L/14",
    "tipsv2": "TIPSv2 L/14",
    "aimv2": "AIMv2 L/14",
    "deit3": "DeiT III L/16",
    "sam3": "SAM 3 encoder",
    "sam3-neck": "SAM 3 · after the neck",
    "cleandift": "CleanDIFT SD 2.1",
    "cradio": "C-RADIOv4 So400m",
    "dune": "DUNE B/14",
    "mimo": "MiMo-V2.5 ViT",
    "mimo-patches": "MiMo-V2.5 · unmerged",
    "inkling2": "Inkling 2 Small ViT",
    "inkling2-patches": "Inkling 2 Small · unmerged",
}


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_FILES:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


# --------------------------------------------------------------------------
# PCA colour


def whitened(clip: str, grid: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Projections on the first three components, unit variance each, and which tokens count.

    Returns (frames, H, W, 3) values and a (frames, H, W) mask of the tokens that
    entered the PCA fit. Tokens with an outlying norm are drawn, but they do not
    set the scale, the rotation or the colour range of a tile.
    """
    data = np.load(FEATURES / clip / grid / f"{key}.pca.npz")
    projection = data["projection"].astype(np.float64)
    inlier = data["norms"] <= OUTLIER_FACTOR * np.median(data["norms"])
    return projection / projection[inlier].std(0), inlier


def rotation_to(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """The orthogonal matrix R that minimises ||moving @ R - reference||, both (N, 3)."""
    u, _, vt = np.linalg.svd(moving.T @ reference)
    return u @ vt


def to_rgb(values: np.ndarray, inlier: np.ndarray, low: float = 1.0, high: float = 99.0,
           reach: float | None = None) -> np.ndarray:
    """Scale each component linearly between two percentiles of the ordinary tokens.

    With ``reach`` the range also ends at most that many robust standard deviations (1.4826 times the
    median absolute deviation) from the median. Where a component has heavy tails, the percentiles lie
    far out and nearly every token gets the same color; the cap keeps the scale on the bulk and lets
    the extreme tokens saturate. The second post uses it, the first does not.
    """
    inside = values[inlier]
    lo, hi = np.percentile(inside, low, axis=0), np.percentile(inside, high, axis=0)
    if reach is not None:
        middle = np.median(inside, axis=0)
        spread = 1.4826 * np.median(np.abs(inside - middle), axis=0)
        lo, hi = np.maximum(lo, middle - reach * spread), np.minimum(hi, middle + reach * spread)
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0 + 0.5).astype(np.uint8)


def pca_colours(clip: str, grid: str, key: str, reference: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """uint8 (frames, H, W, 3): one colour per patch token."""
    values, inlier = whitened(clip, grid, key)
    if reference is not None:
        frames = min(len(values), len(reference[0]))
        both = inlier[:frames] & reference[1][:frames]
        values = values @ rotation_to(reference[0][:frames][both], values[:frames][both])
    return to_rgb(values, inlier)


# --------------------------------------------------------------------------
# Similarity scale: one hue, lightness rising with the value


def _srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = c @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                        [0.5363325363, 0.6806995451, 0.2817188376],
                        [0.0514459929, 0.1073969566, 0.6299787005]])
    return np.cbrt(lms) @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                                    [0.7936177850, -2.4285922050, 0.7827717662],
                                    [-0.0040720468, 0.4505937099, -0.8086757660]])


def _oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (lab @ np.array([[1.0, 1.0, 1.0],
                           [0.3963377774, -0.1055613458, -0.0894841775],
                           [0.2158037573, -0.0638541728, -1.2914855480]])) ** 3
    c = lms @ np.array([[4.0767416621, -1.2684380046, -0.0041960863],
                        [-3.3077115913, 2.6097574011, -0.7034186147],
                        [0.2309699292, -0.3413193965, 1.7076147010]])
    c = np.clip(c, 0.0, 1.0)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (c * 255.0 + 0.5).astype(np.uint8)


def similarity_ramp(steps: int = 256) -> np.ndarray:
    """uint8 (steps, 3): from the page background to a light tint of one hue."""
    start, peak = _srgb_to_oklab(BACKGROUND), _srgb_to_oklab(AURORA)
    hue = np.arctan2(peak[2], peak[1])
    chroma_peak = np.hypot(peak[1], peak[2])
    t = np.linspace(0.0, 1.0, steps)
    lightness = start[0] + (0.975 - start[0]) * t
    # Chroma rises to the accent colour's and falls away towards white.
    chroma = chroma_peak * np.sin(np.pi * np.clip(t, 0, 1) ** 0.9) ** 0.8
    lab = np.stack([lightness, chroma * np.cos(hue), chroma * np.sin(hue)], axis=1)
    ramp = _oklab_to_srgb(lab)
    # Checked every eighth step: rounding to 8 bits jitters neighbouring steps.
    if not (np.diff(_srgb_to_oklab(ramp)[::8, 0]) > 0).all():
        raise RuntimeError("the similarity scale must get lighter monotonically")
    return ramp


def similarity_colours(clip: str, grid: str, key: str, name: str, ramp: np.ndarray) -> np.ndarray:
    sim = np.load(FEATURES / clip / grid / f"{key}.sim-{name}.npy").astype(np.float32)
    index = np.clip(sim, 0.0, 1.0) * (len(ramp) - 1)
    return ramp[(index + 0.5).astype(np.int32)]


# --------------------------------------------------------------------------
# Layout


def text_strip(width: int, height: int, text: str, size: int, colour=TEXT) -> np.ndarray:
    image = Image.new("RGB", (width, height), BACKGROUND)
    ImageDraw.Draw(image).text((1, height // 2), text.upper(), font=font(size), fill=colour, anchor="lm")
    return np.asarray(image)


def legend_strip(width: int, height: int, ramp: np.ndarray, size: int) -> np.ndarray:
    """The similarity scale with its end values, in text colour."""
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    face = font(size)
    bar_w, bar_h = int(size * 9), max(6, int(size * 0.7))
    title = "COSINE SIMILARITY TO THE RINGED PATCH"
    if draw.textlength(title, font=face) + bar_w + size * 6 > width:
        title = "COSINE SIMILARITY"
    draw.text((1, height // 2), title, font=face, fill=SUBTLE, anchor="lm")
    x = 1 + draw.textlength(title, font=face) + size * 1.6
    draw.text((x, height // 2), "0", font=face, fill=TEXT, anchor="lm")
    x += draw.textlength("0", font=face) + size * 0.7
    top = (height - bar_h) // 2
    bar = ramp[np.linspace(0, len(ramp) - 1, bar_w).astype(int)][None].repeat(bar_h, 0)
    image.paste(Image.fromarray(bar), (int(x), top))
    draw.rectangle([int(x) - 1, top - 1, int(x) + bar_w, top + bar_h], outline=SUBTLE)
    draw.text((x + bar_w + size * 0.7, height // 2), "1", font=face, fill=TEXT, anchor="lm")
    return np.asarray(image)


def ring(tile: np.ndarray, x: float, y: float, radius: float, alpha: float) -> np.ndarray:
    """A two-tone ring so it shows on light and dark footage alike."""
    if alpha <= 0:
        return tile
    marked = tile.copy()
    centre = (int(round(x)), int(round(y)))
    cv2.circle(marked, centre, int(round(radius)), BACKGROUND, max(4, int(radius * 0.5)), cv2.LINE_AA)
    cv2.circle(marked, centre, int(round(radius)), TEXT, max(2, int(radius * 0.22)), cv2.LINE_AA)
    return cv2.addWeighted(marked, alpha, tile, 1 - alpha, 0)


def compose(clip: str, tiles: list[str], cols: int, out: Path, tile_width: int, grid: str,
            align: str | None, poster_frame: int | None, crf: int, similarity: str | None,
            display_width: int = 1240, caption: str | None = None) -> dict:
    """display_width is how wide the video is shown on the page, in CSS pixels.
    Labels are sized to come out at about 10 pixels there. A caption is one
    line under the tiles of a PCA figure."""
    meta = json.loads((CLIPS / clip / "clip.json").read_text())
    fps = meta["fps"]
    grid_w, grid_h = (int(v) for v in grid.split("x"))
    scale = tile_width // grid_w
    tile_w, tile_h = grid_w * scale, grid_h * scale
    gap = max(6, round(tile_w * 0.02) // 2 * 2)
    font_size = max(10, round(10.5 * (cols * tile_w + (cols - 1) * gap) / display_width))
    label_h = round(font_size * 2.3) // 2 * 2
    folder = FEATURES / clip / grid

    reference = None
    ramp = query = None
    if similarity:
        ramp = similarity_ramp()
        query = json.loads((folder / "queries.json").read_text())[similarity]
    elif align and (folder / f"{align}.pca.npz").exists():
        reference = whitened(clip, grid, align)

    sources, frames = [], meta["frames"]
    for key in tiles:
        if key == "clip-frames":
            sources.append(sorted((CLIPS / clip / "frames").glob("*.png")))
            continue
        if similarity:
            rgb = similarity_colours(clip, grid, key, similarity, ramp)
        else:
            rgb = pca_colours(clip, grid, key, None if key == align else reference)
        frames = min(frames, len(rgb))
        sources.append(rgb)

    rows = -(-len(tiles) // cols)
    width = cols * tile_w + (cols - 1) * gap
    height = rows * (tile_h + label_h) + (rows - 1) * gap
    legend = None
    if similarity:
        legend = legend_strip(width, label_h, ramp, font_size)
    elif caption:
        legend = text_strip(width, label_h, caption, font_size, SUBTLE)
    if legend is not None:
        height += gap + label_h
    width += width % 2
    height += height % 2
    labels = [text_strip(tile_w, label_h, SHORT_NAMES.get(k, k), font_size) for k in tiles]

    out.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
         "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-movflags", "+faststart", "-an", str(out)],
        stdin=subprocess.PIPE,
    )
    if poster_frame is None:
        poster_frame = query["frame"] if similarity else frames // 2
    for index in range(frames):
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = BACKGROUND
        for slot, (key, source) in enumerate(zip(tiles, sources)):
            row, col = divmod(slot, cols)
            x, y = col * (tile_w + gap), row * (tile_h + label_h + gap)
            if key == "clip-frames":
                frame = cv2.imread(str(source[index]), cv2.IMREAD_COLOR)[:, :, ::-1]
                tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                if similarity:
                    # Ringed for the first second after the query frame, then faded out.
                    seconds = (index - query["frame"]) / fps
                    alpha = 1.0 if 0 <= seconds <= 1.0 else max(0.0, 1.0 - (seconds - 1.0) / 0.4) if seconds > 0 else 0.0
                    tile = ring(tile, (query["col"] + 0.5) * scale, (query["row"] + 0.5) * scale, scale * 1.6, alpha)
            else:
                tile = cv2.resize(source[index], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
                if similarity:
                    # Low values are the colour of the page, so the tile needs an edge.
                    cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), LINE, 1)
            canvas[y : y + tile_h, x : x + tile_w] = tile
            canvas[y + tile_h : y + tile_h + label_h, x : x + tile_w] = labels[slot]
        if legend is not None:
            top = rows * (tile_h + label_h + gap)
            canvas[top : top + label_h, : legend.shape[1]] = legend
        encoder.stdin.write(canvas.tobytes())
        if index == poster_frame:
            Image.fromarray(canvas).save(out.with_suffix(".jpg"), quality=88, optimize=True, progressive=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    info = {"file": str(out), "width": width, "height": height, "frames": frames, "fps": fps,
            "megabytes": round(out.stat().st_size / 1e6, 2)}
    print(f"{out.name}: {width}x{height}, {frames} frames, {info['megabytes']} MB")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("--tiles", nargs="+", required=True,
                        help="'clip-frames' for the input, otherwise encoder keys")
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--out", required=True, help="output name, without extension")
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--grid", default=f"{GRID_W}x{GRID_H}")
    parser.add_argument("--align", default="dinov3", help="reference model for the colour rotation")
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--similarity", default=None, help="name of a query made with vfm.features.similarity")
    parser.add_argument("--poster-frame", type=int, default=None)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--display-width", type=int, default=1240,
                        help="width at which the page shows the video, for sizing the labels")
    parser.add_argument("--caption", default=None, help="one line under the tiles of a PCA figure")
    args = parser.parse_args()
    for key in args.tiles:
        if key != "clip-frames" and key not in encoders.ENCODERS:
            raise SystemExit(f"unknown tile {key!r}")
    compose(args.clip, args.tiles, args.cols, RENDERS / args.clip / f"{args.out}.mp4", args.tile_width,
            args.grid, None if args.no_align else args.align, args.poster_frame, args.crf, args.similarity,
            args.display_width, args.caption)


if __name__ == "__main__":
    main()
