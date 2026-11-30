"""Videos of the post on intermediate layers.

    python -m vfm.layers.render sweep NAME --models dinov2 dinov3 ...   blocks side by side while the clip plays
    python -m vfm.layers.render depth NAME --models ...                 one frame, the picture moving through the blocks
    python -m vfm.layers.render query NAME --models ...                 similarity to the query patch, block by block
    python -m vfm.layers.render semantic NAME --models ...              the ADE20K probe's classes, block by block
    python -m vfm.layers.render depth-probe NAME --models ...           the NYU depth probe's output, block by block
    python -m vfm.layers.render poke NAME --models ...                  how far a replaced patch reaches, block by block
    python -m vfm.layers.render eomt NAME                               segmentation after each of EoMT's last blocks

Everything is drawn from what vfm.layers.project and vfm.eomt.layers stored.
The feature pictures have 128x72 values: every frame was run four times,
moved by half a patch, and the four token grids interleaved (vfm.layers.project).
The colors of a block are its first three principal components, as in the
first post. Two blocks of one model have unrelated components, so each block
is rotated (an orthogonal 3x3 matrix) to agree as well as possible with the
block after it, the last block with the model's output, and the output with
that of the reference model, which has the colors the first post gave it. A
structure that persists through the network therefore keeps its color.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps
from PIL import Image

from vfm.common import CLIPS, FEATURES, GRID_H, GRID_W, LAB, PROBES, RENDERS
from vfm.render import (AURORA, BACKGROUND, LINE, SHORT_NAMES, SUBTLE, TEXT, font, legend_strip, ring, rotation_to,
                    similarity_ramp, text_strip, to_rgb, whitened)

SLUG = "vision-foundation-models-layer-by-layer"
# The post is drawn on the clip of the first post. LAYERS_CLIP selects another clip for
# every script; QUERIES below also has a query for a clip of horses.
POST_CLIP = "defence"
CLIP = os.environ.get("LAYERS_CLIP") or POST_CLIP
# The pictures are drawn from vfm.layers.project --shifts 2: twice the token grid each way.
FINE = 2
# The query patch of each clip, a key of <features>/<clip>/<grid>/queries.json, and the name of its figure.
QUERIES = {"defence": "face", "horses": "horse"}
GRID = f"{GRID_W}x{GRID_H}"
REFERENCE = "dinov3"
FOLDER = FEATURES / CLIP / "layers"
NAMES = {**SHORT_NAMES, "mimo-patches": "MiMo-V2.5", "inkling2-patches": "Inkling 2 Small", "vjepa2": "V-JEPA 2",
         "vjepa21": "V-JEPA 2.1", "siglip2": "SigLIP 2", "dinov2": "DINOv2", "dinov3": "DINOv3", "franca": "Franca",
         "lingbot": "LingBot-Vision", "mae": "MAE", "clip": "CLIP", "pe-core": "PE-Core",
         "pe-spatial": "PE-Spatial", "tipsv2": "TIPSv2", "aimv2": "AIMv2", "deit3": "DeiT III", "sam3": "SAM 3",
         "cradio": "C-RADIOv4", "dune": "DUNE", "hy4-patches": "Hy4"}


@dataclass
class Tile:
    label: str | list[str]  # one label, or one per output frame
    frames: object  # (frames, h, w, 3) uint8 array, or a list of image paths
    edge: bool = False
    mark: object = None  # a ring at (col, row) in tokens, or a list of them, one per output frame
    progress: object = None  # how far through the network the tile is, 0 to 1, one value per output frame


def projections(key: str) -> dict:
    return np.load(FOLDER / f"{key}.{'fine' if FINE > 1 else 'proj'}.npz")


def reference_colors() -> tuple[np.ndarray, np.ndarray]:
    """The output of the reference model, whitened and turned to the colors the first post gave it.

    Returns (frames, H, W, 3) values on the fine grid and the mask of ordinary tokens. The sign and
    order of principal components are arbitrary, so the fine picture is rotated to agree with the
    first post's, compared where the two grids share tokens."""
    data = projections(REFERENCE)
    values = data["pca"][:, -1].astype(np.float64)
    inlier = data["norm"][:, -1].astype(np.float32) <= 3.0
    coarse, coarse_ok = whitened(CLIP, GRID, REFERENCE)
    frames = min(len(values), len(coarse))
    shared, shared_ok = values[:frames, ::FINE, ::FINE], inlier[:frames, ::FINE, ::FINE]
    both = shared_ok & coarse_ok[:frames]
    return values @ rotation_to(coarse[:frames][both], shared[both]), inlier


# The color scale of a component ends at most this many robust standard deviations from its median
# (vfm.render.to_rgb). Without it a few extreme tokens set the scale of the outputs of Hy4 and MiMo-V2.5,
# and of the blocks of AIMv2 and DeiT III that have high-norm tokens, and the rest of the tile is one color.
REACH = 3.0


def block_colors(key: str) -> np.ndarray:
    """uint8 (frames, blocks + 1, H, W, 3): PCA colors of every block and of the output, rotated into agreement."""
    cache = FOLDER / f"{key}.colors.npy"
    source = FOLDER / f"{key}.{'fine' if FINE > 1 else 'proj'}.npz"
    reference_source = FOLDER / f"{REFERENCE}.{'fine' if FINE > 1 else 'proj'}.npz"
    if cache.exists() and cache.stat().st_mtime > max(source.stat().st_mtime, reference_source.stat().st_mtime):
        return np.load(cache, mmap_mode="r")
    data = projections(key)
    pca, norm = data["pca"], data["norm"]
    frames, states = pca.shape[:2]
    fit = slice(0, frames, 5)
    reference, reference_ok = reference_colors()
    out = np.lib.format.open_memmap(cache.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=pca.shape)
    target, target_ok = reference[fit], reference_ok[fit]
    for state in range(states - 1, -1, -1):
        current = pca[:, state].astype(np.float64)
        inlier = norm[:, state].astype(np.float32) <= 3.0
        if key == REFERENCE and state == states - 1:
            rotated = reference
        else:
            both = inlier[fit] & target_ok
            rotated = current @ rotation_to(target[both], current[fit][both])
        out[:, state] = to_rgb(rotated, inlier, reach=REACH)
        target, target_ok = rotated[fit], inlier[fit]
    out.flush()
    del out
    cache.with_suffix(".tmp.npy").replace(cache)
    return np.load(cache, mmap_mode="r")


def picked_blocks(depth: int, count: int) -> list[int]:
    """`count` blocks evenly spaced up to the one before the last, zero-based."""
    return [max(0, round(depth * (i + 1) / (count + 1)) - 1) for i in range(count)]


def compose(tiles: list[Tile | None], cols: int, out: Path, tile_width: int, frames: int, fps: float,
            display_width: int, poster_frame: int, crf: int, legend: np.ndarray | None = None,
            caption: str | None = None, tile_height: int | None = None, titles: dict[int, str] | None = None) -> dict:
    """Lay tiles out in rows, each with its label under it, and encode a video and a still.

    A None in `tiles` leaves its slot empty, and the label of the tile before it may run into it.
    `titles` puts a line of text above the rows it names
    (by row index), and the tile labels of such a figure are drawn in the quieter text color.
    """
    titles = titles or {}
    scale = tile_width // GRID_W
    tile_w = GRID_W * scale
    tile_h = tile_height or GRID_H * scale
    gap = max(6, round(tile_w * 0.02) // 2 * 2)
    font_size = max(10, round(10.5 * (cols * tile_w + (cols - 1) * gap) / display_width))
    label_h = round(font_size * 2.3) // 2 * 2
    bar_h = max(2, round(font_size * 0.22))
    rows = -(-len(tiles) // cols)
    width = cols * tile_w + (cols - 1) * gap
    tops, y = [], 0
    for row in range(rows):
        y += label_h if row in titles else 0
        tops.append(y)
        y += tile_h + label_h + gap
    height = y - gap
    if legend is None and caption:
        legend = text_strip(width, label_h, caption, font_size, SUBTLE)
    if callable(legend):
        legend = legend(width, label_h, font_size)
    if legend is not None:
        height += gap + legend.shape[0]  # a swatch legend may wrap onto several lines
    width += width % 2
    height += height % 2
    strips: dict[tuple[str, int], np.ndarray] = {}
    label_colour = SUBTLE if titles else TEXT
    # How many empty slots follow each tile in its row: its label may use their width.
    spare = [0] * len(tiles)
    for slot in range(len(tiles) - 2, -1, -1):
        if tiles[slot + 1] is None and (slot + 1) % cols:
            spare[slot] = spare[slot + 1] + 1

    def strip(text: str, span: int) -> np.ndarray:
        if (text, span) not in strips:
            strips[text, span] = text_strip(tile_w + span * (tile_w + gap), label_h, text, font_size, label_colour)
        return strips[text, span]

    title_strips = {row: title_strip(width, label_h, text, font_size) for row, text in titles.items()}

    out.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
         "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-movflags", "+faststart", "-an", str(out)],
        stdin=subprocess.PIPE,
    )
    for index in range(frames):
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = BACKGROUND
        for row, title in title_strips.items():
            canvas[tops[row] - label_h : tops[row], : title.shape[1]] = title
        for slot, tile in enumerate(tiles):
            if tile is None:
                continue
            row, col = divmod(slot, cols)
            x, y = col * (tile_w + gap), tops[row]
            source = tile.frames[min(index, len(tile.frames) - 1)]
            if isinstance(source, (str, Path)):
                frame = cv2.imread(str(source), cv2.IMREAD_COLOR)[:, :, ::-1]
                picture = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            elif source.shape[0] > GRID_H * FINE:
                picture = cv2.resize(source, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            else:
                picture = cv2.resize(source, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
            if tile.mark is not None:
                mark = tile.mark[min(index, len(tile.mark) - 1)] if isinstance(tile.mark, list) else tile.mark
                picture = ring(picture, (mark[0] + 0.5) * scale, (mark[1] + 0.5) * scale, scale * 1.6, 1.0)
            if tile.edge:
                picture = picture.copy()
                cv2.rectangle(picture, (0, 0), (tile_w - 1, tile_h - 1), LINE, 1)
            canvas[y : y + tile_h, x : x + tile_w] = picture
            label = tile.label if isinstance(tile.label, str) else tile.label[min(index, len(tile.label) - 1)]
            label_strip = strip(label, spare[slot])
            canvas[y + tile_h : y + tile_h + label_h, x : x + label_strip.shape[1]] = label_strip
            if tile.progress is not None:
                # A line under the picture that fills as the tile moves through the network.
                done = float(tile.progress[min(index, len(tile.progress) - 1)])
                canvas[y + tile_h : y + tile_h + bar_h, x : x + tile_w] = LINE
                canvas[y + tile_h : y + tile_h + bar_h, x : x + round(done * tile_w)] = AURORA
        if legend is not None:
            top = tops[-1] + tile_h + label_h + gap
            canvas[top : top + legend.shape[0], : legend.shape[1]] = legend[:, : width]
        encoder.stdin.write(canvas.tobytes())
        if index == poster_frame:
            Image.fromarray(canvas).save(out.with_suffix(".jpg"), quality=88, optimize=True, progressive=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    info = {"file": str(out), "width": width, "height": height, "frames": frames,
            "megabytes": round(out.stat().st_size / 1e6, 2)}
    print(f"{out.name}: {width}x{height}, {frames} frames, {info['megabytes']} MB")
    return info


def clip_meta() -> dict:
    return json.loads((CLIPS / CLIP / "clip.json").read_text())


def input_tile(label: str = "Input clip", mark=None) -> Tile:
    return Tile(label, sorted((CLIPS / CLIP / "frames").glob("*.png")), mark=mark)


def title_strip(width: int, height: int, text: str, size: int) -> np.ndarray:
    """A row title in the text color, set low in its strip so it stays close to the row it names."""
    from PIL import ImageDraw

    image = Image.new("RGB", (width, height), BACKGROUND)
    ImageDraw.Draw(image).text((1, round(height * 0.68)), text.upper(), font=font(size), fill=TEXT, anchor="lm")
    return np.asarray(image)


def model_rows(head: Tile, rows: list[tuple[str, list[Tile]]], cols: int | None) -> tuple[list, int, dict]:
    """Tiles, columns and row titles for a figure with a row of tiles per model.

    Wide (`cols` None): every row starts with `head`, and each label gets the model's name in front.
    Narrow: `head` once, on a row of its own, then each model's tiles under a title with its name.
    """
    if cols is None:
        tiles = [t for name, row in rows for t in (head, *(replace(t, label=f"{name} · {t.label}") for t in row))]
        return tiles, 1 + len(rows[0][1]), {}
    tiles, titles = [head, *[None] * (cols - 1)], {}
    for name, row in rows:
        if len(row) != cols:
            raise ValueError(f"{name}: {len(row)} tiles for {cols} columns")
        titles[len(tiles) // cols] = name
        tiles += row
    return tiles, cols, titles


# --------------------------------------------------------------------------
# Figures


def sweep(models: list[str], out: Path, depths: int, tile_width: int, display_width: int, crf: int,
          with_input: bool = True, cols: int | None = None) -> dict:
    """A row per model: `depths` blocks at even steps and the output after the final norm, after the input
    (see model_rows for where it goes)."""
    meta = clip_meta()
    rows = []
    for key in models:
        colors = block_colors(key)
        depth = colors.shape[1] - 1
        row = [Tile(f"{block + 1}/{depth}", colors[:, block]) for block in picked_blocks(depth, depths)]
        rows.append((NAMES[key], [*row, Tile("output", colors[:, depth])]))
    if not with_input:
        tiles = [replace(t, label=f"{name} · {t.label}") for name, row in rows for t in row]
        return compose(tiles, cols or depths + 1, out, tile_width, meta["frames"], meta["fps"], display_width, 60, crf)
    tiles, cols, titles = model_rows(input_tile(), rows, cols)
    return compose(tiles, cols, out, tile_width, meta["frames"], meta["fps"], display_width, 60, crf, titles=titles)


def morph_tiles(models: list[str], frame: int, position: np.ndarray, names: dict | None = None) -> list[Tile]:
    """One tile per model on one frame of the clip, moving through the blocks as `position` goes from 0 to 1."""
    tiles = []
    for key in models:
        colors = np.asarray(block_colors(key)[frame]).astype(np.float32)  # (L + 1, H, W, 3), the last is the output
        depth = len(colors) - 1
        at = position * depth
        low = np.floor(at).astype(int)
        high = np.minimum(low + 1, depth)
        mix = (at - low)[:, None, None, None]
        frames = ((1 - mix) * colors[low] + mix * colors[high] + 0.5).astype(np.uint8)
        name = (names or NAMES)[key]
        labels = [f"{name} · output" if round(a) >= depth else f"{name} · {int(round(a)) + 1}/{depth}" for a in at]
        tiles.append(Tile(labels, frames, progress=position))
    return tiles


def similarity_morph_tiles(models: list[str], frame: int, position: np.ndarray, ramp: np.ndarray) -> list[Tile]:
    """As morph_tiles, for the cosine similarity to the query patch of the clip."""
    tiles = []
    for key in models:
        similarity = projections(key)["similarity"][frame].astype(np.float32)  # (L + 1, H, W), the last is the output
        depth = len(similarity) - 1
        at = position * depth
        low = np.floor(at).astype(int)
        high = np.minimum(low + 1, depth)
        mix = (at - low)[:, None, None]
        value = np.clip((1 - mix) * similarity[low] + mix * similarity[high], 0.0, 1.0)
        labels = [f"{NAMES[key]} · output" if round(a) >= depth else f"{NAMES[key]} · {int(round(a)) + 1}/{depth}" for a in at]
        tiles.append(Tile(labels, ramp[(value * (len(ramp) - 1) + 0.5).astype(np.int32)], edge=True, progress=position))
    return tiles


def morph_position(seconds: float, hold: float, fps: float) -> np.ndarray:
    """Where in the network each output frame is: a short stop on the first block, the sweep, a stop on the output."""
    return np.concatenate([np.zeros(int(0.6 * fps)), np.linspace(0, 1, int(seconds * fps)), np.ones(int(hold * fps))])


def depth_morph(models: list[str], out: Path, cols: int, tile_width: int, display_width: int, crf: int,
                frame: int = 60, seconds: float = 8.0, hold: float = 1.5, fps: float = 30.0,
                names: dict | None = None) -> dict:
    """One frame of the clip; time runs through the network, from the first block to the output."""
    position = morph_position(seconds, hold, fps)
    total = len(position)
    paths = sorted((CLIPS / CLIP / "frames").glob("*.png"))
    tiles = [Tile("Input frame", [paths[frame]] * total), *morph_tiles(models, frame, position, names)]
    return compose(tiles, cols, out, tile_width, total, fps, display_width, total - 1, crf,
                   caption="One frame · time runs from the first layer to the output")


def query(models: list[str], out: Path, depths: int, tile_width: int, display_width: int, crf: int, cols: int | None = None) -> dict:
    """Cosine similarity to the query patch of the clip, computed inside each block."""
    meta = clip_meta()
    ramp = similarity_ramp()
    query = json.loads((FEATURES / CLIP / GRID / "queries.json").read_text())[QUERIES[CLIP]]
    rows = []
    for key in models:
        similarity = projections(key)["similarity"].astype(np.float32)  # (F, L + 1, H, W), the last is the output
        depth = similarity.shape[1] - 1
        row = []
        for block in [*picked_blocks(depth, depths), depth - 1]:
            index = np.clip(similarity[:, block], 0.0, 1.0) * (len(ramp) - 1)
            row.append(Tile(f"{block + 1}/{depth}", ramp[(index + 0.5).astype(np.int32)], edge=True))
        rows.append((NAMES[key], row))
    tiles, cols, titles = model_rows(input_tile(mark=(query["col"], query["row"])), rows, cols)
    return compose(tiles, cols, out, tile_width, meta["frames"], meta["fps"], display_width, 0, crf,
                   legend=lambda width, height, size: legend_strip(width, height, ramp, size), titles=titles)


def poke(models: list[str], out: Path, depths: int, tile_width: int, display_width: int, crf: int,
         frame: int = 60, hold: float = 0.9, fps: float = 30.0, cols: int | None = None) -> dict:
    """One patch of a frame replaced by noise: how much every token changed, block by block.

    Time steps through the 24 poked patches. The scale is logarithmic, from a
    change of 1% of the block's spread (dark) to 100% (light); the spread is the
    RMS distance of the frame's ordinary tokens from their mean token.
    """
    ramp = similarity_ramp()
    paths = sorted((CLIPS / CLIP / "frames").glob("*.png"))
    steps = int(hold * fps)
    rows, heads = [], []
    for key in models:
        data = np.load(FOLDER / f"{key}.poke.npz")
        change, places = data["change"].astype(np.float32), data["places"]  # (P, L, H, W), (P, 2) row, col
        pokes, depth = change.shape[:2]
        total = pokes * steps
        which = np.repeat(np.arange(pokes), steps)
        marks = [(int(places[i][1]), int(places[i][0])) for i in which]
        heads.append(Tile("Input · noise in the ring", [paths[frame]] * total, mark=marks))
        level = np.clip(np.log10(np.maximum(change, 1e-6) / 0.01) / 2.0, 0.0, 1.0)
        row = []
        for block in [*picked_blocks(depth, depths), depth - 1]:
            colors = ramp[(level[:, block] * (len(ramp) - 1) + 0.5).astype(np.int32)]  # (P, H, W, 3)
            row.append(Tile(f"{block + 1}/{depth}", colors[which], edge=True))
        rows.append((NAMES[key], row))
    if any(head.mark != heads[0].mark for head in heads):
        raise ValueError("the models were poked in different places, so one input tile cannot stand for all")
    tiles, layout_cols, titles = model_rows(heads[0], rows, cols)
    caption = "Change of each token · log scale from 1% (dark) to 100% (light) of the spread of the tokens"
    return compose(tiles, layout_cols, out, tile_width, total, fps, display_width, steps * 9, crf,
                   caption=caption if cols is None else "Change of each token · log scale, 1% to 100%", titles=titles)


CLASS_HUES = [(57, 135, 229), (217, 89, 38), (25, 158, 112), (201, 133, 0), (213, 81, 129), (12, 163, 12),
              (144, 133, 233), (230, 103, 103)]
OTHER = (72, 86, 78)


def swatch_legend(entries: list[tuple[str, tuple[int, int, int]]]):
    """Color swatches with their names, for the foot of a figure. Wraps onto another line of the given
    height when the entries do not fit the width."""
    from PIL import ImageDraw

    def draw(width: int, height: int, size: int) -> np.ndarray:
        face = font(size)
        measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        box, after_box = int(size * 0.9), int(size * 0.6)
        lines, x = [[]], 1
        for name, color in entries:
            label = name.upper()
            length = measure.textlength(label, font=face)
            if lines[-1] and x + box + after_box + length > width:
                lines.append([])
                x = 1
            lines[-1].append((x, label, color))
            x += box + after_box + int(length + size * 1.8)
        image = Image.new("RGB", (width, height * len(lines)), BACKGROUND)
        pen = ImageDraw.Draw(image)
        for row, line in enumerate(lines):
            top = row * height
            for x, label, color in line:
                pen.rectangle([x, top + (height - box) // 2, x + box, top + (height + box) // 2], fill=color)
                pen.text((x + box + after_box, top + height // 2), label, font=face, fill=TEXT, anchor="lm")
        return np.asarray(image)

    return draw


def semantic(models: list[str], out: Path, depths: int, tile_width: int, display_width: int, crf: int, cols: int | None = None) -> dict:
    """The class a linear probe fitted on ADE20K reads from each block, on the clip."""
    meta = clip_meta()
    names = json.loads((PROBES / "ade" / "meta.json").read_text())["classes"]
    maps = {key: projections(key)["semantic"] for key in models}
    # Colors go to the classes the last blocks use most; the rest share a gray.
    counts = sum(np.bincount(m[:, -1].reshape(-1), minlength=len(names)) for m in maps.values())
    top = [int(c) for c in np.argsort(counts)[::-1][: len(CLASS_HUES)] if counts[c] > 0]
    palette = np.tile(np.array(OTHER, dtype=np.uint8), (len(names), 1))
    for color, index in zip(CLASS_HUES, top):
        palette[index] = color
    rows = []
    for key in models:
        depth = maps[key].shape[1]
        row = [Tile(f"{block + 1}/{depth}", palette[maps[key][:, block]]) for block in [*picked_blocks(depth, depths), depth - 1]]
        rows.append((NAMES[key], row))
    tiles, cols, titles = model_rows(input_tile(), rows, cols)
    legend = swatch_legend([(names[i], CLASS_HUES[n]) for n, i in enumerate(top)] + [("other", OTHER)])
    return compose(tiles, cols, out, tile_width, meta["frames"], meta["fps"], display_width, 60, crf, legend=legend,
                   titles=titles)


def depth_maps(models: list[str], out: Path, depths: int, tile_width: int, display_width: int, crf: int, cols: int | None = None) -> dict:
    """The depth a linear probe fitted on NYU Depth v2 reads from each block, on the clip. Near is bright (inferno)."""
    meta = clip_meta()
    ramp = (colormaps["inferno"](np.linspace(0.0, 1.0, 256))[:, :3] * 255 + 0.5).astype(np.uint8)
    rows = []
    for key in models:
        guess = projections(key)["depth"].astype(np.float32)  # log meters
        depth = guess.shape[1]
        low, high = np.log(1.0), np.log(6.0)
        row = []
        for block in [*picked_blocks(depth, depths), depth - 1]:
            near = 1.0 - np.clip((guess[:, block] - low) / (high - low), 0, 1)
            row.append(Tile(f"{block + 1}/{depth}", ramp[(near * (len(ramp) - 1) + 0.5).astype(np.int32)], edge=True))
        rows.append((NAMES[key], row))
    narrow = cols is not None
    tiles, cols, titles = model_rows(input_tile(), rows, cols)
    return compose(tiles, cols, out, tile_width, meta["frames"], meta["fps"], display_width, 60, crf, titles=titles,
                   caption="Depth read-out · bright is near" if narrow else "Linear read-out of depth · bright is near (1 m), dark is far (6 m)")


def _query_colors(count: int) -> np.ndarray:
    """A distinct, even-toned color per query: golden-angle steps of hue at one lightness (OKLCH)."""
    hue = np.arange(count) * 2.399963
    lightness, chroma = 0.72, 0.11
    lab = np.stack([np.full(count, lightness), chroma * np.cos(hue), chroma * np.sin(hue)], axis=1)
    lms = (lab @ np.array([[1.0, 1.0, 1.0], [0.3963377774, -0.1055613458, -0.0894841775],
                           [0.2158037573, -0.0638541728, -1.2914855480]])) ** 3
    rgb = lms @ np.array([[4.0767416621, -1.2684380046, -0.0041960863], [-3.3077115913, 2.6097574011, -0.7034186147],
                          [0.2309699292, -0.3413193965, 1.7076147010]])
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return (rgb * 255 + 0.5).astype(np.uint8)


def eomt(out: Path, cols: int, tile_width: int, display_width: int, crf: int) -> dict:
    """Panoptic segmentation read from EoMT after each of its last four blocks."""
    from PIL import ImageDraw

    meta = clip_meta()
    data = np.load(LAB / "eomt" / f"{CLIP}.npz")
    winner, classes, labels, blocks = data["winner"], data["classes"], data["labels"], data["blocks"]
    frames, read_outs, height, width = winner.shape
    scale = tile_width // GRID_W
    tile_w, tile_h = GRID_W * scale, GRID_H * scale
    colors = _query_colors(classes.shape[-1])
    paths = sorted((CLIPS / CLIP / "frames").glob("*.png"))
    face = font(max(10, round(tile_w / 44)))
    tiles = [input_tile()]
    for index in range(read_outs):
        pictures = np.empty((frames, tile_h, tile_w, 3), dtype=np.uint8)
        for f in range(frames):
            owner = cv2.resize(winner[f, index], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
            gray = cv2.cvtColor(cv2.resize(cv2.imread(str(paths[f])), (tile_w, tile_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            picture = np.repeat((gray[..., None] * 0.35).astype(np.uint8), 3, axis=2)
            has = owner >= 0
            picture[has] = (0.3 * picture[has] + 0.7 * colors[owner[has]]).astype(np.uint8)
            edge = np.zeros_like(has)
            edge[:, 1:] |= owner[:, 1:] != owner[:, :-1]
            edge[1:, :] |= owner[1:, :] != owner[:-1, :]
            picture[edge] = BACKGROUND
            image = Image.fromarray(picture)
            pen = ImageDraw.Draw(image)
            for query in np.unique(owner[has]):
                mask = owner == query
                if mask.mean() < 0.02:
                    continue
                ys, xs = np.nonzero(mask)
                name = str(labels[classes[f, index, query]]).split("-")[0]
                pen.text((float(np.median(xs)), float(np.median(ys))), name.upper(), font=face, fill=BACKGROUND, anchor="mm")
            pictures[f] = np.asarray(image)
        tiles.append(Tile(f"EoMT · read after layer {int(blocks[index])}/24", pictures))
    # Where the first read-out and the last disagree on the class of a pixel.
    pictures = np.empty((frames, tile_h, tile_w, 3), dtype=np.uint8)
    for f in range(frames):
        maps = []
        for index in (0, read_outs - 1):
            owner = cv2.resize(winner[f, index], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
            maps.append(np.where(owner >= 0, classes[f, index][np.maximum(owner, 0)], -1))
        gray = cv2.cvtColor(cv2.resize(cv2.imread(str(paths[f])), (tile_w, tile_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        picture = np.repeat((gray[..., None] * 0.35).astype(np.uint8), 3, axis=2)
        picture[maps[0] != maps[1]] = (147, 230, 198)
        pictures[f] = picture
    tiles.append(Tile(f"Class differs · layer {int(blocks[0])} against {int(blocks[-1])}", pictures))
    return compose(tiles, cols, out, tile_width, frames, meta["fps"], display_width, 60, crf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["sweep", "depth", "query", "semantic", "depth-probe", "eomt", "poke"])
    parser.add_argument("name")
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--depths", type=int, default=5)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--tile-width", type=int, default=256)
    parser.add_argument("--display-width", type=int, default=1240)
    parser.add_argument("--crf", type=int, default=27)
    args = parser.parse_args()
    out = RENDERS / CLIP / "layers" / f"{args.name}.mp4"
    if args.kind == "sweep":
        sweep(args.models, out, args.depths, args.tile_width, args.display_width, args.crf)
    elif args.kind == "depth":
        depth_morph(args.models, out, args.cols, args.tile_width, args.display_width, args.crf)
    elif args.kind == "semantic":
        semantic(args.models, out, args.depths, args.tile_width, args.display_width, args.crf)
    elif args.kind == "depth-probe":
        depth_maps(args.models, out, args.depths, args.tile_width, args.display_width, args.crf)
    elif args.kind == "eomt":
        eomt(out, args.cols, args.tile_width, args.display_width, args.crf)
    elif args.kind == "poke":
        poke(args.models, out, args.depths, args.tile_width, args.display_width, args.crf)
    else:
        query(args.models, out, args.depths, args.tile_width, args.display_width, args.crf)


if __name__ == "__main__":
    main()
