"""Second pass over a clip: every frame, every block, kept small, at twice the token grid.

    python -m vfm.layers.project CLIP [MODEL ...] [--force] [--shifts 2]

vfm.layers.extract keeps the full residual stream for 24 frames. A figure needs
all 135, but only a few numbers per token. With the bases that
vfm.layers.stats fitted, this writes ``features/<clip>/layers/<model>.fine.npz``.

A model gives 64x36 tokens per frame. For the pictures each frame is run
``shifts * shifts`` times (four by default), moved by half a patch to the left
and up in turn, and the token grids are interleaved: 128x72 values, each still
the token of one whole patch, with the patches of neighboring values
overlapping by half. The statistics of the post do not use this: they are
computed on the unshifted grid. With ``--shifts 1`` the file is
``<model>.proj.npz`` and holds the plain grid.

    pca        (frames, blocks + 1, H, W, 3) float16  first three principal components of each block,
                                                      each scaled to unit variance; the last entry is the
                                                      output, the last block after the model's final norm
    similarity (frames, blocks + 1, H, W) float16     cosine to the query patch of the clip, per block
    norm       (frames, blocks + 1, H, W) float16     token norm over the block's median
    semantic   (frames, blocks, H, W) uint8           class from the block's ADE20K probe (vfm.probes.fit)
    depth      (frames, blocks, H, W) float16         log depth from the block's NYU probe

The last two are written when the probes exist.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch
import torch.nn.functional as F

from vfm.layers import tap as layers
from vfm.common import CLIPS, FEATURES, GRID_H, GRID_W, PROBES
from vfm.features.extract import read_frame, resize

from vfm.layers.render import QUERIES

CHUNK = 8  # blocks projected at a time, so that the widest model fits beside its own weights


def fine_name(shifts: int) -> str:
    return "fine" if shifts > 1 else "proj"


def run(clip: str, key: str, force: bool, shifts: int = 2, device: str = "cuda") -> None:
    folder = FEATURES / clip / "layers"
    out = folder / f"{key}.{fine_name(shifts)}.npz"
    probes_path = PROBES / "results" / f"{key}.npz"
    if out.exists() and not force:
        print(f"[{key}] already projected")
        return
    basis = np.load(folder / f"{key}.basis.npz")
    # Every block, and the output after the final norm as one more entry.
    mean = torch.from_numpy(np.concatenate([basis["mean"], basis["output_mean"][None]])).to(device)  # (L + 1, C)
    components = torch.from_numpy(
        np.concatenate([basis["components"][:, :3], basis["output_components"][None, :3]])
    ).to(device)  # (L + 1, 3, C)
    std = torch.from_numpy(np.concatenate([basis["std"][:, :3], basis["output_std"][None, :3]])).to(device)  # (L + 1, 3)
    query = json.loads((FEATURES / clip / f"{GRID_W}x{GRID_H}" / "queries.json").read_text())[QUERIES[clip]]
    probes = None
    if probes_path.exists():
        loaded = np.load(probes_path)
        probes = {name: torch.from_numpy(loaded[name]).to(device).float()
                  for name in ("seg_weight", "seg_bias", "depth_weight", "depth_bias")}

    tapped = layers.load(key, device)
    patch = tapped.encoder.patch
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    depth = tapped.depth
    rows, cols = GRID_H * shifts, GRID_W * shifts
    arrays = {
        "pca": np.empty((len(paths), depth + 1, rows, cols, 3), dtype=np.float16),
        "similarity": np.empty((len(paths), depth + 1, rows, cols), dtype=np.float16),
        "norm": np.empty((len(paths), depth + 1, rows, cols), dtype=np.float16),
    }
    if probes is not None:
        arrays["semantic"] = np.empty((len(paths), depth, rows, cols), dtype=np.uint8)
        arrays["depth"] = np.empty((len(paths), depth, rows, cols), dtype=np.float16)
    target = median = None
    for index, path in enumerate(paths):
        frame = resize(read_frame(path, device)[None], GRID_H * patch, GRID_W * patch)
        for sy in range(shifts):
            for sx in range(shifts):
                dy, dx = sy * patch // shifts, sx * patch // shifts
                # The picture moved up and to the left; the edge that comes in repeats the last row and column.
                moved = F.pad(frame[:, :, dy:, dx:], (0, dx, 0, dy), mode="replicate") if dy or dx else frame
                stream, final = tapped(moved)

                def take(part: slice) -> torch.Tensor:
                    """Entries `part` of the stream with the output appended, (n, H, W, C) float32."""
                    blocks = stream[0, part.start : min(part.stop, depth)].float()
                    return torch.cat([blocks, final.float()]) if part.stop > depth else blocks

                place = (index, slice(None), slice(sy, None, shifts), slice(sx, None, shifts))
                norms = torch.cat([stream[0].norm(dim=-1), final.norm(dim=-1)]).float()
                if sy == 0 and sx == 0:
                    median = norms.flatten(1).median(dim=1).values[:, None, None]
                arrays["norm"][place] = (norms / median).half().cpu().numpy()
                first = index == query["frame"] and sy == 0 and sx == 0
                if first:
                    target = torch.empty(depth + 1, mean.shape[-1], device=device)
                if target is None:
                    raise RuntimeError("the query frame must come first")
                for at in range(0, depth + 1, CHUNK):
                    part = slice(at, min(at + CHUNK, depth + 1))
                    x = take(part)
                    centered = x - mean[part, None, None, :]
                    arrays["pca"][index, part, sy::shifts, sx::shifts] = (
                        torch.einsum("lhwc,lkc->lhwk", centered, components[part]) / std[part, None, None, :]
                    ).half().cpu().numpy()
                    unit = F.normalize(centered, dim=-1)
                    if first:
                        target[part] = unit[:, query["row"], query["col"]]
                    arrays["similarity"][index, part, sy::shifts, sx::shifts] = (
                        torch.einsum("lhwc,lc->lhw", unit, target[part]).half().cpu().numpy()
                    )
                    del centered, unit
                    if probes is not None and at < depth:
                        part = slice(at, min(at + CHUNK, depth))
                        x = x[: part.stop - part.start]
                        logits = torch.einsum("lhwc,lck->lhwk", x, probes["seg_weight"][part]) + probes["seg_bias"][part, None, None, :]
                        arrays["semantic"][index, part, sy::shifts, sx::shifts] = logits.argmax(-1).to(torch.uint8).cpu().numpy()
                        guess = torch.einsum("lhwc,lc->lhw", x, probes["depth_weight"][part]) + probes["depth_bias"][part, None, None]
                        arrays["depth"][index, part, sy::shifts, sx::shifts] = guess.half().cpu().numpy()
                        del logits, guess
                    del x
                del stream, final
    np.savez(out, **arrays)
    print(f"[{key}] projected {len(paths)} frames x {depth} blocks at {cols}x{rows}" + (" with probes" if probes is not None else ""), flush=True)
    del tapped
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--shifts", type=int, default=2, help="1 for the plain 64x36 grid")
    args = parser.parse_args()
    folder = FEATURES / args.clip / "layers"
    for key in args.models or [k for k in layers.POST_KEYS if (folder / f"{k}.basis.npz").exists()]:
        run(args.clip, key, args.force, args.shifts)


if __name__ == "__main__":
    main()
