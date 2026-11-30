"""Cosine similarity between one query patch and every patch of a clip.

    python -m vfm.features.similarity CLIP NAME --frame 0 --x 0.42 --y 0.55 [MODEL ...]

The query is the patch token under the point (x, y), given as fractions of the
frame width and height, in one frame. Every model's features are centred with
that model's mean over the clip before the cosine is taken, which removes the
component all of its tokens share and makes the maps comparable across models.
Writes ``<model>.sim-<NAME>.npy`` (frames, grid_h, grid_w) next to the features.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from vfm import encoders
from vfm.common import FEATURES, GRID_H, GRID_W


def similarity(folder, key: str, frame: int, row: int, col: int, device: str = "cuda", chunk: int = 8) -> np.ndarray:
    features = np.load(folder / f"{key}.npy", mmap_mode="r")
    mean = torch.from_numpy(np.load(folder / f"{key}.pca.npz")["mean"]).to(device)

    def unit(block: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(block)).to(device).float() - mean
        return torch.nn.functional.normalize(x, dim=-1)

    query = unit(features[frame, row, col])
    out = np.empty(features.shape[:3], dtype=np.float16)
    for start in range(0, features.shape[0], chunk):
        out[start : start + chunk] = (unit(features[start : start + chunk]) @ query).cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("name")
    parser.add_argument("models", nargs="*")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--grid", default=f"{GRID_W}x{GRID_H}")
    args = parser.parse_args()

    grid_w, grid_h = (int(v) for v in args.grid.split("x"))
    col = min(grid_w - 1, int(args.x * grid_w))
    row = min(grid_h - 1, int(args.y * grid_h))
    folder = FEATURES / args.clip / args.grid
    keys = args.models or [k for k in encoders.ENCODERS if (folder / f"{k}.pca.npz").exists()]
    for key in keys:
        frames = np.load(folder / f"{key}.npy", mmap_mode="r").shape[0]
        sim = similarity(folder, key, min(args.frame, frames - 1), row, col)
        np.save(folder / f"{key}.sim-{args.name}.npy", sim)
        values = sim.astype(np.float32)
        print(f"[{key}] median {np.median(values):+.2f}, 99th percentile {np.percentile(values, 99):+.2f}")

    queries_path = folder / "queries.json"
    queries = json.loads(queries_path.read_text()) if queries_path.exists() else {}
    queries[args.name] = {"frame": args.frame, "x": args.x, "y": args.y, "row": row, "col": col}
    queries_path.write_text(json.dumps(queries, indent=2) + "\n")


if __name__ == "__main__":
    main()
