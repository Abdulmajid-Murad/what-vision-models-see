"""Principal component analysis of the stored features of each model.

    python -m vfm.features.pca CLIP [MODEL ...] [--grid 64x36]

One PCA is fitted per model over every patch token of every frame of the clip
(no normalisation other than centring), so a colour means the same thing in
every frame. Tokens whose norm is more than three times the median norm are
left out of the fit. The rule matters for C-RADIOv4, which puts a few tokens
of about twenty times the usual norm at a fixed place in the top row; left
in, they would decide the principal components on their own. Such tokens are
still projected and drawn.

For each model this writes ``features/<clip>/<grid>/<model>.pca.npz``:

    projection   (frames, grid_h, grid_w, 3) coordinates on the first three components
    ratio        share of the variance carried by each of the first 64 components
    components   (3, channels) the directions themselves
    mean         (channels,) the feature mean
    norms        (frames, grid_h, grid_w) L2 norm of each token

and ``<model>.pca.json`` with summary statistics:

    top3_variance      share of variance the three colours can show
    effective_rank     participation ratio of the covariance spectrum
    neighbour_cosine   mean cosine between a token and the one to its right
    temporal_cosine    mean cosine between a token and the same token two frames later
                       (two, because a V-JEPA tubelet spans two frames)
    outlier_share      share of tokens left out of the fit

Cosines are taken after subtracting the feature mean.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from vfm import encoders
from vfm.common import FEATURES, GRID_H, GRID_W

OUTLIER_FACTOR = 3.0


def fit(path, device: str = "cuda") -> tuple[dict, dict]:
    features = np.load(path, mmap_mode="r")
    frames, grid_h, grid_w, channels = features.shape
    chunk = max(1, 8192 // channels)  # frames per step: fewer for wide features

    def block(start: int) -> torch.Tensor:
        return torch.from_numpy(np.array(features[start : start + chunk])).to(device).float()

    # Pass 1: token norms, to find outliers.
    norms = torch.empty(frames, grid_h, grid_w, device=device)
    for start in range(0, frames, chunk):
        norms[start : start + chunk] = block(start).norm(dim=-1)
    inlier = norms <= OUTLIER_FACTOR * norms.median()

    # Pass 2: mean and covariance of the inliers, in float64.
    total = torch.zeros(channels, dtype=torch.float64, device=device)
    outer = torch.zeros(channels, channels, dtype=torch.float64, device=device)
    raw_total, raw_outer = total.clone(), outer.clone()
    has_outliers = not bool(inlier.all())
    for start in range(0, frames, chunk):
        x = block(start).reshape(-1, channels).double()
        keep = inlier[start : start + chunk].reshape(-1)
        kept = x[keep]
        total += kept.sum(0)
        outer += kept.T @ kept
        if has_outliers:
            raw_total += x.sum(0)
            raw_outer += x.T @ x
    count = int(inlier.sum())
    mean = total / count
    values, vectors = torch.linalg.eigh(outer / count - torch.outer(mean, mean))
    values = values.flip(0).clamp_min(0)
    ratio = values / values.sum()
    components = vectors.flip(1)[:, :3].T.contiguous()

    raw_top3 = None
    if has_outliers:
        raw_mean = raw_total / inlier.numel()
        raw_values = torch.linalg.eigvalsh(raw_outer / inlier.numel() - torch.outer(raw_mean, raw_mean))
        raw_values = raw_values.flip(0).clamp_min(0)
        raw_top3 = float(raw_values[:3].sum() / raw_values.sum())

    # Pass 3: projections, and how similar neighbouring tokens are in space and time.
    projection = np.empty((frames, grid_h, grid_w, 3), dtype=np.float32)
    mean32, components32 = mean.float(), components.float()
    space_sum = time_sum = 0.0
    space_n = time_n = 0
    previous = None  # unit vectors of the two frames before the current block
    for start in range(0, frames, chunk):
        centred = block(start) - mean32
        projection[start : start + chunk] = (centred @ components32.T).cpu().numpy()
        unit = F.normalize(centred, dim=-1)
        ok = inlier[start : start + chunk]
        pair = ok[:, :, :-1] & ok[:, :, 1:]
        space_sum += float(((unit[:, :, :-1] * unit[:, :, 1:]).sum(-1) * pair).sum())
        space_n += int(pair.sum())
        joined = unit if previous is None else torch.cat([previous[0], unit])
        joined_ok = ok if previous is None else torch.cat([previous[1], ok])
        pair = joined_ok[:-2] & joined_ok[2:]
        time_sum += float(((joined[:-2] * joined[2:]).sum(-1) * pair).sum())
        time_n += int(pair.sum())
        previous = (joined[-2:], joined_ok[-2:])  # the last two frames seen so far

    values_cpu = values.cpu()
    arrays = {
        "projection": projection,
        "ratio": ratio[:64].float().cpu().numpy(),
        "components": components32.cpu().numpy(),
        "mean": mean32.cpu().numpy(),
        "norms": norms.cpu().numpy(),
    }
    norms_cpu = arrays["norms"]
    summary = {
        "top3_variance": round(float(ratio[:3].sum()), 4),
        "top1_variance": round(float(ratio[0]), 4),
        "effective_rank": round(float(values_cpu.sum() ** 2 / (values_cpu**2).sum()), 1),
        "neighbour_cosine": round(space_sum / space_n, 4),
        "temporal_cosine": round(time_sum / time_n, 4),
        "outlier_share": round(1 - count / inlier.numel(), 6),
        "outlier_norm_ratio": round(float(norms_cpu.max() / np.median(norms_cpu)), 2),
        "top3_variance_with_outliers": None if raw_top3 is None else round(raw_top3, 4),
        "channels": channels,
    }
    if has_outliers:
        where = torch.nonzero(~inlier.all(0)).cpu().numpy()
        summary["outlier_positions_xy"] = [[int(x), int(y)] for y, x in where]
    return arrays, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*")
    parser.add_argument("--grid", default=f"{GRID_W}x{GRID_H}")
    args = parser.parse_args()
    folder = FEATURES / args.clip / args.grid
    keys = args.models or [k for k in encoders.ENCODERS if (folder / f"{k}.npy").exists()]
    for key in keys:
        arrays, summary = fit(folder / f"{key}.npy")
        np.savez(folder / f"{key}.pca.npz", **arrays)
        (folder / f"{key}.pca.json").write_text(json.dumps(summary, indent=2) + "\n")
        extra = f", {100 * summary['outlier_share']:.2f}% outliers left out" if summary["outlier_share"] else ""
        print(
            f"[{key}] three components carry {100 * summary['top3_variance']:.1f}% of the variance, "
            f"effective rank {summary['effective_rank']}, neighbour cosine {summary['neighbour_cosine']:.2f}, "
            f"two frames apart {summary['temporal_cosine']:.2f}{extra}"
        )


if __name__ == "__main__":
    main()
