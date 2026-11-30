"""How much of a token's place in the frame can be read off its feature, linearly.

    python -m vfm.features.position [MODEL ...] [--clips defence] [--grid 64x36] [--noise] [--pixels]

A ridge regression is fitted from a model's patch features to the token's
column and row, on a clip. Scored on the clip it was fitted on (``within``) it
says little: inside one scene a readout can learn where things stand, the wall
at the top and the floor at the bottom. What the post reports is the score of
that readout on frames without a scene.

``--noise`` shows each encoder frames of uniform random pixels, which look the
same everywhere, and scores the readout on their tokens. Whatever it finds
there is position and nothing else. The score is the coefficient of
determination, averaged over the two coordinates (and over the clips, if
several are given). It is 0 for a readout that does no better than always
answering the middle of the frame, 1 for a perfect one, and below 0 for one
that does worse. A low score says that this readout does not carry over to
noise. It does not say that the features hold no position. (A uniform grey
frame would be the simpler control, but an encoder with rotary positions and
no class token gives every token of such a frame the same feature, so it can
show nothing.) ``by_penalty`` holds the same score for a ridge penalty ten
times smaller and ten times larger, to show how much it depends on that
choice.

The control also records three cosine similarities between tokens of the
noise frames, each frame centred by its own mean:

    same_place_cosine   the same token position in two different noise frames.
                        The two share no pixel, only their place, so this is
                        the direct measure of a map of the frame.
    neighbour_cosine    a token and the one to its right, in one frame.
    far_cosine          a token and the one half a frame to its right.

Neighbours alone do not show a map of the frame. Attention mixes every token
with the ones around it, and a U-Net upsamples, so two neighbours can be alike
because they have looked at the same noise. A map shows as a high
same_place_cosine, and as neighbours that are alike while tokens half a frame
apart are not. Centring per frame matters: with one mean over all noise
frames, a feature that every token of a frame shares, and that differs from
frame to frame, would count as similarity between neighbours.

``--pixels`` runs the same readout on the raw pixels of each 16-pixel patch,
which carry no position at all: the floor of the method.

With two clips (``--clips A B``) the readout fitted on one is also scored on
the other (``across``), each clip centred by its own mean feature, and
``strict`` is that score with the fitted regression applied unchanged. Two
scenes can still share a little layout (both brighter towards the top, say);
on the two unrelated scenes this was tried on, scores within 0.2 of zero
meant nothing. The post reports the noise score instead.

Tokens with more than three times the median norm are left out of every
statistic, as in vfm.features.pca. Results go to ``position.json`` in the working
directory.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from vfm import encoders
from vfm.common import CLIPS, FEATURES, GRID_H, GRID_W, LAB
from vfm.features.pca import OUTLIER_FACTOR

RIDGE = 0.1  # penalty, as a fraction of the mean eigenvalue of the feature covariance
PENALTIES = (0.01, 0.1, 1.0)  # the noise score is also given for these, to show what the choice is worth
FRAMES = 24  # frames used per clip, spread evenly
PIXELS = "pixels"  # the key of the control without a model: raw pixels as features
PIXEL_PATCH = 16


def patches_of(frames: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, 3, H, W) -> (B, H/patch, W/patch, 3*patch*patch): each patch's pixels as its feature."""
    b, c, h, w = frames.shape
    x = frames.reshape(b, c, h // patch, patch, w // patch, patch).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, h // patch, w // patch, -1)


def clip_pixels(clip: str, grid: str, device: str = "cuda") -> np.ndarray:
    """The pixel control's "features" of a clip: every frame, resized as for a 16-pixel-patch model."""
    from vfm.features.extract import read_frame, resize

    grid_w, grid_h = (int(v) for v in grid.split("x"))
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    frames = []
    for path in paths:
        frame = resize(read_frame(path, device)[None], grid_h * PIXEL_PATCH, grid_w * PIXEL_PATCH)
        frames.append(patches_of(frame, PIXEL_PATCH)[0].half().cpu().numpy())
    return np.stack(frames)


def moments(source, device: str = "cuda") -> dict:
    """Second moments of centred features and token positions over one clip.

    A ridge fit and its score on another clip need nothing else, so features
    of any width are handled a frame at a time. `source` is the path of a
    stored feature array, or the array itself.
    """
    features = source if isinstance(source, np.ndarray) else np.load(source, mmap_mode="r")
    frames, grid_h, grid_w, channels = features.shape
    picked = np.linspace(0, frames - 1, min(FRAMES, frames)).round().astype(int)
    limit = OUTLIER_FACTOR * float(np.median(np.linalg.norm(features[picked[0]].astype(np.float32), axis=-1)))
    rows, cols = torch.meshgrid(
        torch.linspace(-1, 1, grid_h, device=device), torch.linspace(-1, 1, grid_w, device=device), indexing="ij"
    )
    place_all = torch.stack([cols, rows], dim=-1).reshape(-1, 2).double()

    count = 0
    sum_x = torch.zeros(channels, dtype=torch.float64, device=device)
    sum_y = torch.zeros(2, dtype=torch.float64, device=device)
    xx = torch.zeros(channels, channels, dtype=torch.float64, device=device)
    xy = torch.zeros(channels, 2, dtype=torch.float64, device=device)
    yy = torch.zeros(2, dtype=torch.float64, device=device)
    for index in picked:
        x = torch.from_numpy(np.array(features[index])).to(device).float().reshape(-1, channels)
        keep = x.norm(dim=-1) <= limit
        x, y = x[keep].double(), place_all[keep]
        count += len(x)
        sum_x += x.sum(0)
        sum_y += y.sum(0)
        xx += x.T @ x
        xy += x.T @ y
        yy += (y**2).sum(0)
    mean_x, mean_y = sum_x / count, sum_y / count
    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "xx": xx / count - torch.outer(mean_x, mean_x),
        "xy": xy / count - torch.outer(mean_x, mean_y),
        "yy": yy / count - mean_y**2,
    }


def readout(m: dict, ridge: float = RIDGE) -> torch.Tensor:
    """Ridge weights (channels, 2) from features to (column, row)."""
    penalty = ridge * m["xx"].diagonal().mean()
    eye = torch.eye(m["xx"].shape[0], dtype=torch.float64, device=m["xx"].device)
    return torch.linalg.solve(m["xx"] + penalty * eye, m["xy"])


def score(weights: torch.Tensor, m: dict, fitted_on: dict | None = None) -> list[float]:
    """Coefficient of determination of a readout on a clip, per coordinate.

    The clip is centred by its own mean. With `fitted_on`, the moments of the
    clip the readout was fitted on, the regression is applied unchanged
    instead: its own mean and intercept, which leaves a constant offset in the
    predictions and adds its square to the residual.
    """
    residual = ((weights.T @ m["xx"]) * weights.T).sum(1) - 2 * (weights * m["xy"]).sum(0) + m["yy"]
    if fitted_on is not None:
        offset = weights.T @ (m["mean_x"] - fitted_on["mean_x"]) + fitted_on["mean_y"] - m["mean_y"]
        residual = residual + offset**2
    return (1 - residual / m["yy"]).tolist()


def sources(key: str, clips: list[str], grid: str) -> dict:
    """Where each clip's features come from: the stored array, or for the control the pixels."""
    if key == PIXELS:
        return {clip: clip_pixels(clip, grid) for clip in clips}
    return {clip: FEATURES / clip / grid / f"{key}.npy" for clip in clips}


def measure(key: str, clips: list[str], grid: str, source: dict) -> dict:
    data = {clip: moments(source[clip]) for clip in clips}
    result = {"within": {}, "across": {}, "strict": {}}
    for fit_on in clips:
        weights = readout(data[fit_on])
        for score_on in clips:
            column, row = score(weights, data[score_on])
            kind = "within" if fit_on == score_on else "across"
            result[kind][f"{fit_on}->{score_on}"] = {"column": round(column, 4), "row": round(row, 4)}
            if fit_on != score_on:
                column, row = score(weights, data[score_on], fitted_on=data[fit_on])
                result["strict"][f"{fit_on}->{score_on}"] = {"column": round(column, 4), "row": round(row, 4)}
    for kind in ("within", "across", "strict"):
        values = [v for pair in result[kind].values() for v in pair.values()]
        if values:
            result[f"{kind}_mean"] = round(float(np.mean(values)), 4)
        else:
            del result[kind]  # a single clip has nothing to be scored across
    return result


def noise_similarity(grids: torch.Tensor) -> dict:
    """How alike the tokens of noise frames are, (frames, H, W, C) -> three mean cosines.

    Every frame is centred by its own mean and outlying tokens are left out,
    of the mean and of the pairs. See the module docstring for what each of
    the three can and cannot show.
    """
    frames, _, grid_w, _ = grids.shape
    norms = grids.norm(dim=-1)
    inlier = norms <= OUTLIER_FACTOR * norms.median()
    weight = inlier.unsqueeze(-1).to(grids.dtype)
    mean = (grids * weight).sum((1, 2), keepdim=True) / weight.sum((1, 2), keepdim=True)
    unit = torch.nn.functional.normalize(grids - mean, dim=-1)

    def cosine(a: torch.Tensor, b: torch.Tensor, both: torch.Tensor) -> float:
        return float(((a * b).sum(-1) * both).sum() / both.sum())

    half = grid_w // 2
    pairs = [(i, j) for i in range(frames) for j in range(i + 1, frames)]
    return {
        "neighbour_cosine": cosine(unit[:, :, :-1], unit[:, :, 1:], inlier[:, :, :-1] & inlier[:, :, 1:]),
        "far_cosine": cosine(unit[:, :, :-half], unit[:, :, half:], inlier[:, :, :-half] & inlier[:, :, half:]),
        "same_place_cosine": float(np.mean([cosine(unit[i], unit[j], inlier[i] & inlier[j]) for i, j in pairs])),
    }


def noise(key: str, clips: list[str], grid: str, source: dict, frames: int = 4, device: str = "cuda") -> dict:
    """Score the readouts fitted on the clips on the tokens of random-noise frames."""
    grid_w, grid_h = (int(v) for v in grid.split("x"))
    fitted = {clip: moments(source[clip]) for clip in clips}
    if key == PIXELS:
        patch, video = PIXEL_PATCH, False

        def forward(frame):
            return patches_of(frame, PIXEL_PATCH).float()

    else:
        encoder, forward, _ = encoders.load(key, device)
        patch, video = encoder.patch, encoder.sample_fps is not None
    generator = torch.Generator(device=device).manual_seed(0)
    tokens = []
    for _ in range(frames):
        frame = torch.rand((1, 3, grid_h * patch, grid_w * patch), device=device, generator=generator)
        if video:
            frame = frame.repeat(2, 1, 1, 1)  # a video model needs a pair of frames
        tokens.append(forward(frame)[0])
    grids = torch.stack(tokens)
    similar = noise_similarity(grids)
    x = grids.reshape(frames * grid_h * grid_w, -1).double()
    rows, cols = torch.meshgrid(
        torch.linspace(-1, 1, grid_h, device=device), torch.linspace(-1, 1, grid_w, device=device), indexing="ij"
    )
    place = torch.stack([cols, rows], dim=-1).reshape(-1, 2).double().repeat(frames, 1)
    keep = x.norm(dim=-1) <= OUTLIER_FACTOR * x.norm(dim=-1).median()
    x, place = x[keep] - x[keep].mean(0), place[keep] - place[keep].mean(0)
    def scores(ridge: float) -> dict:
        found = {}
        for clip in clips:
            residual = ((x @ readout(fitted[clip], ridge) - place) ** 2).sum(0)
            column, row = (1 - residual / (place**2).sum(0)).tolist()
            found[clip] = {"column": round(column, 4), "row": round(row, 4)}
        return found

    def mean(found: dict) -> float:
        return round(float(np.mean([v for pair in found.values() for v in pair.values()])), 4)

    result = scores(RIDGE)
    result["mean"] = mean(result)
    result["by_penalty"] = {str(ridge): mean(scores(ridge)) for ridge in PENALTIES}
    result.update({name: round(value, 4) for name, value in similar.items()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--clips", nargs="+", default=["defence"], help="one clip, or two to also score across")
    parser.add_argument("--grid", default=f"{GRID_W}x{GRID_H}")
    parser.add_argument("--noise", action="store_true", help="also score the readouts on frames of random noise")
    parser.add_argument("--pixels", action="store_true", help="also run the control: raw pixels as features")
    args = parser.parse_args()

    folders = [FEATURES / clip / args.grid for clip in args.clips]
    keys = args.models or [k for k in encoders.ENCODERS if all((f / f"{k}.npy").exists() for f in folders)]
    if args.pixels:
        keys = [*keys, PIXELS] if args.models else [PIXELS]
    path = LAB / "position.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for key in keys:
        previous = results.get(key, {})
        source = sources(key, args.clips, args.grid)
        results[key] = measure(key, args.clips, args.grid, source)
        r = results[key]
        line = f"[{key}] position read on the clip it was fitted on: R2 {r['within_mean']:+.2f}"
        if "across_mean" in r:
            line += f", on the other clip: {r['across_mean']:+.2f} (unchanged readout: {r['strict_mean']:+.2f})"
        if args.noise:
            r["noise"] = n = noise(key, args.clips, args.grid, source)
            sweep = ", ".join(f"{value:+.2f}" for value in n["by_penalty"].values())
            line += (
                f", on noise: {n['mean']:+.2f} (penalty x0.1, x1, x10: {sweep}; "
                f"same place in another frame: {n['same_place_cosine']:+.2f}, "
                f"neighbours: {n['neighbour_cosine']:+.2f}, half a frame apart: {n['far_cosine']:+.2f})"
            )
        elif "noise" in previous:
            r["noise"] = previous["noise"]
        print(line)
        path.write_text(json.dumps(results, indent=2) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
