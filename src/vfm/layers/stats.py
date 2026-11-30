"""Statistics of the residual stream after every block, on the stored frames.

    python -m vfm.layers.stats CLIP [MODEL ...]

Reads what vfm.layers.extract stored and writes, per model, under
``features/<clip>/layers/``:

    <model>.stats.json   one list per statistic, an entry per block, plus the
                         same statistics for the output after the final norm
    <model>.basis.npz    mean and first eight principal components per block
    <model>.cka.npy      linear CKA between every pair of blocks
    <model>.sample.npy   the tokens the CKA was computed on, centered, for
                         comparing models with each other (vfm.layers.cka)

The definitions are those of the first post (vfm.features.pca, vfm.features.position), applied to
each block: tokens with more than three times the median norm of their layer
are left out, cosines are taken after subtracting the mean token, and the
position readout is a ridge regression fitted on the clip and scored on
frames of random pixels.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from vfm.layers import tap as layers
from vfm.common import FEATURES
from vfm.layers.extract import apply_norm, open_layers
from vfm.features.pca import OUTLIER_FACTOR
from vfm.features.position import RIDGE, noise_similarity

COMPONENTS = 8
SAMPLE = 16384  # tokens per model for CKA, the same places in every model


def places(grid_h: int, grid_w: int, frames: int, device) -> torch.Tensor:
    rows, cols = torch.meshgrid(
        torch.linspace(-1, 1, grid_h, device=device), torch.linspace(-1, 1, grid_w, device=device), indexing="ij"
    )
    return torch.stack([cols, rows], dim=-1).reshape(-1, 2).double().repeat(frames, 1)


def layer_statistics(x: torch.Tensor, noise: torch.Tensor) -> tuple[dict, dict]:
    """x: (F, H, W, C) clip tokens of one layer, frames in pairs two apart. noise: (N, H, W, C)."""
    frames, grid_h, grid_w, channels = x.shape
    norms = x.norm(dim=-1)
    median = norms.median()
    inlier = norms <= OUTLIER_FACTOR * median
    flat = x.reshape(-1, channels)
    keep = inlier.reshape(-1)
    kept = flat[keep].double()
    mean = kept.mean(0)
    centered = kept - mean
    cov = centered.T @ centered / len(kept)
    values, vectors = torch.linalg.eigh(cov)
    values = values.flip(0).clamp_min(0)
    ratio = values / values.sum()
    components = vectors.flip(1)[:, :COMPONENTS].T.contiguous()

    unit = F.normalize(x - mean.float(), dim=-1)
    pair = inlier[:, :, :-1] & inlier[:, :, 1:]
    neighbor = ((unit[:, :, :-1] * unit[:, :, 1:]).sum(-1) * pair).sum() / pair.sum()
    pair_t = inlier[0::2] & inlier[1::2]
    temporal = ((unit[0::2] * unit[1::2]).sum(-1) * pair_t).sum() / pair_t.sum()

    # Position: a ridge readout fitted on the clip, scored on noise.
    place = places(grid_h, grid_w, frames, x.device)[keep]
    place_c = place - place.mean(0)
    xy = centered.T @ place_c / len(kept)
    penalty = RIDGE * cov.diagonal().mean()
    weights = torch.linalg.solve(cov + penalty * torch.eye(channels, dtype=torch.float64, device=x.device), xy)
    within = 1 - ((centered @ weights - place_c) ** 2).sum(0) / (place_c**2).sum(0)
    n = noise.reshape(-1, channels).double()
    n_place = places(grid_h, grid_w, noise.shape[0], x.device)
    n_keep = n.norm(dim=-1) <= OUTLIER_FACTOR * n.norm(dim=-1).median()
    n, n_place = n[n_keep] - n[n_keep].mean(0), n_place[n_keep] - n_place[n_keep].mean(0)
    on_noise = 1 - ((n @ weights - n_place) ** 2).sum(0) / (n_place**2).sum(0)
    similar = noise_similarity(noise)

    inlier_norms = norms[inlier]
    stats = {
        "norm_mean": float(inlier_norms.mean()),
        "norm_cv": float(inlier_norms.std() / inlier_norms.mean()),
        "norm_cv_all": float(norms.std() / norms.mean()),
        "norm_max_over_median": float(norms.max() / median),
        "outlier_share": float(1 - inlier.float().mean()),
        "mean_share": float(mean.pow(2).sum() / kept.pow(2).sum(1).mean()),
        "top1_variance": float(ratio[0]),
        "top3_variance": float(ratio[:3].sum()),
        "effective_rank": float(values.sum() ** 2 / (values**2).sum()),
        "neighbour_cosine": float(neighbor),
        "temporal_cosine": float(temporal),
        "position_within": float(within.mean()),
        "position_noise": float(on_noise.mean()),
        "position_noise_column": float(on_noise[0]),
        "position_noise_row": float(on_noise[1]),
        "noise_same_place_cosine": similar["same_place_cosine"],
        "noise_neighbour_cosine": similar["neighbour_cosine"],
        "noise_far_cosine": similar["far_cosine"],
        "noise_norm_over_clip": float(noise.norm(dim=-1).median() / median),
    }
    basis = {
        "mean": mean.float().cpu().numpy(),
        "components": components.float().cpu().numpy(),
        "std": (centered @ components.T).std(0).float().cpu().numpy(),
        "ratio": ratio[:64].float().cpu().numpy(),
        "inlier": inlier.cpu().numpy(),
    }
    return stats, basis


def linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """Linear CKA of two centered (n, c) matrices over the same n tokens."""
    cross = (a.T @ b).pow(2).sum()
    return float(cross / ((a.T @ a).pow(2).sum().sqrt() * (b.T @ b).pow(2).sum().sqrt()))


def run(clip: str, key: str, device: str = "cuda") -> None:
    folder = FEATURES / clip / "layers"
    store, meta = open_layers(clip, key)
    noise_store, _ = open_layers(clip, key, noise=True)
    frames, depth, grid_h, grid_w, channels = store.shape
    scale = meta["scale"]

    def layer(index: int, source=store) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(source[:, index])).to(device).float() * scale[index]

    generator = np.random.default_rng(0)
    sample_index = torch.from_numpy(np.sort(generator.choice(frames * grid_h * grid_w, SAMPLE, replace=False))).to(device)

    last = layer(depth - 1)
    last_norms = last.norm(dim=-1)
    last_inlier = last_norms <= OUTLIER_FACTOR * last_norms.median()
    last_mean = last[last_inlier].mean(0)
    stats: dict[str, list] = {}
    bases: dict[str, list] = {}
    samples = np.lib.format.open_memmap(
        folder / f"{key}.sample.npy", mode="w+", dtype=np.float16, shape=(depth, SAMPLE, channels)
    )
    previous = previous_mean = None
    for index in range(depth):
        x = layer(index)
        found, basis = layer_statistics(x, layer(index, noise_store))
        # How far this block moved the stream, and how close the stream is to where it ends.
        if previous is None:
            found["update_size"], found["cosine_to_previous"] = float("nan"), float("nan")
        else:
            found["update_size"] = float(((x - previous).norm(dim=-1) / previous.norm(dim=-1)).mean())
            found["cosine_to_previous"] = float(F.cosine_similarity(x, previous, dim=-1).mean())
        mean = torch.from_numpy(basis["mean"]).to(device)
        found["cosine_to_last"] = float(F.cosine_similarity(x - mean, last - last_mean, dim=-1).mean())
        # The stream after the last block is the sum of what the blocks added. The
        # share of it that this block wrote: its update projected on the final
        # vector, both centered. The shares of all blocks add up to one.
        # Tokens with an outlying norm after the last block are left out: a few of
        # them would otherwise decide the sum.
        update = (x - mean) if previous is None else (x - mean) - (previous - previous_mean)
        final = (last - last_mean)[last_inlier]
        found["write_share"] = float((update[last_inlier] * final).sum(-1).mean() / final.pow(2).sum(-1).mean())
        previous_mean = mean
        for name, value in found.items():
            stats.setdefault(name, []).append(round(value, 5))
        for name, value in basis.items():
            bases.setdefault(name, []).append(value)
        # Tokens for CKA: centered, outliers set to the mean, scaled to unit RMS.
        inlier = torch.from_numpy(basis["inlier"]).to(device).reshape(-1)[sample_index]
        sample = (x.reshape(-1, channels)[sample_index] - mean) * inlier.unsqueeze(-1)
        samples[index] = (sample / sample.pow(2).mean().sqrt()).half().cpu().numpy()
        previous = x
    samples.flush()

    # The output as the first post measured it: the last block through the final norm.
    output = apply_norm(last, meta["norm"])
    found, basis = layer_statistics(output, apply_norm(layer(depth - 1, noise_store), meta["norm"]))
    stats["output"] = {name: round(value, 5) for name, value in found.items()}

    # Kept in half precision on the GPU and widened a pair at a time: 40 blocks of 1,536 channels do not fit otherwise.
    del last, x, previous, output
    torch.cuda.empty_cache()
    loaded = torch.from_numpy(np.array(samples)).to(device)
    cka = np.eye(depth, dtype=np.float32)
    for a in range(depth):
        first = loaded[a].float()
        for b in range(a + 1, depth):
            cka[a, b] = cka[b, a] = linear_cka(first, loaded[b].float())
    np.save(folder / f"{key}.cka.npy", cka)
    np.savez(
        folder / f"{key}.basis.npz",
        output_mean=basis["mean"], output_components=basis["components"], output_std=basis["std"],
        **{name: np.stack(values) for name, values in bases.items() if name != "inlier"},
    )
    stats.update(key=key, depth=depth, channels=channels, has_final_norm=meta["norm"]["kind"] != "none")
    (folder / f"{key}.stats.json").write_text(json.dumps(stats) + "\n")
    best = int(np.argmax(stats["neighbour_cosine"]))
    print(
        f"[{key}] neighbor cosine: block 1 {stats['neighbour_cosine'][0]:.2f}, best {stats['neighbour_cosine'][best]:.2f} "
        f"at block {best + 1}, last {stats['neighbour_cosine'][-1]:.2f}, output {stats['output']['neighbour_cosine']:.2f}; "
        f"position on noise: best {max(stats['position_noise']):.2f} at block {int(np.argmax(stats['position_noise'])) + 1}, "
        f"output {stats['output']['position_noise']:.2f}"
    )
    del loaded
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    folder = FEATURES / args.clip / "layers"
    for key in args.models or [k for k in layers.POST_KEYS if (folder / f"{k}.json").exists()]:
        run(args.clip, key)


if __name__ == "__main__":
    main()
