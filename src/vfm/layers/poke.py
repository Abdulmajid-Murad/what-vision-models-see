"""Change one patch of a frame and follow the change through the blocks.

    python -m vfm.layers.poke CLIP [MODEL ...]

Attention maps would show which tokens a block reads from, but every code
base exposes them differently and some not at all. This needs only forward
passes: one patch of the input is replaced by random pixels, and the residual
stream after every block is compared with that of the untouched frame. Where
the stream changed, and by how much, says how far the block lets one patch
reach.

For each of 24 patches (a 6x4 lattice, each poked in a pass of its own) of
each of three frames, and for each block, this stores the change of every
token relative to how far tokens are from each other,

    change = |stream(poked) - stream(clean)| / spread of the block,

where the spread is the RMS distance of the frame's ordinary tokens from
their mean token. Two obvious scales fail. The median token norm fails
because in some models most of a token's norm is a vector that all tokens
share (91% of the energy in MAE), so a change that is small against the norm
can be large against the differences between tokens. The spread over all
tokens fails where a few tokens have a very large norm: in SigLIP 2 it grows
sixfold at the block where they appear. So tokens with more than three times
the median norm of the block in the untouched frame, the outlier rule of the
other clip statistics, are left out of the spread and of the averages below.

The far tokens do not all move alike. In the encoders that have high-norm
tokens, a handful of far tokens move by more than the whole spread while the
rest hardly move, and an RMS over the far tokens is then decided by that
handful (in MiMo-V2.5 the RMS is 30% of the spread and the median 1%). So
the number the post quotes is the median over the far tokens, the change of a
typical one, and the handful is counted on its own. A token can also be
ordinary in the untouched frame and of outlying norm in the changed one, so
the medians and the second RMS below use the tokens that are ordinary in both
passes.

Everything runs in float32. Under float16 autocast the smallest changes, a
few thousandths of the spread, are close to what the rounding leaves.

The arrays go to ``features/<clip>/layers/<model>.poke.npz`` (``change``:
(pokes, blocks, H, W) float16 for the first frame, ``places``: (pokes, 2) row
and column), and ``<model>.poke.json`` has these numbers per block, averaged
over all pokes:

    far_median   median change of the tokens more than 8 tokens from the patch
                 that are ordinary in both passes: what a typical far token does
    near_median  the same for the tokens 1 to 8 tokens from it
    far_p99      the 99th percentile of the same far tokens
    far_jump     how many far tokens, of any norm, change by more than the spread
    far_flip     how many far tokens are ordinary in one pass and not in the other
    far_top      share of the squared change of the far tokens, of any norm, in
                 the 0.5% of them that change most
    far_rms      RMS change of the far tokens that are ordinary in both passes
    far_change   RMS change of the far tokens that are ordinary in the untouched frame
    near_change  RMS change of those 1 to 8 tokens from it
    self_change  change of the poked token itself
    moved        share of the other ordinary tokens that change by more than 5% of the spread
    far          share of the squared change of the ordinary tokens that is more than 8 tokens away
    far_all      the same share over all tokens
    reach        mean distance, in tokens, from the poked patch to where the
                 change is, weighted by the squared change
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from vfm.layers import tap as layers
from vfm.common import CLIPS, FEATURES, GRID_H, GRID_W
from vfm.features.extract import read_frame, resize
from vfm.features.pca import OUTLIER_FACTOR

LATTICE = (4, 6)  # rows, columns of poked patches
FAR = 8.0


def places() -> list[tuple[int, int]]:
    rows = np.linspace(4, GRID_H - 5, LATTICE[0]).round().astype(int)
    cols = np.linspace(5, GRID_W - 6, LATTICE[1]).round().astype(int)
    return [(int(r), int(c)) for r in rows for c in cols]


FRAMES = (60, 10, 110)  # the first is the one the video shows


def run(clip: str, key: str, device: str = "cuda") -> None:
    folder = FEATURES / clip / "layers"
    tapped = layers.load(key, device)
    tapped.encoder.amp = False  # float32: the smallest changes are near the resolution of float16
    patch = tapped.encoder.patch
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    generator = torch.Generator(device=device).manual_seed(0)
    rows, cols = torch.meshgrid(torch.arange(GRID_H, device=device), torch.arange(GRID_W, device=device), indexing="ij")
    spots = places()
    names = ("far_median", "near_median", "far_p99", "far_jump", "far_flip", "far_top", "far_rms",
             "far_change", "near_change", "self_change", "moved", "far", "far_all", "reach")
    summary = {name: [] for name in names}
    kept = []
    for frame_index in FRAMES:
        frame = resize(read_frame(paths[frame_index], device)[None], GRID_H * patch, GRID_W * patch)
        clean, _ = tapped(frame)
        clean = clean[0].float()  # (L, H, W, C)
        norms = clean.norm(dim=-1)
        ordinary = norms <= OUTLIER_FACTOR * norms.flatten(1).median(dim=1).values[:, None, None]  # (L, H, W)
        count = ordinary.sum(dim=(1, 2))
        center = (clean * ordinary[..., None]).sum(dim=(1, 2)) / count[:, None]  # (L, C)
        spread = ((clean - center[:, None, None]).pow(2).sum(-1) * ordinary).sum(dim=(1, 2)).div(count).sqrt()  # (L,)
        for row, col in spots:
            poked = frame.clone()
            noise = torch.rand((3, patch, patch), device=device, generator=generator)
            poked[0, :, row * patch : (row + 1) * patch, col * patch : (col + 1) * patch] = noise
            stream, _ = tapped(poked)
            stream = stream[0].float()
            poked_norms = stream.norm(dim=-1)
            ordinary_poked = poked_norms <= OUTLIER_FACTOR * poked_norms.flatten(1).median(dim=1).values[:, None, None]
            both = ordinary & ordinary_poked
            change = (stream - clean).norm(dim=-1) / spread[:, None, None]  # (L, H, W)
            del stream
            if frame_index == FRAMES[0]:
                kept.append(change.half().cpu().numpy())
            distance = ((rows - row).double().pow(2) + (cols - col).double().pow(2)).sqrt()
            everything = change.double().pow(2)
            energy = everything * ordinary
            total = energy.sum(dim=(1, 2))
            far, near = (distance > FAR) & ordinary, (distance > 0) & (distance <= FAR) & ordinary  # (L, H, W)
            others = (distance > 0) & ordinary
            away = (distance > FAR).expand_as(change)
            far_both, near_both = away & both, (distance > 0) & (distance <= FAR) & both
            flat = change.flatten(1)
            for name, mask, level in (("far_median", far_both, 0.5), ("near_median", near_both, 0.5), ("far_p99", far_both, 0.99)):
                summary[name].append(np.array([float(torch.quantile(flat[b][mask[b].flatten()], level)) for b in range(len(flat))]))
            summary["far_jump"].append(((change > 1.0) & away).double().sum(dim=(1, 2)).cpu().numpy())
            summary["far_flip"].append(((ordinary != ordinary_poked) & away).double().sum(dim=(1, 2)).cpu().numpy())
            squared = everything.flatten(1)[:, away[0].flatten()]  # (L, far tokens)
            top = squared.topk(max(1, round(0.005 * squared.shape[1])), dim=1).values.sum(1)
            summary["far_top"].append((top / squared.sum(1)).cpu().numpy())
            summary["far_rms"].append((everything * far_both).sum(dim=(1, 2)).div(far_both.sum(dim=(1, 2))).sqrt().cpu().numpy())
            summary["far_change"].append((energy * far).sum(dim=(1, 2)).div(far.sum(dim=(1, 2))).sqrt().cpu().numpy())
            summary["near_change"].append((energy * near).sum(dim=(1, 2)).div(near.sum(dim=(1, 2))).sqrt().cpu().numpy())
            summary["self_change"].append(change[:, row, col].double().cpu().numpy())
            summary["moved"].append((((change > 0.05) & others).double().sum(dim=(1, 2)) / others.sum(dim=(1, 2))).cpu().numpy())
            summary["far"].append(((energy * far).sum(dim=(1, 2)) / total).cpu().numpy())
            summary["far_all"].append(((everything * (distance > FAR)).sum(dim=(1, 2)) / everything.sum(dim=(1, 2))).cpu().numpy())
            summary["reach"].append(((energy * distance).sum(dim=(1, 2)) / total).cpu().numpy())
    np.savez(folder / f"{key}.poke.npz", change=np.stack(kept), places=np.array(spots))
    result = {name: [round(float(v), 5) for v in np.mean(values, axis=0)] for name, values in summary.items()}
    result.update(key=key, frames=list(FRAMES), pokes=len(spots) * len(FRAMES))
    (folder / f"{key}.poke.json").write_text(json.dumps(result) + "\n")
    print(f"[{key}] after the last block: a typical far token changes by {result['far_median'][-1]:.4f} of the spread "
          f"(99th percentile {result['far_p99'][-1]:.3f}, RMS {result['far_rms'][-1]:.3f}, RMS over the tokens ordinary in the "
          f"untouched frame {result['far_change'][-1]:.3f}); {result['far_jump'][-1]:.1f} far tokens change by more than the spread, "
          f"{result['far_flip'][-1]:.1f} change sides of the outlier rule, the top 0.5% hold {result['far_top'][-1]:.2f} of the far change; "
          f"near median {result['near_median'][-1]:.3f}, the poked one {result['self_change'][-1]:.2f}; "
          f"{100 * result['moved'][-1]:.0f}% of the other tokens move by more than 5%", flush=True)
    del tapped
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    for key in args.models or layers.POST_KEYS:
        try:
            run(args.clip, key)
        except Exception as error:  # one encoder that cannot be loaded should not stop the others
            print(f"[{key}] FAILED: {type(error).__name__}: {str(error)[:200]}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
