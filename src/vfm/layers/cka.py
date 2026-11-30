"""How alike two encoders are, block against block.

    python -m vfm.layers.cka ade      tokens of ADE20K validation images (vfm.probes.fit), the default
    python -m vfm.layers.cka clip     tokens of the clip (vfm.layers.stats)

Every encoder was probed at the same token positions of the same images, so
block i of one model and block j of another can be compared on the same
tokens. Two measures are written to ``probes/similarity.<source>.npz``:

    cka    linear centered kernel alignment (Kornblith et al., 2019). It
           weights directions by their variance, so it mostly compares what a
           PCA picture of the two blocks would show.
    knn    mutual nearest neighbors (Huh et al., 2024): the share of a
           token's 10 nearest tokens, by cosine after centering, that the two
           blocks agree on. It compares local structure and ignores scale.

Each is stored as one array per ordered pair of models, ``<a>|<b>`` of shape
(blocks of a, blocks of b), plus the list of models.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from vfm.layers import tap as layers
from vfm.common import FEATURES, PROBES
from vfm.layers.render import CLIP

NEIGHBORS = 10
KNN_TOKENS = 4096
DEVICE = "cuda"


def sample_path(source: str, key: str):
    if source == "ade":
        return PROBES / "results" / f"{key}.sample.npy"
    return FEATURES / CLIP / "layers" / f"{key}.sample.npy"


def neighbors(x: torch.Tensor) -> torch.Tensor:
    """(n, c) centered tokens -> (n, k) indices of each token's nearest tokens, sorted."""
    unit = F.normalize(x, dim=-1)
    similarity = unit @ unit.T
    similarity.fill_diagonal_(-2.0)
    return similarity.topk(NEIGHBORS, dim=-1).indices.sort(dim=-1).values


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean share of neighbors two (n, k) index sets have in common."""
    return float((a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", default="ade", choices=["ade", "clip"])
    args = parser.parse_args()
    keys = [k for k in layers.POST_KEYS if sample_path(args.source, k).exists()]

    # Pass 1: per model, the Gram norms for CKA and the neighbor sets.
    self_norm, near = {}, {}
    for key in keys:
        x = torch.from_numpy(np.load(sample_path(args.source, key))).to(DEVICE).float()
        self_norm[key] = torch.stack([(layer.T @ layer).pow(2).sum().sqrt() for layer in x])
        near[key] = torch.stack([neighbors(layer[:KNN_TOKENS]) for layer in x])
        del x
    torch.cuda.empty_cache()

    out = {}
    for a, b in itertools.combinations_with_replacement(keys, 2):
        xa = torch.from_numpy(np.load(sample_path(args.source, a))).to(DEVICE).float()
        xb = xa if a == b else torch.from_numpy(np.load(sample_path(args.source, b))).to(DEVICE).float()
        cka = torch.empty(len(xa), len(xb), device=DEVICE)
        for i in range(len(xa)):
            for j in range(len(xb)):
                cka[i, j] = (xa[i].T @ xb[j]).pow(2).sum() / (self_norm[a][i] * self_norm[b][j])
        knn = torch.tensor([[overlap(near[a][i], near[b][j]) for j in range(len(xb))] for i in range(len(xa))])
        out[f"cka:{a}|{b}"] = cka.cpu().numpy().astype(np.float32)
        out[f"knn:{a}|{b}"] = knn.numpy().astype(np.float32)
        last = out[f"cka:{a}|{b}"][-1, -1]
        best = out[f"cka:{a}|{b}"].max()
        print(f"{a:18s} {b:18s} CKA last-last {last:.3f}, best pair {best:.3f}; "
              f"kNN last-last {out[f'knn:{a}|{b}'][-1, -1]:.3f}", flush=True)
        del xa, xb
    np.savez(PROBES / f"similarity.{args.source}.npz", models=np.array(keys), **out)


if __name__ == "__main__":
    main()
