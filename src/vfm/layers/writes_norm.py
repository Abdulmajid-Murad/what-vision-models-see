"""The share of the final stream that the last layers wrote, counted after the final norm.

`write_share` of vfm.layers.stats is measured on the raw stream. A model's
output goes through its final norm, which can remove most of what a layer
added (MiMo-V2.5, Hy4). Here the norm is made linear as Gandelsman et al.
(arXiv 2310.05916, App. A.1) do: the scale is held at its value for the final
token, and the mean that a LayerNorm subtracts is split equally over the
2L + 1 components (the embedding, and attention and MLP of each layer). With z
the stream through that map, the share of the last layer is

    Cov(z_L - z_{L-1}, z_L) / Var(z_L)

over the tokens whose norm is ordinary after the last layer, as in vfm.layers.stats.
The last column splits the mean by each component's own mean instead, as a check.

Reads what vfm.layers.extract stored and writes nothing. CPU, under two minutes.

    python -m vfm.layers.writes_norm            # every encoder of the post
    python -m vfm.layers.writes_norm dinov3     # or some
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from vfm.common import FEATURES
from vfm.layers.tap import POST_KEYS
from vfm.layers.extract import apply_norm, open_layers
from vfm.layers.render import POST_CLIP
from vfm.features.pca import OUTLIER_FACTOR


class Covariance:
    """Cov(a, end) summed over the channels, from batches of paired tokens."""

    def __init__(self) -> None:
        self.n, self.a, self.b, self.ab = 0, 0.0, 0.0, 0.0

    def add(self, a: np.ndarray, b: np.ndarray) -> None:
        self.n += len(a)
        self.a, self.b = self.a + a.sum(0), self.b + b.sum(0)
        self.ab += float((a * b).sum())

    def value(self) -> float:
        return self.ab / self.n - float((self.a / self.n) @ (self.b / self.n))


def shares(clip: str, key: str) -> dict:
    store, meta = open_layers(clip, key)
    frames, depth, _, _, channels = store.shape
    norm = meta["norm"]

    def stream(frame: int, index: int) -> np.ndarray:
        x = np.array(store[frame, index], dtype=np.float32).reshape(-1, channels)
        return x.astype(np.float64) * meta["scale"][index]

    last = depth - 1
    norms = np.stack([np.linalg.norm(stream(f, last), axis=1) for f in range(frames)])
    keep = norms <= OUTLIER_FACTOR * np.median(norms)
    taps = {"last": depth - 2, "four": depth - 5, "end": last}
    found: dict[tuple[str, str], Covariance] = {}
    for frame in range(frames):
        x = {name: stream(frame, index)[keep[frame]] for name, index in taps.items()}
        end = x["end"]
        views = {"raw": x, "norm": x, "own": x}
        if norm["kind"] != "none":
            weight = np.array(norm["weight"], dtype=np.float64)
            if norm["kind"] == "rms":  # no mean to split
                scale = np.sqrt((end**2).mean(1, keepdims=True) + norm["eps"])
                views["norm"] = views["own"] = {k: v / scale * weight for k, v in x.items()}
            else:
                scale = np.sqrt(end.var(1, keepdims=True) + norm["eps"])
                mean = end.mean(1, keepdims=True)
                part = {k: (2 * index + 3) / (2 * depth + 1) for k, index in taps.items()}
                views["norm"] = {k: (v - part[k] * mean) / scale * weight for k, v in x.items()}
                views["own"] = {k: (v - v.mean(1, keepdims=True)) / scale * weight for k, v in x.items()}
            if frame == 0:  # the linear map must give the model's own output, up to the bias
                output = apply_norm(torch.from_numpy(end), norm).numpy() - np.array(norm.get("bias", 0.0))
                assert np.abs(output - views["norm"]["end"]).max() < 1e-4 * np.abs(output).max(), key
        for view, z in views.items():
            for name in taps:
                found.setdefault((view, name), Covariance()).add(z[name], z["end"])
    result = {
        (view, name): 1 - found[view, name].value() / found[view, "end"].value()
        for view in ("raw", "norm", "own")
        for name in ("last", "four")
    }
    stored = json.loads((FEATURES / clip / "layers" / f"{key}.stats.json").read_text())["write_share"][-1]
    assert abs(result["raw", "last"] - stored) < 1e-3, f"{key}: {result['raw', 'last']} against stored {stored}"
    result["kind"] = norm["kind"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="encoder keys (default: those of the post)")
    args = parser.parse_args()
    print(f"{'model':18s} {'norm':6s} | raw: last  last 4 | after norm: last  last 4 | own mean: last")
    for key in args.models or POST_KEYS:
        r = shares(POST_CLIP, key)
        print(f"{key:18s} {r['kind']:6s} | {r['raw', 'last']:9.4f} {r['raw', 'four']:7.4f} |"
              f" {r['norm', 'last']:16.4f} {r['norm', 'four']:7.4f} | {r['own', 'last']:14.4f}", flush=True)


if __name__ == "__main__":
    main()
