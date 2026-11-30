"""RAEv2's latents of DINOv3-L through the linear probes of the layers post.

    python -m vfm.probes.raev2

RAEv2 (arXiv 2605.18324v2; code nanovisionx/RAEv2 at 8a0d238, DINOv3MultiLayerSimpleAddEncoder)
builds a multi-layer latent as

    every chosen layer through the final LayerNorm without scale and shift,
    the mean over the chosen layers,
    plus the mean over the image's patch tokens of the last layer after that LayerNorm.

Its K = 1 encoder is the last layer through that LayerNorm, with nothing added. Its released
K = 7 model reads every second layer from 12 to 24 and its K = 23 model layers 2 to 24 (counted
from one), where the paper says "the last K layers". The added mean token is not in the paper.

This builds those latents on the probe images, at the tokens of vfm.probes.bank, and fits the same
four probes on each (vfm.probes.fit.Probes.everything on one feature: standardized per channel, then
the fits). It also gives the PSNR of the linear pixel readout over all pixels, to set beside the
decoder PSNR that RAEv2 reports. The post's table uses the rows k1, released k7 and released k23.

Writes ``probes/check/dinov3.raev2.json``. The banked latents (15 GB) are deleted at the end.
GPU, about 17 minutes.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from vfm.layers import tap as layers
from vfm.probes import bank as B
from vfm.probes import fit as P
from vfm.common import PROBES

KEY, NAME = "dinov3", "dinov3-raev2"
EPS = 1e-5  # nn.LayerNorm(embed_dim, elementwise_affine=False), as RAEv2 sets model.norm
DEPTH = 24
# name, layers counted from one, whether the mean token of the last layer is added
RECIPES = [
    ("k1", [24], False),
    ("last 2", list(range(23, 25)), True),
    ("last 4", list(range(21, 25)), True),
    ("last 7", list(range(18, 25)), True),
    ("last 12", list(range(13, 25)), True),
    ("every second, 4 (18..24)", list(range(18, 25, 2)), True),
    ("released k7 (12, 14..24)", list(range(12, 25, 2)), True),
    ("released k23 (2..24)", list(range(2, 25)), True),
    ("all 24", list(range(1, 25)), True),
    ("released k7, no mean token", list(range(12, 25, 2)), False),
    ("released k23, no mean token", list(range(2, 25)), False),
    ("last 7, no mean token", list(range(18, 25)), False),
]


class Latents:
    """Stands in for vfm.layers.tap.Tapped in vfm.probes.bank: the "stream" it returns holds one latent per recipe."""

    def __init__(self, tapped):
        self.tapped, self.encoder = tapped, tapped.encoder

    def __call__(self, frames: torch.Tensor):
        stream, final = self.tapped(frames)  # (B, L, H, W, C), the residual stream after every layer
        assert stream.shape[1] == DEPTH
        with torch.inference_mode():
            normed = F.layer_norm(stream.float(), (stream.shape[-1],), eps=EPS)
            del stream
            token = normed[:, -1].mean(dim=(1, 2), keepdim=True)  # (B, 1, 1, C)
            out = []
            for _, chosen, add in RECIPES:
                latent = normed[:, [layer - 1 for layer in chosen]].mean(1)
                out.append(latent + token if add else latent)
            return torch.stack(out, dim=1), final


def bank() -> None:
    folder = PROBES / "bank" / NAME
    folder.mkdir(parents=True, exist_ok=True)
    tapped = layers.load(KEY, "cuda")
    latents = Latents(tapped)
    scale: dict = {}
    store = B.Bank(folder, scale)
    B.ade(latents, store, 4, "cuda")
    print("ade banked", flush=True)
    B.noise(latents, store, "cuda")
    B.nyu(latents, store, 4, "cuda")
    print("nyu banked", flush=True)
    meta = {
        "key": NAME, "depth": len(RECIPES), "patch": tapped.encoder.patch,
        "scale": [float(v) for v in scale["values"].tolist()], "norm": {"kind": "none"}, "clamped_values": store.clamped,
    }
    (folder / "meta.json").write_text(json.dumps(meta) + "\n")
    del tapped, latents
    torch.cuda.empty_cache()


def pixel_spread() -> tuple[float, float, int]:
    """Sums of squares of the mean color (times 256) and of the detail of the validation patches.

    Both are taken around the means of the training patches, as the R² of the pixel readouts are, so
    that (1 - R²) times each sum is the squared error of that part over all pixels."""
    def parts(x):
        x = np.asarray(x, np.float64).reshape(len(x), 256, 3) / 255
        color = x.mean(1)
        return color, x - color[:, None]

    train = np.load(PROBES / "ade" / "train.pixels.npy", mmap_mode="r").reshape(-1, 768)
    val = np.load(PROBES / "ade" / "val.pixels.npy", mmap_mode="r").reshape(-1, 768)
    mean_color, mean_detail, count = 0, 0, 0
    for at in range(0, len(train), 8000):
        color, detail = parts(train[at : at + 8000])
        mean_color, mean_detail, count = mean_color + color.sum(0), mean_detail + detail.sum(0), count + len(color)
    mean_color, mean_detail = mean_color / count, mean_detail / count
    spread_color, spread_detail = 0.0, 0.0
    for at in range(0, len(val), 8000):
        color, detail = parts(val[at : at + 8000])
        spread_color += ((color - mean_color) ** 2).sum()
        spread_detail += ((detail - mean_detail) ** 2).sum()
    return 256 * spread_color, spread_detail, len(val)


def main() -> None:
    folder = PROBES / "bank" / NAME
    started = time.time()
    try:
        bank()
        print(f"banked ({(time.time() - started) / 60:.1f} min)", flush=True)
        spread_color, spread_detail, tokens = pixel_spread()
        probes = P.Probes(NAME)
        rows = []
        for index, (name, chosen, add) in enumerate(RECIPES):
            scores = P.rounded(probes.everything([index]))
            probes.last_fit = None
            torch.cuda.empty_cache()
            mse = (spread_color * (1 - scores["colour_r2"]) + spread_detail * (1 - scores["detail_r2"])) / (tokens * 768)
            scores["linear_psnr"] = round(float(-10 * np.log10(mse)), 3)
            rows.append({"name": name, "layers": chosen, "mean_token": add, **scores})
            print(f"{name:30s} mIoU {scores['miou']:.3f}  depth {scores['depth_rmse']:.3f} m  detail {scores['detail_r2']:.3f}  "
                  f"color {scores['colour_r2']:.3f}  linear PSNR {scores['linear_psnr']:.2f} dB  "
                  f"(l2 {scores['semantic_l2']:g}, {(time.time() - started) / 60:.1f} min)", flush=True)
        (PROBES / "check").mkdir(parents=True, exist_ok=True)
        (PROBES / "check" / "dinov3.raev2.json").write_text(json.dumps({"encoder": KEY, "eps": EPS, "recipes": rows}, indent=1) + "\n")
    finally:
        for path in folder.glob("*.npy"):
            path.unlink()


if __name__ == "__main__":
    main()
