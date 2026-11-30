"""Run encoders over a prepared clip and store their dense features.

    python -m vfm.features.extract CLIP [MODEL ...] [--grid 64x36] [--force]

For every model this writes, under ``features/<clip>/<grid>/``:

    <model>.npy    float16 array (frames, grid_h, grid_w, channels)
    <model>.json   input size, parameter count, timing and memory

Each model's input is resized so that it yields exactly the requested token
grid, so all feature maps line up token for token. Models run one at a time
and are released before the next one loads; 8 GB of GPU memory is enough.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from vfm import encoders
from vfm.common import CLIPS, FEATURES, GRID_H, GRID_W


def read_frame(path, device) -> torch.Tensor:
    """A PNG frame as a (3, H, W) float tensor in [0, 1] on the device."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = torch.from_numpy(bgr[:, :, ::-1].copy()).to(device)
    return rgb.permute(2, 0, 1).float() / 255.0


def resize(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """The one resize every model shares: antialiased bicubic."""
    if frames.shape[-2:] == (height, width):
        return frames
    out = F.interpolate(frames, size=(height, width), mode="bicubic", antialias=True, align_corners=False)
    return out.clamp_(0.0, 1.0)


def run(clip: str, key: str, grid_w: int, grid_h: int, force: bool, device: str = "cuda") -> dict:
    out_dir = FEATURES / clip / f"{grid_w}x{grid_h}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{key}.json"
    if meta_path.exists() and not force:
        print(f"[{key}] already extracted")
        return json.loads(meta_path.read_text())

    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    if not paths:
        raise SystemExit(f"no frames for clip {clip!r}; run vfm.features.prepare_clip first")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    encoder, forward, params = encoders.load(key, device)
    load_seconds = time.time() - started
    height, width = grid_h * encoder.patch, grid_w * encoder.patch
    usable = len(paths)
    fps = json.loads((CLIPS / clip / "clip.json").read_text())["fps"]

    store = None
    latencies = []

    def keep(features: torch.Tensor, targets: list[int]) -> None:
        nonlocal store
        if not torch.isfinite(features).all():
            raise RuntimeError(f"{key}: non-finite features near frame {targets[0]}")
        if features.shape[1:3] != (grid_h, grid_w):
            raise RuntimeError(f"{key}: expected a {grid_h}x{grid_w} grid, got {tuple(features.shape)}")
        if store is None:
            store = np.lib.format.open_memmap(
                out_dir / f"{key}.npy", mode="w+", dtype=np.float16,
                shape=(usable, grid_h, grid_w, features.shape[-1]),
            )
        for feature, target in zip(features.cpu().numpy().astype(np.float16), targets):
            if target < usable:
                store[target] = feature

    def timed(indices: list[int]) -> torch.Tensor:
        batch = torch.stack([read_frame(paths[i], device) for i in indices])
        batch = resize(batch, height, width)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        features = forward(batch)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - tick) / len(indices))
        return features

    stride = None
    if encoder.sample_fps is None:
        for index in range(usable):
            keep(timed([index]), [index])
    else:
        # A video model sees the whole clip in one pass, sampled every `stride`
        # frames. It returns one map per pair of sampled frames (t, t + stride).
        # Shifting the start by one frame at a time gives such a map for every t.
        stride = max(1, round(fps / encoder.sample_fps))
        period = 2 * stride
        for offset in range(period):
            indices = list(range(offset, usable, stride))
            if len(indices) % 2:
                indices.append(min(indices[-1] + stride, usable - 1))
            keep(timed(indices), list(range(offset, usable, period)))
    store.flush()

    # The first passes include warm-up; the median ignores them.
    steady = latencies[2:] if len(latencies) > 4 else latencies
    meta = {
        "key": key,
        "name": encoder.name,
        "org": encoder.org,
        "year": encoder.year,
        "family": encoder.family,
        "supervision": encoder.supervision,
        "source": encoder.source,
        "licence": encoder.licence,
        "patch": encoder.patch,
        "input": [width, height],
        "grid": [grid_w, grid_h],
        "channels": int(store.shape[-1]),
        "frames": int(usable),
        "sampled_every_n_frames": stride,
        "params_millions": round(params, 1),
        "precision": "float16 autocast" if encoder.amp else "float32",
        "seconds_per_frame": round(statistics.median(steady), 4),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "load_seconds": round(load_seconds, 1),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[{key}] {meta['channels']} channels, {params:.0f}M params, input {width}x{height}, "
        f"{1 / meta['seconds_per_frame']:.1f} frames/s, peak {meta['peak_gpu_gb']} GB"
    )
    del forward, encoder, store
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*", help="encoder keys (default: all)")
    parser.add_argument("--grid", default=f"{GRID_W}x{GRID_H}", help="token grid as WIDTHxHEIGHT")
    parser.add_argument("--force", action="store_true", help="recompute existing features")
    args = parser.parse_args()
    grid_w, grid_h = (int(v) for v in args.grid.lower().split("x"))
    for key in args.models or list(encoders.ENCODERS):
        if key not in encoders.ENCODERS:
            raise SystemExit(f"unknown model {key!r}; choose from {', '.join(encoders.ENCODERS)}")
        run(args.clip, key, grid_w, grid_h, args.force)


if __name__ == "__main__":
    main()
