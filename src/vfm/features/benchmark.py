"""Time each encoder on one frame at the study's token grid.

    python -m vfm.features.benchmark [MODEL ...] [--clip defence] [--passes 20]

Run this with nothing else on the GPU. Each model is loaded alone, warmed up,
and timed over repeated forward passes on the same frame, with the GPU
synchronised around each pass. Reading and resizing the frame are not counted.
Results go to ``benchmark.json`` in the working directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time

import torch

from vfm import encoders
from vfm.common import CLIPS, GRID_H, GRID_W, LAB
from vfm.features.extract import read_frame, resize


def measure(key: str, frame: torch.Tensor, passes: int, device: str = "cuda") -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    encoder, forward, params = encoders.load(key, device)
    height, width = GRID_H * encoder.patch, GRID_W * encoder.patch
    # A video model is timed on a 16-frame clip and charged per frame.
    frames = 1 if encoder.sample_fps is None else 16
    batch = resize(frame.unsqueeze(0), height, width).repeat(frames, 1, 1, 1)
    repeats = max(3, passes // frames)
    for _ in range(3):
        forward(batch)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        forward(batch)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - tick) / frames)
    seconds = statistics.median(times)
    result = {
        "name": encoder.name,
        "params_millions": round(params, 1),
        "input": [width, height],
        "tokens_per_frame": GRID_W * GRID_H,
        "frames_per_pass": frames,
        "precision": "float16 autocast" if encoder.amp else "float32",
        "ms_per_frame": round(1000 * seconds, 1),
        "frames_per_second": round(1 / seconds, 2),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "passes": repeats,
    }
    del forward, encoder, batch
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--clip", default="defence")
    parser.add_argument("--passes", type=int, default=20)
    args = parser.parse_args()

    frame = read_frame(sorted((CLIPS / args.clip / "frames").glob("*.png"))[0], "cuda")
    path = LAB / "benchmark.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["_environment"] = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "grid": [GRID_W, GRID_H],
    }
    for key in args.models or list(encoders.ENCODERS):
        results[key] = measure(key, frame, args.passes)
        r = results[key]
        print(f"[{key}] {r['ms_per_frame']} ms/frame, {r['frames_per_second']} frames/s, peak {r['peak_gpu_gb']} GB")
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
