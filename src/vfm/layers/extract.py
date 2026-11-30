"""Store the residual stream after every block, for a few frames of a clip.

    python -m vfm.layers.extract CLIP [MODEL ...] [--force]

For every model this writes, under ``features/<clip>/layers/``:

    <model>.npy        float16 (frames, blocks, grid_h, grid_w, channels): the clip
    <model>.noise.npy  the same for four frames of uniform random pixels
    <model>.json       which frames, the scale of each layer, the final norm

The frames are twelve pairs two frames apart, spread over the clip, so that
stability in time can be measured as in the first post. A layer is stored
divided by ``scale[layer]`` (a power of two), because the residual stream of
some models exceeds the range of float16; ``open_layers`` undoes it.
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

PAIRS = 12  # pairs of frames (t, t + 2)
NOISE_FRAMES = 4
HEADROOM = 8000.0  # stored values stay below this; float16 ends at 65504


def frame_indices(total: int) -> list[int]:
    starts = np.linspace(0, total - 3, PAIRS).round().astype(int)
    return [int(i) for start in starts for i in (start, start + 2)]


def norm_state(tapped: layers.Tapped) -> dict:
    """The final normalization as plain numbers, so it can be applied offline."""
    if tapped.norm_name is None:
        return {"kind": "none"}
    module = tapped.model.get_submodule(tapped.norm_name)
    state = {k: v.detach().float().cpu().numpy().tolist() for k, v in module.state_dict().items()}
    kind = "rms" if "rms" in type(module).__name__.lower() else "layer"
    return {"kind": kind, "eps": float(getattr(module, "eps", 1e-6)), **state}


def run(clip: str, key: str, force: bool, device: str = "cuda") -> None:
    out_dir = FEATURES / clip / "layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{key}.json"
    if meta_path.exists() and not force:
        print(f"[{key}] already extracted")
        return
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    picked = frame_indices(len(paths))
    tapped = layers.load(key, device)
    patch = tapped.encoder.patch
    height, width = GRID_H * patch, GRID_W * patch

    generator = torch.Generator(device=device).manual_seed(0)  # the noise frames of vfm.features.position
    noise = [torch.rand((1, 3, height, width), device=device, generator=generator) for _ in range(NOISE_FRAMES)]

    scale = None
    stores = {}
    for name, frames in (("", [resize(read_frame(paths[i], device)[None], height, width) for i in picked]), (".noise", noise)):
        for index, frame in enumerate(frames):
            stream, _ = tapped(frame)
            stream = stream[0].float()  # (L, H, W, C)
            if not torch.isfinite(stream).all():
                raise RuntimeError(f"{key}: non-finite stream")
            peak = stream.abs().amax(dim=(1, 2, 3))
            if scale is None:
                # Fixed from the first frame, with room for the others.
                scale = torch.clamp(2.0 ** torch.ceil(torch.log2(peak / HEADROOM)), min=1.0)
            if (peak / scale > 60000).any():
                raise RuntimeError(f"{key}: a layer exceeds float16 after scaling")
            if name not in stores:
                stores[name] = np.lib.format.open_memmap(
                    out_dir / f"{key}{name}.npy", mode="w+", dtype=np.float16, shape=(len(frames), *stream.shape)
                )
            stores[name][index] = (stream / scale.view(-1, 1, 1, 1)).half().cpu().numpy()
        stores[name].flush()

    meta = {
        "key": key,
        "name": tapped.encoder.name,
        "depth": tapped.depth,
        "channels": int(stores[""].shape[-1]),
        "patch": patch,
        "input": [width, height],
        "frames": picked,
        "noise_frames": NOISE_FRAMES,
        "scale": [float(s) for s in scale.tolist()],
        "params_millions": round(tapped.params, 1),
        "norm": norm_state(tapped),
    }
    meta_path.write_text(json.dumps(meta) + "\n")
    print(f"[{key}] {tapped.depth} blocks x {meta['channels']} channels, max scale {max(meta['scale']):.0f}")
    del tapped, stores
    gc.collect()
    torch.cuda.empty_cache()


def open_layers(clip: str, key: str, noise: bool = False):
    """(memmap, meta). Multiply layer l by meta['scale'][l] to get the stream."""
    folder = FEATURES / clip / "layers"
    meta = json.loads((folder / f"{key}.json").read_text())
    return np.load(folder / f"{key}{'.noise' if noise else ''}.npy", mmap_mode="r"), meta


def apply_norm(x: torch.Tensor, norm: dict) -> torch.Tensor:
    """The model's final normalization, from the numbers stored in the meta file."""
    if norm["kind"] == "none":
        return x
    weight = torch.tensor(norm["weight"], device=x.device, dtype=x.dtype)
    if norm["kind"] == "rms":
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm["eps"]) * weight
    # MiMo's last LayerNorm is stored without a bias.
    bias = torch.tensor(norm["bias"], device=x.device, dtype=x.dtype) if "bias" in norm else None
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, norm["eps"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("models", nargs="*", help="encoder keys (default: the twenty of the post, POST_KEYS)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for key in args.models or layers.POST_KEYS:
        run(args.clip, key, args.force)


if __name__ == "__main__":
    main()
