"""Every block of an encoder, behind one interface.

``vfm.encoders`` gives the output of a model. This module gives the residual
stream after each of its transformer blocks, as a patch grid, for the
encoders that are plain stacks of blocks (all but the diffusion U-Net).

    tapped = layers.load("dinov3")
    stream, final = tapped(frames)   # (B, L, H, W, C) raw, (B, H, W, C) as in vfm.encoders

``stream[:, l]`` is what block ``l + 1`` adds to and what block ``l + 2``
reads: no normalization is applied. ``tapped.norm`` is the model's own final
normalization of patch tokens (identity where it has none), so that
``tapped.norm(stream[:, -1])`` equals ``final``; ``check()`` verifies that for
every encoder, and that its weights do not look untrained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from vfm import encoders

# key -> (name of the block stack, number of prefix tokens or None to ask the
# model, name of the final normalization or None)
_SPEC: dict[str, tuple[str, int | None, str | None]] = {
    "dinov2": ("encoder.layer", None, "layernorm"),
    "dinov3": ("model.layer", None, "norm"),
    "franca": ("blocks", 1, "norm"),
    "lingbot": ("blocks", 5, "norm"),
    "mae": ("blocks", None, "norm"),
    "clip": ("encoder.layers", 1, "post_layernorm"),
    "siglip2": ("encoder.layers", 0, "post_layernorm"),
    "siglip2-512": ("encoder.layers", 0, "post_layernorm"),
    "aimv2": ("encoder.layers", 0, "rms_norm"),
    "tipsv2": ("encoder.layer", None, "layernorm"),
    "pe-core": ("blocks", None, "norm"),
    "pe-spatial": ("blocks", None, "norm"),
    "deit3": ("blocks", None, "norm"),
    "sam3": ("backbone.layers", 0, None),
    "cradio": ("radio_model.model.blocks", None, None),
    "dune": ("blocks", 1, "norm"),
    "vjepa2": ("blocks", 0, "norm"),
    "vjepa21": ("blocks", 0, "norms_block.3"),
    "mimo-patches": ("blocks", 0, "merger.ln_q"),
    "inkling2-patches": ("layers", 1, None),
    "hy4-patches": ("layers", 0, "perceive.norm"),
}

_SPEC.update({key: e.blocks for key, e in encoders.ENCODERS.items() if e.blocks})  # encoders of other packages

KEYS = list(_SPEC)

# The twenty encoders of the post "What do vision foundation models see before the
# last layer?", in the order of its charts. Its scripts run on these when no model is
# named, whatever else is added above.
POST_KEYS = [
    "dinov2", "dinov3", "franca", "lingbot",
    "clip", "siglip2", "aimv2", "pe-core", "pe-spatial", "tipsv2",
    "mae", "vjepa2", "vjepa21", "deit3", "sam3",
    "cradio", "dune", "mimo-patches", "inkling2-patches", "hy4-patches",
]  # fmt: skip

# The depths at which V-JEPA 2.1 ViT-L applies its loss, each through a norm
# of its own (`hierarchical_layers` in Meta's code), as 1-based block numbers.
VJEPA21_SUPERVISED = (6, 12, 18, 24)


def _prefix(key: str, model) -> int:
    """How many tokens come before the patch tokens."""
    config = getattr(model, "config", None)
    if key in ("dinov2", "dinov3", "tipsv2"):
        return 1 + config.num_register_tokens
    if key == "cradio":
        return model.radio_model.num_summary_tokens if hasattr(model.radio_model, "num_summary_tokens") else (
            model.radio_model.model.patch_generator.num_skip
        )
    return model.num_prefix_tokens  # timm


def _blocks(model, name: str) -> list[torch.nn.Module]:
    stack = model.get_submodule(name)
    blocks = []
    for child in stack:
        # DUNE and other DINOv2-style code keep their blocks in chunks.
        if isinstance(child, (torch.nn.ModuleList, torch.nn.Sequential)):
            blocks += [b for b in child if not isinstance(b, torch.nn.Identity)]
        else:
            blocks.append(child)
    return blocks


def _mimo_raster(model, tokens: torch.Tensor, index: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """MiMo keeps its tokens in 2x2 blocks, row-major or column-major by layer."""
    cfg = model.cfg
    merge = cfg["spatial_merge_size"]
    unit = merge * merge
    batch = tokens.shape[0]
    if cfg["window_types"][index] == 1:
        units = torch.arange(grid_h * grid_w // unit, device=tokens.device).reshape(grid_h // merge, grid_w // merge)
        to_row = torch.argsort(units.transpose(0, 1).reshape(-1))
        tokens = tokens.unflatten(1, (-1, unit)).index_select(1, to_row).flatten(1, 2)
    tokens = tokens.reshape(batch, grid_h // merge, grid_w // merge, merge, merge, -1)
    return tokens.permute(0, 1, 3, 2, 4, 5).reshape(batch, grid_h, grid_w, -1)


@dataclass
class Tapped:
    encoder: encoders.Encoder
    depth: int
    params: float
    norm: Callable[[torch.Tensor], torch.Tensor]
    norm_name: str | None
    model: torch.nn.Module
    _run: Callable
    _taps: list
    _grid: Callable
    _state: dict

    @property
    def offload(self) -> bool:
        """Move every block's tokens to main memory as soon as the block has run.

        With it the stream comes back on the CPU. For a model so large that every block
        of an input does not fit on the GPU beside its weights."""
        return self._state["offload"]

    @offload.setter
    def offload(self, value: bool) -> None:
        self._state["offload"] = bool(value)

    def __call__(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """frames: (B, 3, H, W) in [0, 1] at the model's input size."""
        self._taps.clear()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.encoder.amp):
            final = self._run(frames).float()
            rows, cols = final.shape[1:3]
            stream = torch.stack([self._grid(t, i, rows, cols) for i, t in enumerate(self._taps)], dim=1)
        self._taps.clear()
        return stream, final

    def normed(self, stream: torch.Tensor) -> torch.Tensor:
        """The model's final normalization applied to any layer of the stream."""
        with torch.inference_mode():
            return self.norm(stream.float())


def load(key: str, device: str = "cuda") -> Tapped:
    if key not in _SPEC:
        raise KeyError(f"{key!r} has no block stack to tap; choose from {', '.join(KEYS)}")
    stack_name, skip, norm_name = _SPEC[key]
    encoder = encoders.ENCODERS[key]
    run, model = encoder.build(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    if skip is None:
        skip = _prefix(key, model)
    taps: list[torch.Tensor] = []
    state = {"offload": False}

    def hook(module, args, output):
        tokens = output[0] if isinstance(output, (tuple, list)) else output
        taps.append(tokens.float().cpu() if state["offload"] else tokens)

    blocks = _blocks(model, stack_name)
    for block in blocks:
        block.register_forward_hook(hook)

    def grid(tokens: torch.Tensor, index: int, rows: int, cols: int) -> torch.Tensor:
        if tokens.dim() == 4:  # SAM 3 keeps a (B, H, W, C) map
            return tokens
        if key == "mimo-patches":
            return _mimo_raster(model, tokens, index, rows, cols)
        custom = getattr(model, "tap_grid", None)  # a tower that keeps its tokens in another order brings its own
        if custom is not None:
            return custom(tokens, index, rows, cols)
        tokens = tokens[:, skip:]
        if key == "vjepa2":  # two identical frames make one tubelet
            tokens = tokens[:, : rows * cols]
        return tokens.reshape(tokens.shape[0], rows, cols, -1)

    norm_module = model.get_submodule(norm_name) if norm_name else torch.nn.Identity()
    if isinstance(norm_module, torch.nn.Identity):
        norm_name = None

    def norm(x: torch.Tensor) -> torch.Tensor:
        return norm_module.float()(x)

    return Tapped(encoder, len(blocks), params, norm, norm_name, model, run, taps, grid, state)


def check(keys: list[str]) -> None:
    """The last tap, through the final norm, must be the encoder's output."""
    import gc

    for key in keys:
        tapped = load(key)
        patch = tapped.encoder.patch
        torch.manual_seed(0)
        frames = torch.rand(2, 3, 12 * patch, 16 * patch, device="cuda")
        stream, final = tapped(frames)
        last = tapped.normed(stream[:, -1])
        error = ((last - final).norm() / final.norm()).item()
        norms = stream.float().norm(dim=-1).mean(dim=(0, 2, 3))
        untouched, total = encoders.untrained_norms(tapped.model)
        print(
            f"{key:18s} depth {tapped.depth:2d} width {stream.shape[-1]:4d} norm {str(tapped.norm_name):14s} "
            f"last-vs-output {error:.1e}  |x| first {norms[0]:.1f} mid {norms[len(norms) // 2]:.1f} last {norms[-1]:.1f} "
            f"max {stream.float().abs().max().item():.0f}  norm layers at their initial value {untouched}/{total}"
        )
        if total and untouched == total:
            raise SystemExit(f"{key}: every normalization layer is at weight 1 and bias 0, so these are random weights")
        del tapped, stream, final
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys

    check(sys.argv[1:] or POST_KEYS)
