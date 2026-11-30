"""The vision encoder of Thinking Machines' Inkling 2 Small, as a standalone module.

Written from ``Inkling2VisionModel`` in transformers 5.23 (Apache-2.0) and the
shapes stored in the checkpoint. The arithmetic follows that implementation.
What differs from it:

* only the vision encoder and its projector are kept, so it loads without
  the 594B-parameter language model;
* it takes a batch of whole images, already normalised to [-1, 1], instead of
  a packed list of 40x40 crops, and keeps the patches in raster order. The
  reference orders them in 2x2 blocks. Attention does not depend on the
  order, so this changes only the order of some sums;
* it returns a (B, H, W, C) grid: either the merged tokens the language model
  receives (the default, one per 40x40 pixels) or the patch tokens before the
  merger (one per 20x20 pixels).

Architecture, the layout of Meta's PE-Lang L/14 with 20-pixel patches: a
linear patch embedding without bias, a learned 32x32 grid of absolute
position embeddings resized bilinearly to the patch grid, a class token in
front, a LayerNorm, then 23 pre-norm blocks of width 1024 (16 heads, GELU MLP
of 4096, LayerScale) with 2-D rotary positions in every attention layer.
There is no normalisation after the last block. The projector concatenates
each 2x2 block of patch tokens (4096 values) and maps them through
Linear -> GELU -> Linear, without biases, to the language model's width of
4608.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(
    depth=23,
    width=1024,
    heads=16,
    mlp=4096,
    patch=20,
    merge=2,
    pos_grid=32,
    projector_hidden=4096,
    out_width=4608,
    rope_theta=10000.0,
    eps=1e-5,
)


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Each interleaved channel pair (x1, x2) becomes (-x2, x1)."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _apply_rope(q, k, cos, sin):
    """q, k: (B, N, heads, head_dim); cos, sin: (N, head_dim)."""
    cos, sin = cos[:, None].float(), sin[:, None].float()
    q_out = q.float() * cos + _rotate_pairwise(q.float()) * sin
    k_out = k.float() * cos + _rotate_pairwise(k.float()) * sin
    return q_out.to(q.dtype), k_out.to(k.dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x, rope):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.heads, -1)
        k = self.k_proj(x).view(b, n, self.heads, -1)
        v = self.v_proj(x).view(b, n, self.heads, -1)
        q, k = _apply_rope(q, k, *rope)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.out_proj(out.transpose(1, 2).reshape(b, n, -1))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, mlp: int, eps: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, heads)
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.c_fc = nn.Linear(width, mlp)
        self.c_proj = nn.Linear(mlp, width)
        self.ls_1 = nn.Parameter(torch.ones(width))
        self.ls_2 = nn.Parameter(torch.ones(width))

    def forward(self, x, rope):
        x = x + self.ls_1 * self.self_attn(self.ln_1(x), rope)
        return x + self.ls_2 * self.c_proj(F.gelu(self.c_fc(self.ln_2(x))))


class Inkling2VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        c = CONFIG
        self.patch_embedding = nn.Linear(3 * c["patch"] ** 2, c["width"], bias=False)
        self.position_embedding = nn.Parameter(torch.zeros(c["pos_grid"] ** 2, c["width"]))
        self.class_embedding = nn.Parameter(torch.zeros(c["width"]))
        self.cls_position_embedding = nn.Parameter(torch.zeros(c["width"]))
        self.ln_pre = nn.LayerNorm(c["width"], eps=c["eps"])
        self.layers = nn.ModuleList(Block(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"]))
        self.proj_in = nn.Linear(c["merge"] ** 2 * c["width"], c["projector_hidden"], bias=False)
        self.proj_out = nn.Linear(c["projector_hidden"], c["out_width"], bias=False)

    @staticmethod
    def _rope(grid_h: int, grid_w: int, device):
        """cos and sin for the class token at (0, 0) and the patches at (row + 1, col + 1).

        Half of each head's channels rotate with the column and half with the
        row, at the same 16 frequencies, in interleaved pairs."""
        half = CONFIG["width"] // CONFIG["heads"] // 2
        exponents = torch.arange(0, half, 2, dtype=torch.float, device=device) / half
        inv_freq = 1.0 / (CONFIG["rope_theta"] ** exponents)
        rows = torch.arange(1, grid_h + 1, device=device).repeat_interleave(grid_w)
        cols = torch.arange(1, grid_w + 1, device=device).repeat(grid_h)
        rows = torch.cat([rows.new_zeros(1), rows])
        cols = torch.cat([cols.new_zeros(1), cols])
        freqs = torch.cat([cols[:, None] * inv_freq, rows[:, None] * inv_freq], dim=-1)
        freqs = freqs.repeat_interleave(2, dim=-1)  # (N + 1, head_dim), one angle per channel pair
        return freqs.cos(), freqs.sin()

    def _positions(self, grid_h: int, grid_w: int) -> torch.Tensor:
        """The 32x32 learned grid resized to the patch grid: (grid_h * grid_w, width)."""
        side = CONFIG["pos_grid"]
        table = self.position_embedding.float().reshape(1, side, side, -1).permute(0, 3, 1, 2)
        table = F.interpolate(table, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        return table[0].permute(1, 2, 0).reshape(grid_h * grid_w, -1)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, output: str = "merged") -> torch.Tensor:
        """pixel_values: (B, 3, H, W) in [-1, 1], with H and W multiples of 40.

        output="merged": (B, H/40, W/40, 4608), what the language model receives.
        output="patches": (B, H/20, W/20, 1024), the last block's patch tokens.
        """
        c = CONFIG
        patch, merge = c["patch"], c["merge"]
        batch, _, height, width = pixel_values.shape
        if height % (patch * merge) or width % (patch * merge):
            raise ValueError(f"input {width}x{height} is not a multiple of {patch * merge} pixels")
        grid_h, grid_w = height // patch, width // patch
        dtype = self.patch_embedding.weight.dtype

        # Each patch is flattened as (row, column, channel), as the reference does.
        x = pixel_values.to(dtype).permute(0, 2, 3, 1)
        x = x.reshape(batch, grid_h, patch, grid_w, patch, 3).permute(0, 1, 3, 2, 4, 5)
        x = self.patch_embedding(x.reshape(batch, grid_h * grid_w, -1))
        x = x + self._positions(grid_h, grid_w).to(x.dtype)
        cls = (self.class_embedding + self.cls_position_embedding).to(x.dtype)
        x = torch.cat([cls.expand(batch, 1, -1), x], dim=1)
        x = self.ln_pre(x)

        rope = self._rope(grid_h, grid_w, x.device)
        for layer in self.layers:
            x = layer(x, rope)

        x = x[:, 1:].reshape(batch, grid_h, grid_w, -1)
        if output == "patches":
            return x
        if output != "merged":
            raise ValueError(f"unknown output {output!r}")
        # Each 2x2 block of patches, concatenated row by row, is one language-model token.
        x = x.reshape(batch, grid_h // merge, merge, grid_w // merge, merge, -1).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(batch, grid_h // merge, grid_w // merge, -1)
        return self.proj_out(F.gelu(self.proj_in(x)))


def load(path, device="cuda", dtype=torch.float32) -> Inkling2VisionEncoder:
    from safetensors.torch import load_file

    state = {}
    for name, tensor in load_file(str(path)).items():
        name = name.removeprefix("model.visual.").removeprefix("backbone.").removeprefix("embeddings.")
        name = name.replace(".mlp.", ".").replace(".gamma", "")
        state[name] = tensor
    model = Inkling2VisionEncoder()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Inkling 2 vision encoder: missing {missing}, unexpected {unexpected}")
    return model.to(device=device, dtype=dtype).eval()
