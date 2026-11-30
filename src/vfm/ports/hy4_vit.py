"""The vision encoder of Tencent's Hy4, as a standalone module.

Written from ``HYV4VLVisionModel`` in transformers (main branch at commit
42efcfde46, Apache-2.0) and the shapes stored in the checkpoint. The
arithmetic follows that implementation. What differs from it:

* only the vision transformer and its adapter are kept, so it loads without
  the 770B-parameter language model;
* it takes a batch of whole images, already normalized to [-1, 1], instead of
  a packed list of 16x16 crops. The reference keeps the patches in raster
  order as well, so nothing is reordered;
* it returns a (B, H, W, C) grid: the patch tokens after the adapter's norm
  (``patches``, one per 16x16 pixels), the same before that norm (``raw``),
  or the merged tokens the language model receives (``merged``, one per
  32x32 pixels).

Architecture: a plain pre-norm ViT of SigLIP's layout at the size SigLIP 2
calls g-opt/16. A convolutional patch embedding with bias, a learned 128x128
grid of absolute position embeddings resized bilinearly to the patch grid,
then 40 blocks of width 1536 (16 heads, GELU MLP of 6144, LayerNorm). No
class token, no register tokens and no rotary positions. There is no
normalization after the last block inside the transformer: the adapter starts
with an RMSNorm, which plays that role. The adapter then merges each 2x2
block of patch tokens with a strided convolution (1536 -> 6144), GELU and a
1x1 convolution to the language model's width of 6144.

The checkpoint names the tensors as Tencent's own code does
(``vit.layers.N.input_layernorm``, ``mlp.dense_h_to_4h``, ``vit.perceive``),
and this module keeps those names so that the file loads as it is.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(
    depth=40,
    width=1536,
    heads=16,
    mlp=6144,
    patch=16,
    merge=2,
    pos_grid=128,
    out_width=6144,
    eps=1e-5,
)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.o_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        q, k, v = (
            proj(x).view(batch, tokens, self.heads, -1).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(out.transpose(1, 2).reshape(batch, tokens, -1))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(width, hidden)
        self.dense_4h_to_h = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(x)))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, heads)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = MLP(width, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class Embeddings(nn.Module):
    def __init__(self, width: int, patch: int, pos_grid: int):
        super().__init__()
        self.pos_grid = pos_grid
        self.patch_embedding = nn.Conv2d(3, width, kernel_size=patch, stride=patch)
        # The first row is a class-token position that the model does not use.
        self.position_embedding = nn.Embedding(pos_grid * pos_grid + 1, width)

    def positions(self, rows: int, cols: int) -> torch.Tensor:
        """The learned grid resized to (rows, cols), with the reference's scale factor of (n + 0.1) / 128."""
        grid = self.position_embedding.weight[1:].reshape(1, self.pos_grid, self.pos_grid, -1).permute(0, 3, 1, 2).float()
        grid = F.interpolate(
            grid,
            scale_factor=((rows + 0.1) / self.pos_grid, (cols + 0.1) / self.pos_grid),
            mode="bilinear",
            align_corners=False,
        )
        return grid.permute(0, 2, 3, 1).reshape(1, rows * cols, -1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))  # (B, C, rows, cols)
        rows, cols = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return x + self.positions(rows, cols).to(x.dtype)


class Perceive(nn.Module):
    """The adapter: RMSNorm, a 2x2 merge by a strided convolution, GELU, a 1x1 convolution."""

    def __init__(self, width: int, merge: int, out_width: int, eps: float):
        super().__init__()
        self.norm = RMSNorm(width, eps)
        self.proj = nn.Sequential(
            nn.Conv2d(width, width * merge * merge, kernel_size=merge, stride=merge),
            nn.GELU(),
            nn.Conv2d(width * merge * merge, out_width, kernel_size=1),
        )
        # Appended to the end of every row of merged tokens in the language model's sequence. Not used here.
        self.image_newline = nn.Parameter(torch.zeros(out_width))

    def forward(self, tokens: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        x = self.norm(tokens)
        x = x.reshape(-1, rows, cols, x.shape[-1]).permute(0, 3, 1, 2)
        return self.proj(x).permute(0, 2, 3, 1)  # (B, rows / 2, cols / 2, out_width)


class Hy4Vision(nn.Module):
    def __init__(self, config: dict = CONFIG):
        super().__init__()
        self.cfg = dict(config)
        c = self.cfg
        self.embeddings = Embeddings(c["width"], c["patch"], c["pos_grid"])
        self.layers = nn.ModuleList(Block(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"]))
        self.perceive = Perceive(c["width"], c["merge"], c["out_width"], c["eps"])

    def forward(self, pixels: torch.Tensor, output: str = "patches") -> torch.Tensor:
        """pixels: (B, 3, H, W) in [-1, 1], H and W multiples of 16 (of 32 for ``merged``)."""
        rows, cols = pixels.shape[-2] // self.cfg["patch"], pixels.shape[-1] // self.cfg["patch"]
        x = self.embeddings(pixels)
        for block in self.layers:
            x = block(x)
        if output == "raw":
            return x.reshape(-1, rows, cols, x.shape[-1])
        if output == "patches":
            return self.perceive.norm(x).reshape(-1, rows, cols, x.shape[-1])
        return self.perceive(x, rows, cols)


def load(path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> Hy4Vision:
    from safetensors.torch import load_file

    state = {key.removeprefix("vit."): value for key, value in load_file(str(path)).items()}
    # 1.23B parameters: built without allocating or initializing them, then given the stored tensors.
    with torch.device("meta"):
        model = Hy4Vision()
    missing, unexpected = model.load_state_dict(state, strict=True, assign=True)
    assert not missing and not unexpected
    return model.to(device=device, dtype=dtype).eval()
