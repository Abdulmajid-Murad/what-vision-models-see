"""The vision transformer of Xiaomi's MiMo-V2.5, as a standalone module.

Adapted from ``modeling_mimo_v2.py`` in the XiaomiMiMo/MiMo-V2.5 repository
(Copyright 2026 Xiaomi Corporation and The HuggingFace Inc. team, Apache-2.0).
The arithmetic is unchanged. What differs from the original:

* only the vision tower is kept, so it loads without the 310B-parameter LLM;
* it takes a batch of images and returns a (B, H, W, C) grid: either the
  merged tokens the language model receives (the default, one per 32x32
  pixels) or the patch tokens before the merger (one per 16x16 pixels);
* windowed attention is computed in blocks of queries against only the keys
  inside their window. The result is the same as with the original's full
  N x N mask, and the memory needed no longer grows with N squared.

Architecture: 28 pre-norm blocks of width 1280 with RMSNorm, SwiGLU and
grouped-query attention (32 query heads sharing 8 key/value heads) with 2-D
rotary position embeddings. Blocks 0, 9, 18 and 27 attend globally. The others
attend within a window of 64 tokens on either side in a 1-D ordering of the
tokens, row-major for four blocks and then column-major for four blocks, and
carry a learned per-head bias towards the first token (an "attention sink").
Patches are 16x16 pixels over two frames; a still image is repeated twice.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(
    depth=28,
    hidden_size=1280,
    intermediate_size=4608,
    num_heads=32,
    num_kv_heads=8,
    head_dim=64,
    patch_size=16,
    temporal_patch_size=2,
    spatial_merge_size=2,
    out_hidden_size=4096,
    window=64,
    full_attention_blocks=(0, 9, 18, 27),
    # -1 full attention, 0 window over rows, 1 window over columns
    window_types=(-1, 0, 0, 0, 0, 1, 1, 1, 1) * 3 + (-1,),
)


QUERY_BLOCK = 1024  # queries per block of windowed attention


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_out = q.float() * cos + _rotate_half(q.float()) * sin
    k_out = k.float() * cos + _rotate_half(k.float()) * sin
    return q_out.to(q.dtype), k_out.to(k.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden)
        self.up_proj = nn.Linear(dim, hidden)
        self.down_proj = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, head_dim, use_sinks):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, head_dim
        self.qkv = nn.Linear(dim, (num_heads + 2 * num_kv_heads) * head_dim)
        self.proj = nn.Linear(num_heads * head_dim, dim)
        self.sinks = nn.Parameter(torch.zeros(num_heads)) if use_sinks else None

    def forward(self, x, rope, window):
        """x: (B, N, C). window: tokens visible on either side, or None for full attention."""
        batch, tokens, _ = x.shape
        q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        qkv = self.qkv(x)
        q = qkv[..., :q_dim].view(batch, tokens, self.num_heads, self.head_dim)
        k = qkv[..., q_dim : q_dim + kv_dim].view(batch, tokens, self.num_kv_heads, self.head_dim)
        v = qkv[..., q_dim + kv_dim :].view(batch, tokens, self.num_kv_heads, self.head_dim)
        q, k = _apply_rope(q, k, *rope)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

        scale = self.head_dim**-0.5
        if window is None:
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        else:
            out = torch.cat(
                [self._windowed(q, k, v, start, window, scale) for start in range(0, tokens, QUERY_BLOCK)],
                dim=2,
            )
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, -1))

    def _windowed(self, q, k, v, start, window, scale):
        """Attention for queries [start, start + QUERY_BLOCK) over the keys they can see."""
        tokens = q.shape[2]
        stop = min(tokens, start + QUERY_BLOCK)
        low, high = max(0, start - window), min(tokens, stop + window)
        query_at = torch.arange(start, stop, device=q.device)[:, None]
        key_at = torch.arange(low, high, device=q.device)[None, :]
        mask = torch.zeros(stop - start, high - low, device=q.device, dtype=q.dtype)
        mask = mask.masked_fill((query_at - key_at).abs() > window, float("-inf"))
        if self.sinks is not None and low == 0:
            # A per-head bias on attending to the first token of the sequence.
            mask = mask.expand(1, self.num_heads, -1, -1).clone()
            mask[..., 0] += self.sinks.view(1, self.num_heads, 1).to(q.dtype)
        return F.scaled_dot_product_attention(
            q[:, :, start:stop], k[:, :, low:high], v[:, :, low:high], attn_mask=mask, scale=scale
        )


class Block(nn.Module):
    def __init__(self, cfg, use_sinks):
        super().__init__()
        dim = cfg["hidden_size"]
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.attn = Attention(dim, cfg["num_heads"], cfg["num_kv_heads"], cfg["head_dim"], use_sinks)
        self.mlp = SwiGLU(dim, cfg["intermediate_size"])

    def forward(self, x, rope, window):
        x = x + self.attn(self.norm1(x), rope, window)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    """Joins each 2x2 block of patch tokens into one token for the language model."""

    def __init__(self, cfg):
        super().__init__()
        dim = cfg["hidden_size"]
        merged = dim * cfg["spatial_merge_size"] ** 2
        # The released checkpoint stores these layers without biases.
        self.ln_q = nn.LayerNorm(dim, eps=1e-6, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(merged, merged, bias=False),
            nn.GELU(),
            nn.Linear(merged, cfg["out_hidden_size"], bias=False),
        )


class MiMoVisionTransformer(nn.Module):
    def __init__(self, cfg: dict = CONFIG):
        super().__init__()
        self.cfg = cfg
        patch, frames = cfg["patch_size"], cfg["temporal_patch_size"]
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(
            3, cfg["hidden_size"], kernel_size=(frames, patch, patch), stride=(frames, patch, patch), bias=False
        )
        self.blocks = nn.ModuleList(
            Block(cfg, use_sinks=i not in cfg["full_attention_blocks"]) for i in range(cfg["depth"])
        )
        self.merger = PatchMerger(cfg)
        rope_dim = cfg["head_dim"] // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float) / rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _order(self, grid_h: int, grid_w: int, device):
        """Row and column positions of the tokens, in the model's 2x2-block order."""
        merge = self.cfg["spatial_merge_size"]
        rows = torch.arange(grid_h, device=device).unsqueeze(1).expand(-1, grid_w)
        cols = torch.arange(grid_w, device=device).unsqueeze(0).expand(grid_h, -1)

        def blocked(ids):
            ids = ids.reshape(grid_h // merge, merge, grid_w // merge, merge)
            return ids.permute(0, 2, 1, 3).flatten()

        return blocked(rows), blocked(cols)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, output: str = "merged") -> torch.Tensor:
        """pixel_values: (B, 3, H, W), already normalised.

        output="merged"   (B, H/32, W/32, 4096)  what the language model receives
        output="patches"  (B, H/16, W/16, 1280)  before the merger, after its LayerNorm
        output="raw"      (B, H/16, W/16, 1280)  the last block's output, unnormalised
        """
        cfg = self.cfg
        patch, frames, merge = cfg["patch_size"], cfg["temporal_patch_size"], cfg["spatial_merge_size"]
        batch, _, height, width = pixel_values.shape
        grid_h, grid_w = height // patch, width // patch
        if grid_h % merge or grid_w % merge:
            raise ValueError("the patch grid must have even height and width")
        tokens = grid_h * grid_w
        unit = merge * merge

        # A still image fills both frames of the tubelet.
        video = pixel_values.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        x = self.patch_embed.proj(video.to(self.patch_embed.proj.weight.dtype))  # (B, C, 1, gh, gw)
        x = x[:, :, 0].permute(0, 2, 3, 1)  # (B, gh, gw, C), raster order
        # Reorder into 2x2 blocks: the order the language model receives.
        x = x.reshape(batch, grid_h // merge, merge, grid_w // merge, merge, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(batch, tokens, -1)

        row_ids, col_ids = self._order(grid_h, grid_w, x.device)
        freqs = torch.outer(torch.arange(max(grid_h, grid_w), device=x.device, dtype=torch.float), self.inv_freq)
        emb = torch.cat((freqs[row_ids], freqs[col_ids]), dim=-1)
        emb = torch.cat((emb, emb), dim=-1)  # (N, head_dim)

        # Column-major order of the 2x2 blocks, used by the column-window blocks.
        units = torch.arange(tokens // unit, device=x.device).reshape(grid_h // merge, grid_w // merge)
        to_col = units.transpose(0, 1).reshape(-1)
        to_row = torch.argsort(to_col)

        def reorder(tensor, index, dim):
            shape = tensor.shape
            tensor = tensor.unflatten(dim, (-1, unit)).index_select(dim, index)
            return tensor.reshape(shape)

        col_emb = reorder(emb, to_col, 0)
        rope_row = (emb.cos(), emb.sin())
        rope_col = (col_emb.cos(), col_emb.sin())

        types = cfg["window_types"]
        for i, block in enumerate(self.blocks):
            kind = types[i]
            if kind == 1 and (i == 0 or types[i - 1] != 1):
                x = reorder(x, to_col, 1)
            if i > 0 and kind != 1 and types[i - 1] == 1:
                x = reorder(x, to_row, 1)
            full = i in cfg["full_attention_blocks"]
            x = block(x, rope_col if kind == 1 else rope_row, None if full else cfg["window"])

        if output != "raw":
            x = self.merger.ln_q(x)
        if output == "merged":
            # Each run of four tokens is one 2x2 block; the merger joins them.
            x = self.merger.mlp(x.reshape(batch, tokens // unit, -1))
            return x.reshape(batch, grid_h // merge, grid_w // merge, -1)
        # Back from 2x2-block order to a raster grid.
        x = x.reshape(batch, grid_h // merge, grid_w // merge, merge, merge, -1)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(batch, grid_h, grid_w, -1)


def load(path, device="cuda", dtype=torch.float32) -> MiMoVisionTransformer:
    from safetensors.torch import load_file

    state = {k.removeprefix("visual."): v for k, v in load_file(str(path)).items()}
    model = MiMoVisionTransformer()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"MiMo vision tower: missing {missing}, unexpected {unexpected}")
    return model.to(device=device, dtype=dtype).eval()
