"""Run an encoder over the probing datasets and keep the tokens the probes use.

    python -m vfm.probes.bank MODEL [--only ade nyu spair noise]

Under ``probes/bank/<model>/`` this writes, for every block at once:

    ade.train.npy   float16 (blocks, 256000, channels)  sampled tokens of 8,000 images
    ade.val.npy     float16 (blocks, 128000, channels)
    noise.npy       float16 (blocks, 8192, channels)    every token of 8 frames of random pixels
    nyu.train.npy   float16 (blocks, 127200, channels)
    nyu.test.npy    float16 (blocks, 104640, channels)
    spair.json      keypoint transfer accuracy per block, computed here
    meta.json       the scale of each block (as in vfm.layers.extract), the final norm

These files are large (about 30 GB for a ViT-L) and are meant to be deleted
once vfm.probes.fit has read them.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vfm.layers import tap as layers
from vfm.common import DATASETS, PROBES
from vfm.features.extract import resize
from vfm.layers.extract import HEADROOM, norm_state

SPAIR_GRID = 48
NOISE_IMAGES = 8


class Bank:
    """Writes (blocks, tokens, channels) float16, each block divided by a fixed scale."""

    def __init__(self, folder, scale: dict):
        self.folder, self.scale, self.clamped = folder, scale, 0

    def open(self, name: str, tokens: int, depth: int, channels: int):
        self.store = np.lib.format.open_memmap(
            self.folder / f"{name}.npy", mode="w+", dtype=np.float16, shape=(depth, tokens, channels)
        )
        self.offset = 0

    def add(self, picked: torch.Tensor) -> None:
        """picked: (L, n, C) float tokens."""
        if "values" not in self.scale:
            peak = picked.abs().amax(dim=(1, 2))
            self.scale["values"] = torch.clamp(2.0 ** torch.ceil(torch.log2(peak / HEADROOM)), min=1.0)
        scaled = picked / self.scale["values"].view(-1, 1, 1)
        self.clamped += int((scaled.abs() > 65000).sum())
        self.store[:, self.offset : self.offset + picked.shape[1]] = scaled.clamp(-65000, 65000).half().cpu().numpy()
        self.offset += picked.shape[1]

    def close(self) -> None:
        assert self.offset == self.store.shape[1], (self.offset, self.store.shape)
        self.store.flush()
        del self.store


def _batches(images: np.ndarray, size: int, device: str):
    for start in range(0, len(images), size):
        batch = torch.from_numpy(np.ascontiguousarray(images[start : start + size])).to(device)
        yield start, batch.permute(0, 3, 1, 2).float() / 255.0


def _gather(stream: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """stream (B, L, H, W, C), tokens (B, T) row-major indices -> (L, B*T, C)."""
    b, depth, rows, cols, channels = stream.shape
    flat = stream.reshape(b, depth, rows * cols, channels)
    index = tokens[:, None, :, None].expand(b, depth, tokens.shape[1], channels)
    return flat.gather(2, index).permute(1, 0, 2, 3).reshape(depth, b * tokens.shape[1], channels).float()


def ade(tapped, bank: Bank, batch: int, device: str) -> None:
    patch = tapped.encoder.patch
    for split in ("train", "val"):
        images = np.load(PROBES / "ade" / f"{split}.images.npy", mmap_mode="r")
        tokens = torch.from_numpy(np.load(PROBES / "ade" / f"{split}.tokens.npy").astype(np.int64)).to(device)
        side = 32 * patch
        for start, frames in _batches(images, batch, device):
            stream, _ = tapped(resize(frames, side, side))
            if start == 0:
                bank.open(f"ade.{split}", tokens.numel(), stream.shape[1], stream.shape[-1])
            bank.add(_gather(stream, tokens[start : start + len(frames)]))
        bank.close()


def noise(tapped, bank: Bank, device: str) -> None:
    side = 32 * tapped.encoder.patch
    generator = torch.Generator(device=device).manual_seed(1)
    for index in range(NOISE_IMAGES):
        stream, _ = tapped(torch.rand((1, 3, side, side), device=device, generator=generator))
        if index == 0:
            bank.open("noise", NOISE_IMAGES * 1024, stream.shape[1], stream.shape[-1])
        bank.add(stream[0].flatten(1, 2).float())
    bank.close()


def nyu(tapped, bank: Bank, batch: int, device: str) -> None:
    patch = tapped.encoder.patch
    images = np.load(PROBES / "nyu" / "images.npy", mmap_mode="r")
    for split in ("train", "test"):
        index = np.load(PROBES / "nyu" / f"{split}.index.npy")
        tokens = torch.from_numpy(np.load(PROBES / "nyu" / f"{split}.tokens.npy").astype(np.int64)).to(device)
        for start in range(0, len(index), batch):
            frames = torch.from_numpy(images[index[start : start + batch]]).to(device).permute(0, 3, 1, 2).float() / 255.0
            stream, _ = tapped(resize(frames, 30 * patch, 40 * patch))
            if start == 0:
                bank.open(f"nyu.{split}", tokens.numel(), stream.shape[1], stream.shape[-1])
            bank.add(_gather(stream, tokens[start : start + len(frames)]))
        bank.close()


def spair(tapped, device: str) -> dict:
    """Keypoint transfer by nearest neighbor, per block: PCK@0.1 of the target box.

    Both images are resized to a square of 48x48 tokens. The feature at a
    source keypoint is read by bilinear interpolation and matched to the
    target token with the highest cosine similarity; the prediction is that
    token's center. `centered` subtracts the mean token of the pair first.
    """
    root = DATASETS / "spair" / "SPair-71k" / "JPEGImages"
    pairs = json.loads((PROBES / "spair" / "pairs.json").read_text())
    side = SPAIR_GRID * tapped.encoder.patch

    def load(category: str, name: str) -> torch.Tensor:
        image = np.asarray(Image.open(root / category / name).convert("RGB"))
        frame = torch.from_numpy(image).to(device).permute(2, 0, 1).float()[None] / 255.0
        return resize(frame, side, side)

    # The names below become keys of the result files ("pck_centred", "pck_output_centred"), and the code
    # that reads those files expects this spelling.
    correct: dict[str, list] = {"raw": [], "centred": [], "output": [], "output_centred": []}
    categories = []
    big = tapped.params > 1000
    for pair in pairs:
        frames = torch.cat([load(pair["category"], pair["src_imname"]), load(pair["category"], pair["trg_imname"])])
        if big:
            # Every block of two images does not fit beside the weights of a ViT-g: one image at a time,
            # its blocks waiting in main memory, and compared a few at a time below.
            tapped.offload = True
            first, final_a = tapped(frames[:1])
            second, final_b = tapped(frames[1:])
            tapped.offload = False
            first, second = first[0].float(), second[0].float()  # (L, G, G, C), in main memory
            final = torch.cat([final_a, final_b])
        else:
            stream, final = tapped(frames)
            stream = stream.float()  # (2, L, G, G, C)
        src_w, src_h = pair["src_imsize"][:2]
        trg_w, trg_h = pair["trg_imsize"][:2]
        src = torch.tensor(pair["src_kps"], device=device, dtype=torch.float32)
        trg = torch.tensor(pair["trg_kps"], device=device, dtype=torch.float32)
        # Keypoints in [-1, 1] for grid_sample (pixel centers at half-integers).
        where = torch.stack([(src[:, 0] + 0.5) / src_w, (src[:, 1] + 0.5) / src_h], dim=-1) * 2 - 1
        box = pair["trg_bndbox"]
        threshold = 0.1 * max(box[2] - box[0], box[3] - box[1])
        centers_x = (torch.arange(SPAIR_GRID, device=device) + 0.5) / SPAIR_GRID * trg_w - 0.5
        centers_y = (torch.arange(SPAIR_GRID, device=device) + 0.5) / SPAIR_GRID * trg_h - 0.5

        def transfer(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            """(L, G, G, C) twice -> (L,) share of keypoints placed within the threshold."""
            query = F.grid_sample(source.permute(0, 3, 1, 2), where.expand(len(source), 1, -1, -1), align_corners=False)
            query = F.normalize(query[:, :, 0].transpose(1, 2), dim=-1)  # (L, K, C)
            keys = F.normalize(target.flatten(1, 2), dim=-1)  # (L, G*G, C)
            best = torch.bmm(query, keys.transpose(1, 2)).argmax(-1)  # (L, K)
            x, y = centers_x[best % SPAIR_GRID], centers_y[best // SPAIR_GRID]
            return ((x - trg[:, 0]).hypot(y - trg[:, 1]) <= threshold).float().mean(1)

        if big:
            raw, centred = [], []
            for at in range(0, len(first), 8):
                a, b = first[at : at + 8].to(device), second[at : at + 8].to(device)
                raw.append(transfer(a, b))
                mean = (a.mean(dim=(1, 2), keepdim=True) + b.mean(dim=(1, 2), keepdim=True)) / 2
                centred.append(transfer(a - mean, b - mean))
            correct["raw"].append(torch.cat(raw).cpu().numpy())
            correct["centred"].append(torch.cat(centred).cpu().numpy())
            del first, second
        else:
            correct["raw"].append(transfer(stream[0], stream[1]).cpu().numpy())
            mean = stream.mean(dim=(0, 2, 3), keepdim=True)
            correct["centred"].append(transfer((stream - mean)[0], (stream - mean)[1]).cpu().numpy())
        correct["output"].append(float(transfer(final[0:1], final[1:2])[0]))
        final = final - final.mean(dim=(0, 1, 2), keepdim=True)
        correct["output_centred"].append(float(transfer(final[0:1], final[1:2])[0]))
        categories.append(pair["category"])
    result = {"pairs": len(pairs), "grid": SPAIR_GRID}
    names = sorted(set(categories))
    for kind in ("raw", "centred"):
        scores = np.stack(correct[kind])  # (pairs, L)
        per_category = np.stack([scores[[c == n for c in categories]].mean(0) for n in names])
        result[f"pck_{kind}"] = [round(float(v), 4) for v in per_category.mean(0)]
    for kind in ("output", "output_centred"):
        scores = np.array(correct[kind])
        result[f"pck_{kind}"] = round(float(np.mean([scores[[c == n for c in categories]].mean() for n in names])), 4)
    return result


def run(key: str, only: list[str], device: str = "cuda") -> None:
    folder = PROBES / "bank" / key
    folder.mkdir(parents=True, exist_ok=True)
    tapped = layers.load(key, device)
    wide = tapped.encoder.patch == 20 or not tapped.encoder.amp or tapped.depth > 30
    batch = 4 if wide else 8
    if tapped.params > 1000:  # a ViT-g in float32 with every block kept: one image at a time on 8 GB
        batch = 1
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    scale = {"values": torch.tensor(meta["scale"], device=device)} if "scale" in meta else {}
    bank = Bank(folder, scale)
    if "ade" in only:
        ade(tapped, bank, batch, device)
        print(f"[{key}] ade banked", flush=True)
    if "noise" in only:
        noise(tapped, bank, device)
    if "nyu" in only:
        nyu(tapped, bank, batch, device)
        print(f"[{key}] nyu banked", flush=True)
    if scale:
        meta.update(
            key=key, depth=tapped.depth, patch=tapped.encoder.patch, scale=[float(v) for v in scale["values"].tolist()],
            norm=norm_state(tapped), clamped_values=meta.get("clamped_values", 0) + bank.clamped,
        )
        meta_path.write_text(json.dumps(meta) + "\n")
    if "spair" in only:
        result = spair(tapped, device)
        (folder / "spair.json").write_text(json.dumps(result) + "\n")
        pck = result.get("pck_centered", result.get("pck_centred"))
        best = int(np.argmax(pck))
        print(f"[{key}] spair PCK@0.1: best block {best + 1} {pck[best]:.3f}, "
              f"last {pck[-1]:.3f}, output {result['pck_output']:.3f}", flush=True)
    del tapped
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--only", nargs="+", default=["ade", "noise", "nyu", "spair"])
    args = parser.parse_args()
    run(args.model, args.only)


if __name__ == "__main__":
    main()
