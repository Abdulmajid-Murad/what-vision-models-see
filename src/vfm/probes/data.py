"""Prepare the public datasets that the layer-wise probes are fitted on.

    python -m vfm.probes.data ade nyu spair

Each dataset is cut down once to fixed-size arrays under ``probes/<name>/``,
so that every encoder sees the same pixels and is probed at the same tokens.

ade     ADE20K scene parsing (150 classes). 8,000 training and the 2,000
        validation images, shorter side resized to 512 and center-cropped to
        512x512: a 32x32 token grid for every patch size. A token's label is
        the class of most of its 16x16 pixels, and it is ignored when no
        class covers half of them. 32 labeled tokens are drawn per training
        image and 64 per validation image. Their pixels are kept as well, as
        the target of the pixel readout.
nyu     NYU Depth v2, the 1,449 labeled frames at 640x480 with the usual
        795/654 split: a 40x30 token grid. A token's target is the mean log
        depth of its pixels. 160 tokens are drawn per frame, inside the crop
        that evaluations of this dataset use (Eigen et al.).
spair   SPair-71k semantic correspondence: 50 test pairs per category, 900
        pairs, with their keypoints.

Sources: data.csail.mit.edu/places/ADEchallenge, cs.nyu.edu/~fergus/datasets/
nyu_depth_v2.html, cvlab.postech.ac.kr/research/SPair-71k. All three are for
research use; nothing from them is copied into the repository or the posts.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

from vfm.common import DATASETS, PROBES

SEED = 0
ADE_SIDE, ADE_PATCH = 512, 16
ADE_TRAIN, ADE_TRAIN_TOKENS, ADE_VAL_TOKENS = 8000, 32, 64
NYU_TOKENS = 160
SPAIR_PER_CATEGORY = 50


def _square(image: Image.Image, side: int, resample) -> Image.Image:
    width, height = image.size
    scale = side / min(width, height)
    size = (max(side, round(width * scale)), max(side, round(height * scale)))
    image = image.resize(size, resample)
    left, top = (size[0] - side) // 2, (size[1] - side) // 2
    return image.crop((left, top, left + side, top + side))


def _token_labels(labels: np.ndarray, patch: int) -> np.ndarray:
    """(H, W) class per pixel -> (H/patch, W/patch) class per token, 0 where no class has half the pixels."""
    rows, cols = labels.shape[0] // patch, labels.shape[1] // patch
    blocks = labels.reshape(rows, patch, cols, patch).transpose(0, 2, 1, 3).reshape(rows * cols, patch * patch)
    out = np.zeros(rows * cols, dtype=np.uint8)
    pure = blocks.min(1) == blocks.max(1)
    out[pure] = blocks[pure, 0]
    for index in np.flatnonzero(~pure):
        counts = np.bincount(blocks[index], minlength=151)
        best = int(counts.argmax())
        if counts[best] * 2 >= patch * patch:
            out[index] = best
    return out.reshape(rows, cols)


def ade() -> None:
    root = DATASETS / "ade20k" / "ADEChallengeData2016"
    out = PROBES / "ade"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    grid = ADE_SIDE // ADE_PATCH
    names = [line.split("\t")[4].split(",")[0].strip() for line in (root / "objectInfo150.txt").read_text().splitlines()[1:]]
    summary = {"side": ADE_SIDE, "grid": grid, "classes": names}
    for split, folder, count, per_image in (
        ("train", "training", ADE_TRAIN, ADE_TRAIN_TOKENS),
        ("val", "validation", None, ADE_VAL_TOKENS),
    ):
        paths = sorted((root / "images" / folder).glob("*.jpg"))
        if count is not None:
            paths = [paths[i] for i in np.sort(rng.choice(len(paths), count, replace=False))]
        images = np.lib.format.open_memmap(
            out / f"{split}.images.npy", mode="w+", dtype=np.uint8, shape=(len(paths), ADE_SIDE, ADE_SIDE, 3)
        )
        tokens = np.zeros((len(paths), per_image), dtype=np.int16)  # index into the 32x32 grid, row-major
        labels = np.zeros((len(paths), per_image), dtype=np.uint8)  # 0 is "no label"
        pixels = np.zeros((len(paths), per_image, ADE_PATCH * ADE_PATCH * 3), dtype=np.uint8)
        for index, path in enumerate(paths):
            image = _square(Image.open(path).convert("RGB"), ADE_SIDE, Image.BICUBIC)
            label = _square(Image.open(root / "annotations" / folder / f"{path.stem}.png"), ADE_SIDE, Image.NEAREST)
            image = np.asarray(image)
            images[index] = image
            per_token = _token_labels(np.asarray(label), ADE_PATCH).reshape(-1)
            labeled = np.flatnonzero(per_token)
            pool = labeled if len(labeled) >= per_image else np.arange(grid * grid)
            chosen = np.sort(rng.choice(pool, per_image, replace=False))
            tokens[index], labels[index] = chosen, per_token[chosen]
            blocks = image.reshape(grid, ADE_PATCH, grid, ADE_PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(grid * grid, -1)
            pixels[index] = blocks[chosen]
            if index % 1000 == 0:
                print(f"ade {split} {index}/{len(paths)}", flush=True)
        images.flush()
        np.save(out / f"{split}.tokens.npy", tokens)
        np.save(out / f"{split}.labels.npy", labels)
        np.save(out / f"{split}.pixels.npy", pixels)
        summary[split] = {"images": len(paths), "tokens_per_image": per_image, "labeled": float((labels > 0).mean())}
    (out / "meta.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("ade", {k: v for k, v in summary.items() if k != "classes"})


def nyu() -> None:
    import h5py
    from scipy.io import loadmat

    root = DATASETS / "nyuv2"
    out = PROBES / "nyu"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    patch, rows, cols = 16, 30, 40
    with h5py.File(root / "nyu_depth_v2_labeled.mat", "r") as handle:
        images = np.ascontiguousarray(np.transpose(handle["images"][:], (0, 3, 2, 1)))  # (N, 480, 640, 3)
        depths = np.ascontiguousarray(np.transpose(handle["depths"][:], (0, 2, 1)))  # (N, 480, 640) meters
    splits = loadmat(root / "splits.mat")
    train = np.sort(splits["trainNdxs"].reshape(-1) - 1)
    test = np.sort(splits["testNdxs"].reshape(-1) - 1)
    # Tokens that lie inside the evaluation crop of Eigen et al.: rows 45-471, columns 41-601.
    inside = np.zeros((rows, cols), dtype=bool)
    inside[3:29, 3:37] = True
    pool = np.flatnonzero(inside.reshape(-1))
    log_depth = np.log(depths).reshape(len(depths), rows, patch, cols, patch).mean((2, 4)).reshape(len(depths), -1)
    np.save(out / "images.npy", images)
    for split, indices in (("train", train), ("test", test)):
        tokens = np.stack([np.sort(rng.choice(pool, NYU_TOKENS, replace=False)) for _ in indices]).astype(np.int16)
        np.save(out / f"{split}.index.npy", indices.astype(np.int32))
        np.save(out / f"{split}.tokens.npy", tokens)
        np.save(out / f"{split}.logdepth.npy", np.take_along_axis(log_depth[indices], tokens.astype(np.int64), 1).astype(np.float32))
    meta = {"grid": [cols, rows], "patch": patch, "train": len(train), "test": len(test), "tokens_per_image": NYU_TOKENS,
            "depth_range_m": [float(depths.min()), float(depths.max())]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("nyu", meta)


def spair() -> None:
    root = DATASETS / "spair" / "SPair-71k"
    out = PROBES / "spair"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    by_category: dict[str, list] = {}
    for path in sorted((root / "PairAnnotation" / "test").glob("*.json")):
        by_category.setdefault(path.stem.split(":")[-1], []).append(path)
    pairs = []
    for category, paths in sorted(by_category.items()):
        for i in np.sort(rng.choice(len(paths), min(SPAIR_PER_CATEGORY, len(paths)), replace=False)):
            a = json.loads(paths[i].read_text())
            pairs.append({k: a[k] for k in ("category", "src_imname", "trg_imname", "src_kps", "trg_kps", "trg_bndbox", "src_imsize", "trg_imsize")})
    (out / "pairs.json").write_text(json.dumps(pairs) + "\n")
    print(f"spair: {len(pairs)} pairs in {len(by_category)} categories")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=["ade", "nyu", "spair"])
    args = parser.parse_args()
    for name in args.datasets:
        {"ade": ade, "nyu": nyu, "spair": spair}[name]()


if __name__ == "__main__":
    main()
