"""Fit linear probes on the banked tokens of one encoder, block by block.

    python -m vfm.probes.fit MODEL [--pilot]

Reads ``probes/bank/<model>/`` (vfm.probes.bank) and writes

    probes/results/<model>.json   scores per block and for combinations of blocks
    probes/results/<model>.npz    the fitted probes, to apply to the clip; per-class IoU;
                                  linear CKA between blocks on ADE20K tokens
    probes/results/<model>.sample.npy   8,192 validation tokens per block, centered, for vfm.layers.cka

Every probe is linear and every feature is standardized per channel with the
statistics of the training tokens, so the scale of a block plays no role.

semantic   multinomial logistic regression on ADE20K token labels (150 classes),
           L2-regularized and solved to convergence with L-BFGS. Score: mIoU over
           the classes with at least 30 validation tokens, on token labels.
depth      ridge regression to the mean log depth of a token on NYU Depth v2.
           Score: RMSE in meters and the share of tokens within 25%.
pixels     ridge regression to the 16x16x3 pixels of the token's patch on
           ADE20K, split into the patch's mean color and what is left (detail).
position   ridge regression to the token's column and row on ADE20K, scored on
           held-out images and on frames of random pixels.

The weight of the regularization is chosen per block on the last fifth of the
training images (from two values for the semantic probe, five for ridge), and
the probe is then fitted on all of them. ``--pilot`` prints the semantic score
for several L2 weights on a few blocks and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from vfm.common import PROBES
from vfm.layers.extract import apply_norm
from vfm.features.pca import OUTLIER_FACTOR

CLASSES = 150
L2S = (1e-4, 1e-3)  # weights of the L2 term of the semantic probe
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # relative to the mean variance, which is 1 after standardizing
MIN_TOKENS = 30  # a class needs this many validation tokens to enter the mIoU
CHUNK = 16384
SAMPLE = 8192
IGNORE = -100
DEVICE = "cuda"
# A concatenation wider than this (four blocks of a 1,536-wide model) skips the pixel and position
# readouts: their second moments do not fit on an 8 GB GPU beside the training tokens, and the post
# uses those two readouts only for single blocks and for averages of blocks.
WIDEST_FOR_PIXELS = 6000


class Source:
    """One banked array, a block at a time, on the GPU."""

    def __init__(self, key: str, name: str):
        folder = PROBES / "bank" / key
        self.meta = json.loads((folder / "meta.json").read_text())
        self.store = np.load(folder / f"{name}.npy", mmap_mode="r")
        self.depth, self.tokens, self.channels = self.store.shape

    def block(self, block: int, norm: bool = False) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(self.store[block])).to(DEVICE).float() * self.meta["scale"][block]
        return apply_norm(x, self.meta["norm"]) if norm else x


def moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = x.mean(0)
    std = x.std(0)
    return mean, std.clamp_min(1e-6 * float(std.mean()) + 1e-12)


def standardized(x: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Per-channel z-scores as float16. The input is overwritten to save memory."""
    return x.sub_(stats[0]).div_(stats[1]).half()


def chunks(parts: list[torch.Tensor], start: int = 0, stop: int | None = None):
    """The concatenation of `parts` along the channels, a slice of rows at a time, as float32."""
    stop = len(parts[0]) if stop is None else stop
    for at in range(start, stop, CHUNK):
        end = min(at + CHUNK, stop)
        yield at, end, torch.cat([p[at:end].float() for p in parts], dim=1)


# --------------------------------------------------------------------------
# Semantic: multinomial logistic regression


def softmax_fit(parts: list[torch.Tensor], labels: torch.Tensor, l2: float, iterations: int = 200, start=None):
    """parts: standardized (N, C_i) tensors that are concatenated; labels in [0, CLASSES) or IGNORE.

    The problem is convex, so `start` (a previous solution) changes the time it takes, not the result."""
    width = sum(p.shape[1] for p in parts)
    if start is None:
        weight = torch.zeros(width, CLASSES, device=DEVICE, requires_grad=True)
        bias = torch.zeros(CLASSES, device=DEVICE, requires_grad=True)
    else:
        weight, bias = start[0].clone().requires_grad_(True), start[1].clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=iterations, history_size=20,
                                  tolerance_grad=1e-5, tolerance_change=1e-8, line_search_fn="strong_wolfe")
    count = int((labels != IGNORE).sum())
    evaluations = [0]

    def closure():
        optimizer.zero_grad()
        total = 0.0
        for at, end, z in chunks(parts):
            loss = F.cross_entropy(z @ weight + bias, labels[at:end], reduction="sum", ignore_index=IGNORE) / count
            loss.backward()
            total += loss.item()
        penalty = 0.5 * l2 * weight.pow(2).sum()
        penalty.backward()
        evaluations[0] += 1
        return torch.tensor(total + penalty.item())

    optimizer.step(closure)
    softmax_fit.evaluations = evaluations[0]
    return weight.detach(), bias.detach()


def softmax_logits(parts: list[torch.Tensor], weight, bias, start: int = 0) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([z @ weight + bias for _, _, z in chunks(parts, start)])


def segmentation_scores(predicted: torch.Tensor, labels: torch.Tensor) -> tuple[dict, np.ndarray]:
    seen = labels != IGNORE
    predicted, labels = predicted[seen], labels[seen]
    confusion = torch.bincount(labels * CLASSES + predicted, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES).double()
    truth, guessed, hit = confusion.sum(1), confusion.sum(0), confusion.diagonal()
    iou = hit / (truth + guessed - hit).clamp_min(1)
    counted = truth >= MIN_TOKENS
    scores = {"miou": float(iou[counted].mean()), "accuracy": float(hit.sum() / truth.sum())}
    return scores, torch.where(counted, iou, torch.full_like(iou, float("nan"))).cpu().numpy()


def softmax_select(parts: list[torch.Tensor], labels: torch.Tensor, held_start: int):
    """Choose the L2 weight on the rows from `held_start` on, then fit on all rows. Returns (weight, bias, l2)."""
    fit_labels = labels.clone()
    fit_labels[held_start:] = IGNORE
    best = None
    for l2 in L2S:
        weight, bias = softmax_fit(parts, fit_labels, l2)
        scores, _ = segmentation_scores(softmax_logits(parts, weight, bias, held_start).argmax(1), labels[held_start:])
        if best is None or scores["miou"] > best[0]:
            best = (scores["miou"], l2, weight, bias)
    _, l2, weight, bias = best
    weight, bias = softmax_fit(parts, labels, l2, start=(weight, bias))
    return weight, bias, l2


# --------------------------------------------------------------------------
# Ridge regression from second moments, accumulated a slice of rows at a time


class Ridge:
    """Sums over rows [start, stop) that a ridge fit with an intercept needs."""

    def __init__(self, parts: list[torch.Tensor], y: torch.Tensor, start: int, stop: int):
        width, targets = sum(p.shape[1] for p in parts), y.shape[1]
        self.count = stop - start
        self.zz = torch.zeros(width, width, dtype=torch.float64, device=DEVICE)
        self.zy = torch.zeros(width, targets, dtype=torch.float64, device=DEVICE)
        self.z = torch.zeros(width, dtype=torch.float64, device=DEVICE)
        self.y = torch.zeros(targets, dtype=torch.float64, device=DEVICE)
        # Products of one slice in float32 (a consumer GPU is slow in float64), sums over slices in float64.
        for at, end, z in chunks(parts, start, stop):
            target = y[at:end].float()
            self.zz += (z.T @ z).double()
            self.zy += (z.T @ target).double()
            self.z += z.sum(0).double()
            self.y += target.sum(0).double()

    def __add__(self, other: "Ridge") -> "Ridge":
        total = object.__new__(Ridge)
        total.count = self.count + other.count
        for name in ("zz", "zy", "z", "y"):
            setattr(total, name, getattr(self, name) + getattr(other, name))
        return total

    def solve(self, ridges=RIDGES) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(weights, intercept) for each penalty, from one eigendecomposition."""
        z_mean, y_mean = self.z / self.count, self.y / self.count
        covariance = self.zz / self.count - torch.outer(z_mean, z_mean)
        cross = self.zy / self.count - torch.outer(z_mean, y_mean)
        values, vectors = torch.linalg.eigh(covariance)
        values = values.clamp_min(0)
        rotated = vectors.T @ cross
        out = []
        for ridge in ridges:
            weights = vectors @ (rotated / (values + ridge).unsqueeze(1))
            out.append((weights, y_mean - z_mean @ weights))
        return out


def predict(parts: list[torch.Tensor], weights: torch.Tensor, intercept: torch.Tensor, start: int = 0) -> torch.Tensor:
    weights, intercept = weights.float(), intercept.float()
    return torch.cat([(z @ weights + intercept).double() for _, _, z in chunks(parts, start)])


def ridge_fit(parts: list[torch.Tensor], y: torch.Tensor, held_start: int):
    """Choose the penalty on the rows from `held_start` on, then fit on all. Returns (weights, intercept, penalty, held error)."""
    fit = Ridge(parts, y, 0, held_start)
    held = Ridge(parts, y, held_start, len(y))
    truth = y[held_start:].double()
    errors = [float((predict(parts, w, b, held_start) - truth).pow(2).mean()) for w, b in fit.solve()]
    choice = int(np.argmin(errors))
    weights, intercept = (fit + held).solve([RIDGES[choice]])[0]
    return weights, intercept, RIDGES[choice], errors[choice]


def r2(guess: torch.Tensor, truth: torch.Tensor, baseline: torch.Tensor) -> float:
    """Share of the variance explained, summed over the target dimensions."""
    return float(1 - (guess - truth).pow(2).sum() / (truth - baseline).pow(2).sum())


def depth_scores(log_guess: torch.Tensor, log_truth: torch.Tensor) -> dict:
    guess, truth = log_guess.exp(), log_truth.exp()
    ratio = torch.maximum(guess / truth, truth / guess)
    return {
        "depth_rmse": float((guess - truth).pow(2).mean().sqrt()),
        "depth_abs_rel": float(((guess - truth).abs() / truth).mean()),
        "depth_delta1": float((ratio < 1.25).double().mean()),
        "depth_rmse_log": float((log_guess - log_truth).pow(2).mean().sqrt()),
    }


# --------------------------------------------------------------------------


def held_start_of(images: int, per_image: int) -> int:
    """The first row of the last fifth of the images."""
    return int(images * 0.8) * per_image


def grid_places(tokens: np.ndarray, side: int = 32) -> torch.Tensor:
    index = torch.from_numpy(tokens.astype(np.int64)).reshape(-1).to(DEVICE)
    axis = torch.linspace(-1, 1, side, device=DEVICE)
    return torch.stack([axis[index % side], axis[index // side]], dim=1)


def taps(depth: int) -> list[int]:
    """Four evenly spaced blocks, zero-based. For 24 blocks this is the set DPT and DINOv2 use: 5, 12, 18, 24."""
    if depth == 24:
        return [4, 11, 17, 23]
    return sorted({round(depth * f) - 1 for f in (0.25, 0.5, 0.75, 1.0)})


class Probes:
    """The data of the four probes and the fits, for features given as lists of standardized blocks."""

    def __init__(self, key: str):
        self.key = key
        self.ade_train, self.ade_val = Source(key, "ade.train"), Source(key, "ade.val")
        self.noise = Source(key, "noise")
        self.nyu_train, self.nyu_test = Source(key, "nyu.train"), Source(key, "nyu.test")
        self.depth = self.ade_train.depth

        def labels(split: str) -> torch.Tensor:
            raw = torch.from_numpy(np.load(PROBES / "ade" / f"{split}.labels.npy").astype(np.int64)).reshape(-1).to(DEVICE)
            return torch.where(raw > 0, raw - 1, torch.full_like(raw, IGNORE))

        self.y_train, self.y_val = labels("train"), labels("val")
        tokens_train = np.load(PROBES / "ade" / "train.tokens.npy")
        self.held_ade = held_start_of(*tokens_train.shape)
        self.place_train = grid_places(tokens_train)
        self.place_val = grid_places(np.load(PROBES / "ade" / "val.tokens.npy"))
        self.place_noise = grid_places(np.tile(np.arange(1024), self.noise.tokens // 1024))

        def pixel_targets(split: str) -> torch.Tensor:
            pixels = torch.from_numpy(np.load(PROBES / "ade" / f"{split}.pixels.npy")).to(DEVICE).flatten(0, 1)
            out = torch.empty(len(pixels), 771, dtype=torch.float16, device=DEVICE)
            for at in range(0, len(pixels), CHUNK):
                block = pixels[at : at + CHUNK].reshape(-1, 256, 3).float() / 255.0
                color = block.mean(1)
                out[at : at + CHUNK] = torch.cat([color, (block - color.unsqueeze(1)).reshape(len(block), -1)], dim=1).half()
            return out

        self.pixels_train, self.pixels_val = pixel_targets("train"), pixel_targets("val")
        self.pixel_mean = torch.stack([self.pixels_train[at : at + CHUNK].double().sum(0)
                                       for at in range(0, len(self.pixels_train), CHUNK)]).sum(0) / len(self.pixels_train)
        self.log_train = torch.from_numpy(np.load(PROBES / "nyu" / "train.logdepth.npy")).reshape(-1, 1).to(DEVICE)
        self.log_test = torch.from_numpy(np.load(PROBES / "nyu" / "test.logdepth.npy")).reshape(-1).to(DEVICE)
        self.held_nyu = held_start_of(*np.load(PROBES / "nyu" / "train.tokens.npy").shape)
        self.stats: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.last_fit = None

    def z(self, source: Source, reference: Source, block: int, norm: bool = False) -> torch.Tensor:
        """One block of `source`, standardized with the training statistics of `reference`, float16."""
        name = (f"{id(reference)}{norm}", block)
        if name not in self.stats:
            self.stats[name] = moments(reference.block(block, norm))
        return standardized(source.block(block, norm), self.stats[name])

    def blocks(self, source: Source, reference: Source, blocks: list[int], norm: bool = False, mean: bool = False) -> list[torch.Tensor]:
        """The blocks as a list to concatenate, or with `mean` their average as one float32 feature."""
        if not mean or len(blocks) == 1:
            return [self.z(source, reference, b, norm) for b in blocks]
        total = self.z(source, reference, blocks[0], norm).float()
        for b in blocks[1:]:
            total += self.z(source, reference, b, norm)
        return [total.div_(len(blocks))]

    def everything(self, blocks: list[int], norm: bool = False, mean: bool = False) -> dict:
        """All four probes on one block, or on the concatenation or the mean of several.

        Only one split of the data is on the GPU at a time: the probes are
        fitted on the training tokens, which are then released before the
        validation tokens are loaded.
        """
        averaged = mean and len(blocks) > 1

        def features(source: Source, reference: Source, stats=None):
            parts = self.blocks(source, reference, blocks, norm, mean)
            if not averaged:
                return parts, None
            stats = moments(parts[0]) if stats is None else stats  # an average of standardized blocks is standardized once more
            return [standardized(parts[0], stats)], stats

        tick = time.time()
        train, stats = features(self.ade_train, self.ade_train)
        light = sum(part.shape[1] for part in train) > WIDEST_FOR_PIXELS
        weight, bias, l2 = softmax_select(train, self.y_train, self.held_ade)
        self.seconds = {"semantic": time.time() - tick, "last_fit_evaluations": softmax_fit.evaluations}
        tick = time.time()
        if not light:
            w_pixel, b_pixel, ridge_pixel, _ = ridge_fit(train, self.pixels_train, self.held_ade)
            w_place, b_place, ridge_place, _ = ridge_fit(train, self.place_train, self.held_ade)
        del train
        torch.cuda.empty_cache()

        val, _ = features(self.ade_val, self.ade_train, stats)
        logits = softmax_logits(val, weight, bias)
        scores, iou = segmentation_scores(logits.argmax(1), self.y_val)
        scores["semantic_l2"] = l2
        if light:
            for name in ("colour_r2", "detail_r2", "pixel_ridge", "position_val_r2", "position_noise_r2", "position_ridge"):
                scores[name] = float("nan")
            self.seconds["ridge"] = time.time() - tick
            del val
            torch.cuda.empty_cache()
        else:
            w32, b32 = w_pixel.float(), b_pixel.float()
            error, spread = torch.zeros(771, dtype=torch.float64, device=DEVICE), torch.zeros(771, dtype=torch.float64, device=DEVICE)
            for at, end, z in chunks(val):
                truth = self.pixels_val[at:end].float()
                error += (z @ w32 + b32 - truth).double().pow(2).sum(0)
                spread += (truth.double() - self.pixel_mean).pow(2).sum(0)
            scores["colour_r2"] = float(1 - error[:3].sum() / spread[:3].sum())
            scores["detail_r2"] = float(1 - error[3:].sum() / spread[3:].sum())
            scores["pixel_ridge"] = ridge_pixel
            scores["position_val_r2"] = r2(predict(val, w_place, b_place), self.place_val.double(), self.place_train.double().mean(0))
            del val, w_pixel, w32, truth
            torch.cuda.empty_cache()

            # On noise the predictions and the positions are centered by their own means, as in the first post.
            noise, _ = features(self.noise, self.ade_train, stats)
            zero = torch.zeros(2, dtype=torch.float64, device=DEVICE)
            guess = predict(noise, w_place, zero)
            scores["position_noise_r2"] = r2(guess - guess.mean(0), self.place_noise.double() - self.place_noise.double().mean(0), zero)
            scores["position_ridge"] = ridge_place
            self.seconds["ridge"] = time.time() - tick
            del noise, guess
            torch.cuda.empty_cache()

        train, stats = features(self.nyu_train, self.nyu_train)
        w_depth, b_depth, ridge, _ = ridge_fit(train, self.log_train, self.held_nyu)
        del train
        torch.cuda.empty_cache()
        test, _ = features(self.nyu_test, self.nyu_train, stats)
        scores.update(depth_scores(predict(test, w_depth, b_depth).squeeze(1), self.log_test.double()))
        scores["depth_ridge"] = ridge
        self.last_fit = (weight, bias, logits, iou, w_depth, b_depth)
        return scores


def rounded(scores: dict) -> dict:
    return {name: round(float(value), 5) for name, value in scores.items()}


def run(key: str, pilot: bool) -> None:
    out = PROBES / "results"
    out.mkdir(parents=True, exist_ok=True)
    probes = Probes(key)
    depth = probes.depth

    if pilot:
        fit_labels = probes.y_train.clone()
        fit_labels[probes.held_ade :] = IGNORE
        for block in sorted({depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1}):
            parts = probes.blocks(probes.ade_train, probes.ade_train, [block])
            row = []
            for l2 in (1e-5, 1e-4, 1e-3, 1e-2):
                started = time.time()
                weight, bias = softmax_fit(parts, fit_labels, l2)
                guess = softmax_logits(parts, weight, bias, probes.held_ade).argmax(1)
                scores, _ = segmentation_scores(guess, probes.y_train[probes.held_ade :])
                row.append(f"l2 {l2:g}: mIoU {scores['miou']:.3f} ({time.time() - started:.0f} s)")
            print(f"[{key}] block {block + 1}: " + "; ".join(row), flush=True)
        return

    generator = np.random.default_rng(0)
    sample_rows = torch.from_numpy(np.sort(generator.choice(probes.ade_val.tokens, SAMPLE, replace=False))).to(DEVICE)
    samples = np.lib.format.open_memmap(out / f"{key}.sample.npy", mode="w+", dtype=np.float16,
                                        shape=(depth, SAMPLE, probes.ade_train.channels))
    result: dict[str, list] = {}
    keep: dict[str, list] = {}
    logits_val, predictions = [], []
    started = time.time()

    for block in range(depth):
        scores = probes.everything([block])
        weight, bias, logits, iou, w_depth, b_depth = probes.last_fit
        # The probes folded back onto the raw stream: prediction = x @ weight + bias.
        mean, std = probes.stats[(f"{id(probes.ade_train)}False", block)]
        folded = weight / std.unsqueeze(1)
        keep.setdefault("seg_weight", []).append(folded.half().cpu().numpy())
        keep.setdefault("seg_bias", []).append((bias - mean @ folded).float().cpu().numpy())
        mean_d, std_d = probes.stats[(f"{id(probes.nyu_train)}False", block)]
        folded = w_depth.float().squeeze(1) / std_d
        keep.setdefault("depth_weight", []).append(folded.cpu().numpy())
        keep.setdefault("depth_bias", []).append(float(b_depth) - float(mean_d @ folded))
        keep.setdefault("class_iou", []).append(iou.astype(np.float32))
        logits_val.append(F.log_softmax(logits, dim=1).half().cpu())
        predictions.append(logits.argmax(1).to(torch.uint8).cpu().numpy())
        del weight, bias, logits, w_depth, b_depth
        probes.last_fit = None

        # Statistics of the block on varied images, and a sample for CKA.
        x_val = probes.ade_val.block(block)
        norms = x_val.norm(dim=-1)
        inlier = norms <= OUTLIER_FACTOR * norms.median()
        kept = x_val[inlier]
        mean = kept.mean(0)
        centered = (kept - mean).double()
        values = torch.linalg.eigvalsh(centered.T @ centered / len(kept)).clamp_min(0)
        scores.update(
            norm_cv=norms[inlier].std() / norms[inlier].mean(), norm_mean=norms[inlier].mean(),
            outlier_share=1 - inlier.float().mean(), norm_max_over_median=norms.max() / norms.median(),
            effective_rank=values.sum() ** 2 / (values**2).sum(), mean_share=mean.pow(2).sum() / kept.pow(2).sum(1).mean(),
        )
        sample = (x_val[sample_rows] - mean) * inlier[sample_rows].unsqueeze(1)
        samples[block] = (sample / sample.pow(2).mean().sqrt()).half().cpu().numpy()
        del x_val, kept, centered, sample
        for name, value in scores.items():
            result.setdefault(name, []).append(round(float(value), 5))
        print(f"[{key}] block {block + 1}/{depth}: mIoU {scores['miou']:.3f}, depth RMSE {scores['depth_rmse']:.3f} m, "
              f"detail R2 {scores['detail_r2']:.3f}, position on noise {scores['position_noise_r2']:.2f} "
              f"({(time.time() - started) / 60:.1f} min; semantic {probes.seconds['semantic']:.0f} s, "
              f"ridge {probes.seconds['ridge']:.0f} s, l2 {scores['semantic_l2']:g})", flush=True)
        torch.cuda.empty_cache()
    samples.flush()

    last = depth - 1
    combos: dict[str, dict] = {}
    # The output as it is used: the last block through the model's final norm.
    combos["output"] = rounded(probes.everything([last], norm=True))
    out_norms = probes.ade_val.block(last, norm=True).norm(dim=-1)
    combos["output"]["norm_cv"] = round(float(out_norms.std() / out_norms.mean()), 5)
    combos["output"]["norm_mean_over_sqrt_width"] = round(float(out_norms.mean() / probes.ade_val.channels**0.5), 4)
    del out_norms

    # Combinations of blocks. Concatenations first.
    recipes = {
        "last4": list(range(depth - 4, depth)),
        "taps4": taps(depth),
        "thirds": sorted({round(depth * f) - 1 for f in (1 / 3, 2 / 3, 1.0)}),
    }
    best_seg, best_depth = int(np.argmax(result["miou"])), int(np.argmin(result["depth_rmse"]))
    for name, blocks in recipes.items():
        combos[name] = {"blocks": [b + 1 for b in blocks], **rounded(probes.everything(blocks))}
        probes.last_fit = None
        torch.cuda.empty_cache()
    # Averages instead of concatenations: the width of one block, whatever the number of blocks.
    combos["mean_taps4"] = {"blocks": [b + 1 for b in recipes["taps4"]], **rounded(probes.everything(recipes["taps4"], mean=True))}
    combos["mean_last"] = {}
    for count in sorted({2, 4, 7, 12, depth}):
        combos["mean_last"][str(count)] = rounded(probes.everything(list(range(depth - count, depth)), mean=True))
        probes.last_fit = None
        torch.cuda.empty_cache()
    print(f"[{key}] combinations done ({(time.time() - started) / 60:.1f} min)", flush=True)

    # Greedy choice of up to four blocks for depth. A block is chosen by the error on the held-out
    # training images, on every fourth token so that all blocks fit in memory at once; the chosen
    # set is then fitted on all training tokens and scored on the test tokens like every other recipe.
    stride = 4
    del probes.pixels_train, probes.pixels_val  # not needed any more, and the widest models need the room
    torch.cuda.empty_cache()
    # The candidates wait in main memory; only the blocks of one trial are on the GPU.
    cache = {b: probes.z(probes.nyu_train, probes.nyu_train, b)[::stride].cpu() for b in range(depth)}
    log_few, held_few = probes.log_train[::stride], probes.held_nyu // stride
    chosen: list[int] = []
    path = []
    for _ in range(4):
        trial = {}
        kept = [cache[b].to(DEVICE) for b in sorted(chosen)]
        for candidate in range(depth):
            if candidate not in chosen:
                trial[candidate] = ridge_fit([*kept, cache[candidate].to(DEVICE)], log_few, held_few)[3]
        del kept
        torch.cuda.empty_cache()
        chosen.append(min(trial, key=trial.get))
        train = [probes.z(probes.nyu_train, probes.nyu_train, b) for b in sorted(chosen)]
        test = [probes.z(probes.nyu_test, probes.nyu_train, b) for b in sorted(chosen)]
        w, b, _, _ = ridge_fit(train, probes.log_train, probes.held_nyu)
        scores = depth_scores(predict(test, w, b).squeeze(1), probes.log_test.double())
        path.append({"added": chosen[-1] + 1, "depth_rmse": round(scores["depth_rmse"], 5), "depth_delta1": round(scores["depth_delta1"], 5)})
        del train, test
    combos["greedy_depth"] = path
    cache.clear()
    torch.cuda.empty_cache()

    # Predictions of the per-block probes, combined without any fitting.
    stacked = torch.stack(logits_val)  # (L, N, classes) log-probabilities, on the CPU
    truth = probes.y_val
    right = torch.from_numpy(np.stack(predictions)).to(DEVICE).long() == truth.unsqueeze(0)
    right = right[:, truth != IGNORE]
    for name, blocks in (("ensemble_last4", range(depth - 4, depth)), ("ensemble_all", range(depth))):
        seg, _ = segmentation_scores(stacked[list(blocks)].float().mean(0).argmax(1).to(DEVICE), truth)
        combos[name] = rounded(seg)
    combos["agreement"] = {
        "last_right": round(float(right[-1].float().mean()), 5),
        "any_of_last4_right": round(float(right[-4:].any(0).float().mean()), 5),
        "any_block_right": round(float(right.any(0).float().mean()), 5),
        "last_wrong_but_one_of_previous3_right": round(float((~right[-1] & right[-4:-1].any(0)).float().mean()), 5),
        "right_at_block": [round(float(v), 5) for v in right.float().mean(1)],
        # Of the tokens the last block gets right, how many each earlier block already had right.
        "kept_from_block": [round(float((right[b] & right[-1]).float().sum() / right[-1].float().sum()), 5) for b in range(depth)],
    }
    class_iou = np.stack(keep.pop("class_iou"))  # (L, classes)
    counted = ~np.isnan(class_iou[-1])
    combos["classes_best_at_block"] = np.bincount(np.nanargmax(class_iou[:, counted], axis=0), minlength=depth).tolist()
    combos["classes_counted"] = int(counted.sum())
    combos["oracle_class_miou"] = round(float(np.nanmax(class_iou[:, counted], axis=0).mean()), 5)

    # Kept in half precision on the GPU and widened a block at a time, for the widest and deepest models.
    loaded = torch.from_numpy(np.array(samples)).to(DEVICE)
    cka = np.eye(depth, dtype=np.float32)
    grams = [(loaded[a].float().T @ loaded[a].float()).pow(2).sum().sqrt() for a in range(depth)]
    for a in range(depth):
        first = loaded[a].float()
        for b in range(a + 1, depth):
            cka[a, b] = cka[b, a] = float((first.T @ loaded[b].float()).pow(2).sum() / (grams[a] * grams[b]))

    result.update(key=key, depth=depth, channels=probes.ade_train.channels, combos=combos,
                  spair=json.loads((PROBES / "bank" / key / "spair.json").read_text()),
                  minutes=round((time.time() - started) / 60, 1))
    (out / f"{key}.json").write_text(json.dumps(result) + "\n")
    np.savez(out / f"{key}.npz", cka=cka, class_iou=class_iou, predictions=np.stack(predictions),
             **{name: np.stack(values) if isinstance(values[0], np.ndarray) else np.array(values, dtype=np.float32)
                for name, values in keep.items()})
    print(f"[{key}] semantic: best block {best_seg + 1} mIoU {result['miou'][best_seg]:.3f}, last {result['miou'][-1]:.3f}, "
          f"output {combos['output']['miou']:.3f}, last4 {combos['last4']['miou']:.3f}, taps4 {combos['taps4']['miou']:.3f} | "
          f"depth: best block {best_depth + 1} RMSE {result['depth_rmse'][best_depth]:.3f}, last {result['depth_rmse'][-1]:.3f}, "
          f"output {combos['output']['depth_rmse']:.3f}, taps4 {combos['taps4']['depth_rmse']:.3f}, "
          f"greedy {[p['added'] for p in path]} {path[-1]['depth_rmse']:.3f} | {result['minutes']} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.model, args.pilot)


if __name__ == "__main__":
    main()
