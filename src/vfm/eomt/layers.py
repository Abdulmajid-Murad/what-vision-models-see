"""Segmentation read from each of the last blocks of a plain mask transformer.

    python -m vfm.eomt.layers coco [--limit N]   statistics on COCO val2017 panoptic
    python -m vfm.eomt.layers clip CLIP          the same read-outs on every frame of a clip

EoMT (Kerssies et al., CVPR 2025) is a DINOv2 ViT-L with 200 learned queries
appended to the tokens before its last four blocks. One small head turns a
query into a class and a mask, and that head can be applied after any of
those blocks, not only the last. iFAN (arXiv 2608.03216) reports that on COCO
the final block gives the best result for only 39.8% of the targets. Its
figure shows that the number is a count of classes: the four read-outs are
best for 8, 27, 45 and 53 of the 133 classes. This script measures both, per
object and per class, on the public checkpoint
``tue-mps/coco_panoptic_eomt_large_640``.

The four read-outs are after blocks 21, 22, 23 and 24: one to four blocks of
joint processing of queries and patches (L-3, L-2, L-1 and L in iFAN's
figure).

coco    For every ground-truth segment and every read-out, the best IoU any
        query reaches (the "max-IoU query"), which read-out has the best one,
        and panoptic quality per read-out. Masks are compared at the model's
        input resolution (longest side 640). Writes ``eomt/coco.json``.
clip    Writes ``eomt/<clip>.npz``: per frame and read-out, the query that
        wins each pixel, and each query's class.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vfm.common import CLIPS, DATASETS, LAB
from vfm.layers.render import CLIP

CHECKPOINT = "tue-mps/coco_panoptic_eomt_large_640"
SIDE = 640
OUT = LAB / "eomt"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# The post-processing of the reference implementation.
SCORE_THRESHOLD, MASK_THRESHOLD, OVERLAP_THRESHOLD = 0.8, 0.5, 0.8


def load(device: str = "cuda"):
    from transformers import EomtForUniversalSegmentation

    return EomtForUniversalSegmentation.from_pretrained(CHECKPOINT).to(device).eval()


def prepare(image: np.ndarray, device: str = "cuda") -> tuple[torch.Tensor, tuple[int, int]]:
    """uint8 (H, W, 3) -> a padded (1, 3, 640, 640) input and the size of the image inside it."""
    height, width = image.shape[:2]
    scale = SIDE / max(height, width)
    new_h, new_w = round(height * scale), round(width * scale)
    x = torch.from_numpy(image).to(device).permute(2, 0, 1).float()[None] / 255.0
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return F.pad(x, (0, SIDE - new_w, 0, SIDE - new_h)), (new_h, new_w)


@torch.inference_mode()
def read_outs(model, pixels: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(mask logits (B, Q, 160, 160), class logits (B, Q, K + 1)) after each block the queries have been through."""
    hidden = model.embeddings(pixels)
    first = model.num_hidden_layers - model.config.num_blocks
    out = []
    for index, layer in enumerate(model.layers):
        if index == first:
            hidden = torch.cat((model.query.weight[None].expand(hidden.shape[0], -1, -1), hidden), dim=1)
        if index > first:
            out.append(model.predict(model.layernorm(hidden)))
        hidden = layer(hidden, None)
    out.append(model.predict(model.layernorm(hidden)))
    return out


def assemble(mask_logits: torch.Tensor, class_logits: torch.Tensor, size: tuple[int, int], stuff: set[int]):
    """Panoptic assembly as in the reference code. Returns (H, W) winning query (-1 for none) and the kept queries' labels.

    mask_logits (Q, h, w) for the image area, class_logits (Q, K + 1). Queries
    that predict the same stuff class are merged into the first of them.
    """
    probs = class_logits.softmax(-1)
    scores, labels = probs[:, :-1].max(-1)
    keep = (probs.argmax(-1) != probs.shape[-1] - 1) & (scores > SCORE_THRESHOLD)
    winner = torch.full(size, -1, dtype=torch.long, device=mask_logits.device)
    kept = torch.nonzero(keep).flatten()
    if len(kept) == 0:
        return winner, {}
    masks = mask_logits[kept].sigmoid()
    owner = (scores[kept].view(-1, 1, 1) * masks).argmax(0)
    found: dict[int, int] = {}
    stuff_owner: dict[int, int] = {}
    for position, query in enumerate(kept.tolist()):
        mine = owner == position
        original = masks[position] >= MASK_THRESHOLD
        area, original_area = int(mine.sum()), int(original.sum())
        if area == 0 or original_area == 0 or not (mine & original).any() or area / original_area <= OVERLAP_THRESHOLD:
            continue
        label = int(labels[query])
        target = query
        if label in stuff:
            target = stuff_owner.setdefault(label, query)
        winner[mine & original] = target
        found[target] = label
    return winner, found


# --------------------------------------------------------------------------
# COCO


def coco(limit: int | None, device: str = "cuda") -> None:
    root = DATASETS / "coco"
    annotation = json.loads((root / "annotations" / "panoptic_val2017.json").read_text())
    categories = annotation["categories"]  # 80 things, then 53 stuff, in the order of the model's labels
    category_index = {c["id"]: i for i, c in enumerate(categories)}
    stuff = {i for i, c in enumerate(categories) if not c["isthing"]}
    model = load(device)
    images = {image["id"]: image for image in annotation["images"]}
    items = sorted(annotation["annotations"], key=lambda a: a["image_id"])[:limit]
    layers = model.config.num_blocks
    classes = len(categories)

    # Three ways to say which mask a read-out offers for a ground-truth segment:
    #   oracle        the best IoU any of the 200 queries reaches
    #   matched       the IoU of the query that the model's own Hungarian matcher assigns to the segment
    #   matched_soft  the same query, scored with the soft IoU of its mask probabilities, as iFAN does
    kinds = ("oracle", "matched", "matched_soft")
    best_layer = {kind: np.zeros(layers, dtype=np.int64) for kind in kinds}  # which read-out is best for a target
    clear = {kind: np.zeros(layers, dtype=np.int64) for kind in kinds}  # the same, only where it beats the last by 0.05
    iou_sum = {kind: np.zeros(layers) for kind in kinds}
    targets = missed = 0
    by_kind = {"thing": np.zeros(layers, dtype=np.int64), "stuff": np.zeros(layers, dtype=np.int64)}
    matcher = model.criterion.matcher
    # The same per class: iFAN's figure counts for how many of the 133 classes each read-out is best.
    class_iou = {kind: np.zeros((layers, classes)) for kind in kinds}
    class_targets = np.zeros(classes, dtype=np.int64)
    # Panoptic quality per read-out.
    tp, fp, fn = (np.zeros((layers, classes)) for _ in range(3))
    tp_iou = np.zeros((layers, classes))

    for count, item in enumerate(items):
        info = images[item["image_id"]]
        image = np.asarray(Image.open(root / "val2017" / info["file_name"].replace(".png", ".jpg")).convert("RGB"))
        pixels, (h, w) = prepare(image, device)
        png = np.asarray(Image.open(root / "annotations" / "panoptic_val2017" / item["file_name"]).convert("RGB")).astype(np.int64)
        ids = png[..., 0] + 256 * png[..., 1] + 65536 * png[..., 2]
        ids = torch.from_numpy(ids).to(device)[None, None].float()
        ids = F.interpolate(ids, size=(h, w), mode="nearest")[0, 0].long()
        segments = [s for s in item["segments_info"]]
        truth = torch.stack([ids == s["id"] for s in segments]) if segments else torch.zeros(0, h, w, dtype=torch.bool, device=device)
        void = ids == 0
        crowd = torch.tensor([bool(s["iscrowd"]) for s in segments], device=device)
        labels = torch.tensor([category_index[s["category_id"]] for s in segments], device=device)
        present = truth.flatten(1).any(1)
        truth_f = truth.flatten(1).float()

        outs = read_outs(model, pixels)
        valid_index = torch.nonzero(present & ~crowd).flatten()
        padded = F.pad(truth[valid_index].float(), (0, SIDE - w, 0, SIDE - h))
        ious = {kind: [] for kind in kinds}
        for layer, (mask_logits, class_logits) in enumerate(outs):
            logits = F.interpolate(mask_logits, size=(SIDE, SIDE), mode="bilinear")[0, :, :h, :w]
            # 1. The mask this read-out offers for each target.
            masks = (logits > 0).flatten(1).float()
            inter = masks @ truth_f.T  # (Q, K)
            union = masks.sum(1, keepdim=True) + truth_f.sum(1) - inter
            hard = inter / union.clamp_min(1)
            ious["oracle"].append(hard.max(0).values[valid_index])
            matched = torch.zeros(len(valid_index), device=device)
            soft = torch.zeros(len(valid_index), device=device)
            if len(valid_index):
                torch.manual_seed(count)  # the matcher samples points; the same ones for every read-out
                queries, order = matcher(mask_logits.float(), class_logits.float(), [padded], [labels[valid_index]])[0]
                queries, order = queries.to(device), order.to(device)
                matched[order] = hard[queries, valid_index[order]]
                probability = logits[queries].sigmoid().flatten(1)
                target = truth_f[valid_index[order]]
                overlap = (probability * target).sum(1)
                soft[order] = overlap / (probability.sum(1) + target.sum(1) - overlap).clamp_min(1e-6)
            ious["matched"].append(matched)
            ious["matched_soft"].append(soft)
            # 2. Panoptic quality of what this read-out would output.
            winner, found = assemble(logits, class_logits[0], (h, w), stuff)
            matched_truth = torch.zeros(len(segments), dtype=torch.bool, device=device)
            for query, label in found.items():
                mask = winner == query
                area = mask.sum()
                same = (labels == label) & present
                hit = False
                if same.any():
                    inter_p = (truth[same] & mask).flatten(1).sum(1).float()
                    void_in = (mask & void).sum()
                    union_p = area + truth[same].flatten(1).sum(1) - inter_p - void_in
                    iou_p = inter_p / union_p.clamp_min(1)
                    top = int(iou_p.argmax())
                    index = torch.nonzero(same).flatten()[top]
                    if iou_p[top] > 0.5 and not crowd[index]:
                        tp[layer, label] += 1
                        tp_iou[layer, label] += float(iou_p[top])
                        matched_truth[index] = True
                        hit = True
                if not hit:
                    # A prediction that lies mostly on void or on a crowd region of its class is not counted.
                    ignore = (mask & void).sum()
                    crowd_same = same & crowd
                    if crowd_same.any():
                        ignore = ignore + (truth[crowd_same].any(0) & mask).sum()
                    if ignore / area.clamp_min(1) <= 0.5:
                        fp[layer, label] += 1
            for index in torch.nonzero(present & ~crowd & ~matched_truth).flatten().tolist():
                fn[layer, int(labels[index])] += 1

        stacked = {kind: torch.stack(values).cpu().numpy() for kind, values in ious.items()}  # (layers, targets)
        for j, k in enumerate(valid_index.tolist()):
            if stacked["oracle"][:, j].max() <= 0:
                missed += 1
                continue
            targets += 1
            class_targets[int(labels[k])] += 1
            for kind in kinds:
                column = stacked[kind][:, j]
                class_iou[kind][:, int(labels[k])] += column
                top = layers - 1 - int(np.argmax(column[::-1]))  # ties go to the later read-out
                best_layer[kind][top] += 1
                iou_sum[kind] += column
                if top != layers - 1 and column[top] - column[-1] > 0.05:
                    clear[kind][top] += 1
                if kind == "matched_soft":
                    by_kind["stuff" if int(labels[k]) in stuff else "thing"][top] += 1
        if count % 500 == 0:
            shares = {kind: np.round(best_layer[kind] / max(1, targets), 3).tolist() for kind in kinds}
            print(f"coco {count}/{len(items)}: best read-out shares {shares}", flush=True)

    def quality(layer: int, select) -> float:
        values = []
        for c in range(classes):
            if not select(c):
                continue
            denominator = tp[layer, c] + 0.5 * fp[layer, c] + 0.5 * fn[layer, c]
            if denominator > 0:
                values.append(tp_iou[layer, c] / denominator)
        return round(100 * float(np.mean(values)), 2)

    def best_per_class(scores: np.ndarray, counted: np.ndarray) -> list[int]:
        """For how many classes each read-out has the best score; ties go to the later read-out."""
        top = layers - 1 - np.argmax(scores[::-1, counted], axis=0)
        return np.bincount(top, minlength=layers).tolist()

    with_targets = class_targets > 0
    denominator = tp + 0.5 * fp + 0.5 * fn
    class_pq = np.where(denominator > 0, tp_iou / np.maximum(denominator, 1e-9), 0.0)
    first_block = model.num_hidden_layers - layers + 1
    result = {
        "checkpoint": CHECKPOINT,
        "images": len(items),
        "targets": targets,
        "targets_no_query_overlaps": missed,
        "blocks": [first_block + i for i in range(layers)],
        # Per way of scoring: the share of targets for which each read-out is best, the same counting an
        # earlier read-out only when it beats the last by more than 0.05 IoU, and the mean IoU per read-out.
        "best_read_out_share": {kind: [round(float(v), 4) for v in best_layer[kind] / targets] for kind in kinds},
        "earlier_better_by_0.05": {kind: [round(float(v), 4) for v in clear[kind] / targets] for kind in kinds},
        "mean_iou": {kind: [round(float(v), 4) for v in iou_sum[kind] / targets] for kind in kinds},
        "best_read_out_share_things": [round(float(v), 4) for v in by_kind["thing"] / by_kind["thing"].sum()],
        "best_read_out_share_stuff": [round(float(v), 4) for v in by_kind["stuff"] / by_kind["stuff"].sum()],
        "pq": [quality(layer, lambda c: True) for layer in range(layers)],
        "pq_things": [quality(layer, lambda c: c not in stuff) for layer in range(layers)],
        "pq_stuff": [quality(layer, lambda c: c in stuff) for layer in range(layers)],
        # Per class, which is what iFAN's Fig. 1 counts (8, 27, 45 and 53 of 133 classes).
        "classes_with_targets": int(with_targets.sum()),
        "classes_best_by_panoptic_quality": best_per_class(class_pq, with_targets),
        "classes_best_by_mean_iou": {kind: best_per_class(class_iou[kind] / np.maximum(class_targets, 1), with_targets) for kind in kinds},
        "ifan_reported_classes": [8, 27, 45, 53],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coco.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


# --------------------------------------------------------------------------
# A clip


def clip(name: str, device: str = "cuda") -> None:
    model = load(device)
    labels = model.config.id2label
    annotation = DATASETS / "coco" / "annotations" / "panoptic_val2017.json"
    if annotation.exists():
        stuff = {i for i, c in enumerate(json.loads(annotation.read_text())["categories"]) if not c["isthing"]}
    else:
        stuff = set(range(80, len(labels)))
    paths = sorted((CLIPS / name / "frames").glob("*.png"))
    winners, classes = [], []
    for path in paths:
        image = np.asarray(Image.open(path).convert("RGB"))
        pixels, (h, w) = prepare(image, device)
        frame_winners, frame_classes = [], []
        for mask_logits, class_logits in read_outs(model, pixels):
            logits = F.interpolate(mask_logits, size=(SIDE, SIDE), mode="bilinear")[0, :, :h, :w]
            winner, found = assemble(logits, class_logits[0], (h, w), stuff)
            per_query = np.full(model.config.num_queries, -1, dtype=np.int16)
            for query, label in found.items():
                per_query[query] = label
            frame_winners.append(winner.to(torch.int16).cpu().numpy())
            frame_classes.append(per_query)
        winners.append(np.stack(frame_winners))
        classes.append(np.stack(frame_classes))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{name}.npz", winner=np.stack(winners), classes=np.stack(classes),
        labels=np.array([labels[i] for i in range(len(labels))]),
        blocks=np.arange(model.num_hidden_layers - model.config.num_blocks + 1, model.num_hidden_layers + 1),
    )
    winners = np.stack(winners)
    print(f"{name}: {winners.shape}, segments per read-out in the middle frame: "
          f"{[int((np.unique(w) >= 0).sum()) for w in winners[len(winners) // 2]]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["coco", "clip"])
    parser.add_argument("clip", nargs="?", default=CLIP)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.what == "coco":
        coco(args.limit)
    else:
        clip(args.clip)


if __name__ == "__main__":
    main()
