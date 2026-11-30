"""What EoMT's last block throws away: every object of COCO val2017, read after each of the last four blocks.

    python -m vfm.eomt.discard coco [--limit N] [--device cpu] [--tag -trial]
        per-object and per-read-out statistics -> eomt/discard.npz, eomt/discard.json

iFAN (arXiv 2608.03216) says that "final-layer decoding may discard superior
predictions from intermediate layers". vfm.eomt.layers counts for how many
classes and objects an earlier read-out of EoMT has the better mask. This
script keeps the numbers per object, so that the size of each earlier win
can be shown, and asks the same question of what a read-out would output:

masks       For each ground-truth segment and read-out: the query that the
            model's Hungarian matcher assigns to it, the hard and soft IoU of
            that query's mask (iFAN scores with the soft one), the best hard
            IoU of any query, and the matched query's probability of the right
            class and its score (the largest class probability), which decides
            whether the panoptic step keeps it (above 0.8).
output      The panoptic segmentation that each read-out would output, with the
            post-processing of the reference code. Per segment the IoU of the
            output segment matched to it (same class, IoU above 0.5, as in
            panoptic quality; 0 if none), the best IoU of any output segment
            whatever its class, and panoptic quality, segmentation quality and
            recognition quality per read-out. Per pixel, how many ground-truth
            pixels each output labels correctly, and how many an earlier
            output labels correctly and the last does not.
combined    Four outputs that use earlier read-outs at inference without any
            training: mask logits and class probabilities averaged over the
            last two or all four read-outs, and the average of the four for
            only the masks or only the classes. The query is the same token
            in every read-out, so averaging per query is well defined.

Masks are compared at the model's input resolution (longest side 640), as in
vfm.eomt.layers, whose panoptic quality of the last read-out (55.9) this
reproduces.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vfm.common import DATASETS, LAB
from vfm.eomt.layers import MASK_THRESHOLD, OVERLAP_THRESHOLD, SCORE_THRESHOLD, SIDE, load, prepare, read_outs

OUT = LAB / "eomt"
COMBINED = ("mean_last2", "mean_all", "masks_all", "classes_all")


def assemble_probs(mask_logits: torch.Tensor, probs: torch.Tensor, size: tuple[int, int], stuff: set[int]):
    """vfm.eomt.layers.assemble with class probabilities in place of logits, so that averaged probabilities can be fed in."""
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


def score_output(winner, found, gt_map, segments_n, labels, crowd, void_index):
    """Per ground-truth segment: IoU of the output segment matched in the panoptic-quality sense, and the best IoU of any
    output segment. Also the TP / FP / FN bookkeeping per class.

    gt_map (h, w) holds the index of the ground-truth segment of every pixel, ``void_index`` for void."""
    device = winner.device
    queries = sorted(found)
    p = len(queries)
    compact = torch.full((int(winner.max().item()) + 2,), p, dtype=torch.long, device=device)  # -1 -> p (none)
    for i, query in enumerate(queries):
        compact[query + 1] = i
    pred_map = compact[winner + 1]
    g1 = segments_n + 1
    joint = torch.bincount((pred_map * g1 + gt_map).flatten(), minlength=(p + 1) * g1).view(p + 1, g1).double()
    pred_area = joint.sum(1)
    gt_area = joint.sum(0)
    inter = joint[:p, :segments_n]
    void_in = joint[:p, segments_n]
    union = pred_area[:p, None] + gt_area[None, :segments_n] - inter
    iou_any = inter / union.clamp_min(1)  # class-agnostic, plain IoU
    iou_pq = inter / (union - void_in[:, None]).clamp_min(1)  # panoptic quality leaves void pixels out of the union
    pred_labels = torch.tensor([found[q] for q in queries], device=device, dtype=torch.long)
    pan = torch.zeros(segments_n, device=device, dtype=torch.float64)
    best_any = iou_any.max(0).values if p else torch.zeros(segments_n, device=device, dtype=torch.float64)
    tp, fp = [], []  # (label, iou) and label
    matched = torch.zeros(segments_n, dtype=torch.bool, device=device)
    for i in range(p):
        same = labels == pred_labels[i]
        hit = False
        if same.any():
            candidates = torch.where(same, iou_pq[i], torch.full_like(iou_pq[i], -1))
            k = int(candidates.argmax())
            if candidates[k] > 0.5 and not crowd[k]:
                tp.append((int(pred_labels[i]), float(candidates[k])))
                pan[k] = candidates[k]
                matched[k] = True
                hit = True
        if not hit:
            ignore = void_in[i] + (inter[i] * (same & crowd)).sum()
            if ignore / pred_area[i].clamp_min(1) <= 0.5:
                fp.append(int(pred_labels[i]))
    return pan, best_any, matched, tp, fp, pred_map, pred_labels


def coco(limit: int | None, device: str, tag: str = "") -> None:
    root = DATASETS / "coco"
    annotation = json.loads((root / "annotations" / "panoptic_val2017.json").read_text())
    categories = annotation["categories"]
    category_index = {c["id"]: i for i, c in enumerate(categories)}
    stuff = {i for i, c in enumerate(categories) if not c["isthing"]}
    classes = len(categories)
    model = load(device)
    matcher = model.criterion.matcher
    images = {image["id"]: image for image in annotation["images"]}
    items = sorted(annotation["annotations"], key=lambda a: a["image_id"])[:limit]
    blocks = model.config.num_blocks
    names = [str(model.num_hidden_layers - blocks + 1 + i) for i in range(blocks)] + list(COMBINED)
    variants = len(names)

    rows = {key: [] for key in ("image", "segment", "category", "thing", "area")}
    per_read_out = {key: [] for key in ("query", "hard", "soft", "oracle", "p_true", "score")}
    per_variant = {key: [] for key in ("pan", "any")}
    tp = np.zeros((variants, classes))
    tp_iou = np.zeros((variants, classes))
    fp = np.zeros((variants, classes))
    fn = np.zeros((variants, classes))
    pixels_total = 0
    pixels_correct = np.zeros(variants, dtype=np.int64)
    pixels_lost = np.zeros(blocks - 1, dtype=np.int64)  # an earlier output right and the last wrong, per earlier read-out
    pixels_lost_any = pixels_gained_all = pixels_any = 0
    image_rows = {key: [] for key in ("image", "license", "pixels", "correct", "lost_any", "gained_all")}
    start = time.time()

    for count, item in enumerate(items):
        info = images[item["image_id"]]
        image = np.asarray(Image.open(root / "val2017" / info["file_name"].replace(".png", ".jpg")).convert("RGB"))
        pixels, (h, w) = prepare(image, device)
        png = np.asarray(Image.open(root / "annotations" / "panoptic_val2017" / item["file_name"]).convert("RGB")).astype(np.int64)
        ids = png[..., 0] + 256 * png[..., 1] + 65536 * png[..., 2]
        ids = torch.from_numpy(ids).to(device)[None, None].float()
        ids = F.interpolate(ids, size=(h, w), mode="nearest")[0, 0].long()
        segments = item["segments_info"]
        n = len(segments)
        gt_map = torch.full((h, w), n, dtype=torch.long, device=device)
        for k, s in enumerate(segments):
            gt_map[ids == s["id"]] = k
        truth = torch.stack([gt_map == k for k in range(n)]) if n else torch.zeros(0, h, w, dtype=torch.bool, device=device)
        crowd = torch.tensor([bool(s["iscrowd"]) for s in segments], device=device, dtype=torch.bool)
        labels = torch.tensor([category_index[s["category_id"]] for s in segments], device=device, dtype=torch.long)
        present = truth.flatten(1).any(1)
        valid = present & ~crowd
        valid_index = torch.nonzero(valid).flatten()
        truth_f = truth.flatten(1).float()
        padded = F.pad(truth[valid_index].float(), (0, SIDE - w, 0, SIDE - h))
        gt_class = torch.cat((labels, labels.new_tensor([-1])))[gt_map]  # -1 on void
        counted = gt_class >= 0

        outs = read_outs(model, pixels)
        logits_all = [mask_logits for mask_logits, _ in outs]  # (1, Q, 160, 160)
        probs_all = [class_logits.softmax(-1) for _, class_logits in outs]  # (1, Q, K + 1)
        candidates = [(logits_all[i], probs_all[i]) for i in range(blocks)]
        mean_masks = torch.stack(logits_all).mean(0)
        mean_probs = torch.stack(probs_all).mean(0)
        candidates += [
            (torch.stack(logits_all[-2:]).mean(0), torch.stack(probs_all[-2:]).mean(0)),
            (mean_masks, mean_probs),
            (mean_masks, probs_all[-1]),
            (logits_all[-1], mean_probs),
        ]

        q_rows = {key: [] for key in per_read_out}
        v_rows = {key: [] for key in per_variant}
        correct_maps = []
        for v, (mask_logits, probs) in enumerate(candidates):
            logits = F.interpolate(mask_logits, size=(SIDE, SIDE), mode="bilinear")[0, :, :h, :w]
            if v < blocks:
                # The mask each read-out offers for each object.
                masks = (logits > 0).flatten(1).float()
                inter = masks @ truth_f.T
                union = masks.sum(1, keepdim=True) + truth_f.sum(1) - inter
                hard = inter / union.clamp_min(1)
                query = torch.full((len(valid_index),), -1, dtype=torch.long, device=device)
                matched_hard = torch.zeros(len(valid_index), device=device)
                soft = torch.zeros(len(valid_index), device=device)
                p_true = torch.zeros(len(valid_index), device=device)
                score = torch.zeros(len(valid_index), device=device)
                if len(valid_index):
                    torch.manual_seed(count)  # the matcher samples points; the same ones for every read-out
                    class_logits = outs[v][1]
                    q, order = matcher(mask_logits.float(), class_logits.float(), [padded], [labels[valid_index]])[0]
                    q, order = q.to(device), order.to(device)
                    query[order] = q
                    matched_hard[order] = hard[q, valid_index[order]]
                    probability = logits[q].sigmoid().flatten(1)
                    target = truth_f[valid_index[order]]
                    overlap = (probability * target).sum(1)
                    soft[order] = overlap / (probability.sum(1) + target.sum(1) - overlap).clamp_min(1e-6)
                    p_true[order] = probs[0, q, labels[valid_index[order]]]
                    score[order] = probs[0, q, :-1].max(-1).values
                q_rows["query"].append(query)
                q_rows["hard"].append(matched_hard)
                q_rows["soft"].append(soft)
                q_rows["oracle"].append(hard.max(0).values[valid_index] if len(valid_index) else soft)
                q_rows["p_true"].append(p_true)
                q_rows["score"].append(score)
            # What this read-out, or combination, would output.
            winner, found = assemble_probs(logits, probs[0], (h, w), stuff)
            pan, best_any, matched, tps, fps, pred_map, pred_labels = score_output(winner, found, gt_map, n, labels, crowd, n)
            v_rows["pan"].append(pan[valid_index].float())
            v_rows["any"].append(best_any[valid_index].float())
            for label, iou in tps:
                tp[v, label] += 1
                tp_iou[v, label] += iou
            for label in fps:
                fp[v, label] += 1
            for k in torch.nonzero(valid & ~matched).flatten().tolist():
                fn[v, int(labels[k])] += 1
            pred_class = torch.cat((pred_labels, pred_labels.new_tensor([-2])))[pred_map]
            correct = (pred_class == gt_class) & counted
            pixels_correct[v] += int(correct.sum())
            if v < blocks:
                correct_maps.append(correct)

        # Per pixel: what the last output gets wrong that an earlier one got right, and the reverse.
        earlier = torch.stack(correct_maps[:-1])
        last = correct_maps[-1]
        for i in range(blocks - 1):
            pixels_lost[i] += int((earlier[i] & ~last).sum())
        lost_any = int((earlier.any(0) & ~last).sum())
        gained_all = int((last & ~earlier.any(0)).sum())
        pixels_lost_any += lost_any
        pixels_gained_all += gained_all
        pixels_any += int((earlier.any(0) | last).sum())
        total = int(counted.sum())
        pixels_total += total
        image_rows["image"].append(item["image_id"])
        image_rows["license"].append(info["license"])
        image_rows["pixels"].append(total)
        image_rows["correct"].append([int(c.sum()) for c in correct_maps])
        image_rows["lost_any"].append(lost_any)
        image_rows["gained_all"].append(gained_all)

        for k in valid_index.tolist():
            rows["image"].append(item["image_id"])
            rows["segment"].append(segments[k]["id"])
            rows["category"].append(int(labels[k]))
            rows["thing"].append(int(labels[k]) not in stuff)
            rows["area"].append(segments[k]["area"])
        for key in per_read_out:
            per_read_out[key].append(torch.stack(q_rows[key], 1).cpu().numpy() if len(valid_index) else np.zeros((0, blocks)))
        for key in per_variant:
            per_variant[key].append(torch.stack(v_rows[key], 1).cpu().numpy() if len(valid_index) else np.zeros((0, variants)))
        if count % 250 == 0:
            print(f"{count}/{len(items)} images, {time.time() - start:.0f} s", flush=True)

    arrays = {key: np.asarray(values) for key, values in rows.items()}
    arrays.update({key: np.concatenate(values).astype(np.int16 if key == "query" else np.float32) for key, values in per_read_out.items()})
    arrays.update({key: np.concatenate(values).astype(np.float32) for key, values in per_variant.items()})
    arrays.update({f"image_{key}": np.asarray(values) for key, values in image_rows.items()})
    arrays["names"] = np.asarray(names)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"discard{tag}.npz", **arrays)

    def quality(v: int, select=lambda c: True) -> dict:
        pq, sq, rq = [], [], []
        for c in range(classes):
            if not select(c):
                continue
            d = tp[v, c] + 0.5 * fp[v, c] + 0.5 * fn[v, c]
            if d > 0:
                pq.append(tp_iou[v, c] / d)
                rq.append(tp[v, c] / d)
                sq.append(tp_iou[v, c] / tp[v, c] if tp[v, c] else 0.0)
        return {"pq": round(100 * float(np.mean(pq)), 2), "sq": round(100 * float(np.mean(sq)), 2), "rq": round(100 * float(np.mean(rq)), 2)}

    result = {
        "images": len(items),
        "objects": int(len(arrays["image"])),
        "variants": names,
        "panoptic": {name: quality(v) for v, name in enumerate(names)},
        "panoptic_things": {name: quality(v, lambda c: c not in stuff) for v, name in enumerate(names)},
        "panoptic_stuff": {name: quality(v, lambda c: c in stuff) for v, name in enumerate(names)},
        # Output segments that match an object (tp), that match none (fp), and objects no segment matches (fn).
        "segments": {name: {"tp": int(tp[v].sum()), "fp": int(fp[v].sum()), "fn": int(fn[v].sum())} for v, name in enumerate(names)},
        "pixel_accuracy": {name: round(float(pixels_correct[v] / pixels_total), 4) for v, name in enumerate(names)},
        "pixels_lost_to_last_by_read_out": [round(float(x / pixels_total), 4) for x in pixels_lost],
        "pixels_right_earlier_wrong_last": round(pixels_lost_any / pixels_total, 4),
        "pixels_right_last_wrong_all_earlier": round(pixels_gained_all / pixels_total, 4),
        "pixels_right_in_any_read_out": round(pixels_any / pixels_total, 4),
        "seconds": round(time.time() - start),
    }
    (OUT / f"discard{tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["coco"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tag", default="", help="suffix of the output files, for trial runs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    coco(args.limit, args.device, args.tag)


if __name__ == "__main__":
    main()
