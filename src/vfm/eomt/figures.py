"""The EoMT figures of the post on intermediate layers: what EoMT's last block throws away, from vfm.eomt.discard.

    python -m vfm.eomt.figures pick [--tag -cpu300]     list candidate objects for the video
    python -m vfm.eomt.figures video IMAGE:SEGMENT ...  the video, wide and narrow, into out/<post>/
    python -m vfm.eomt.figures charts                   the chart panels, into out/<post>/charts/
    python -m vfm.eomt.figures facts                    every number the text quotes
    python -m vfm.eomt.figures credits IMAGE:SEGMENT ...  the Flickr source and license of each image in the video

The video steps through objects of COCO val2017 for which the output read
after an earlier block is better than the output after the last block. Each
step shows the image with the object outlined, the ground truth, and the
panoptic segmentation read after blocks 21 to 24, with the IoU of the output
segment that matches the object. A query keeps its color in every read-out,
and a ground-truth segment has the color of the query matched to it after
the last block.
"""

from __future__ import annotations

import argparse
import json
import shutil

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from vfm import charts
from vfm.charts import Scale
from vfm.common import DATASETS, LAB, OUT, RENDERS
from vfm.eomt.discard import assemble_probs
from vfm.eomt.layers import SIDE, load, prepare, read_outs
from vfm.layers.render import SLUG, Tile, _query_colors, compose
from vfm.render import BACKGROUND, font

DATA = LAB / "eomt"
PUBLIC = OUT / SLUG
COCO = DATASETS / "coco"
OKAY_LICENSES = {4, 7, 8}  # CC BY, no known copyright restrictions, US government work
OUTLINE = (255, 255, 255)


def data(tag: str = "") -> dict:
    """The objects of vfm.eomt.discard, without the few that no query overlaps in any read-out, which
    vfm.eomt.layers leaves out too (12 of COCO val2017), so that both count the same 56,283 objects."""
    loaded = np.load(DATA / f"discard{tag}.npz")
    d = {key: loaded[key] for key in loaded.files}
    keep = d["oracle"].max(1) > 0
    for key, value in d.items():
        if not key.startswith("image_") and key != "names" and len(value) == len(keep):
            d[key] = value[keep]
    return d


def annotation() -> dict:
    return json.loads((COCO / "annotations" / "panoptic_val2017.json").read_text())


# --------------------------------------------------------------------------
# Choosing the objects


def pick(tag: str, best: float = 0.7, drop: float = 0.25, smallest: float = 0.015) -> None:
    """Objects that an earlier output finds well (IoU of at least `best`) and the last output finds worse
    by at least `drop` or misses, in landscape images whose license lets the post show them."""
    d = data(tag)
    meta = annotation()
    images = {i["id"]: i for i in meta["images"]}
    names = [c["name"] for c in meta["categories"]]
    pan, soft = d["pan"][:, :4], d["soft"]
    earlier_pan = pan[:, :3].max(1)
    gain = earlier_pan - pan[:, 3]
    rows = []
    for k in np.argsort(-gain):
        if gain[k] < drop:
            break
        info = images[int(d["image"][k])]
        share = d["area"][k] / (info["width"] * info["height"])
        if earlier_pan[k] < best or info["license"] not in OKAY_LICENSES or share < smallest or info["width"] < info["height"]:
            continue
        cause = "kept" if pan[k, 3] > 0 else "dropped" if d["score"][k, 3] < 0.8 else "relabeled" if d["any"][k, 3] >= 0.5 else "other"
        rows.append((int(d["image"][k]), int(d["segment"][k]), names[int(d["category"][k])], round(float(share), 3), cause,
                     np.round(pan[k], 2).tolist(), np.round(soft[k], 2).tolist(), np.round(d["score"][k], 2).tolist(),
                     d["query"][k].tolist(), info["license"]))
    print(f"{len(rows)} candidates (image, segment, class, area share, cause, output IoU 21-24, mask IoU 21-24, score, query, license)")
    for row in rows:
        print(*row)


# --------------------------------------------------------------------------
# The video


def outline(mask: np.ndarray, thickness: int) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    canvas = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(canvas, contours, -1, 1, thickness)
    return canvas.astype(bool)


def paint(gray: np.ndarray, owner: np.ndarray, colors: np.ndarray, names: dict[int, str], face, small: float = 0.02) -> np.ndarray:
    """Segments in their colors over a dimmed picture, with dark edges and a class name on the larger ones."""
    picture = np.repeat((gray[..., None] * 0.35).astype(np.uint8), 3, axis=2)
    has = owner >= 0
    picture[has] = (0.3 * picture[has] + 0.7 * colors[owner[has]]).astype(np.uint8)
    edge = np.zeros_like(has)
    edge[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    edge[1:, :] |= owner[1:, :] != owner[:-1, :]
    picture[edge] = BACKGROUND
    image = Image.fromarray(picture)
    pen = ImageDraw.Draw(image)
    for segment in np.unique(owner[has]):
        mask = owner == segment
        if mask.mean() < small or int(segment) not in names:
            continue
        ys, xs = np.nonzero(mask)
        pen.text((float(np.median(xs)), float(np.median(ys))), names[int(segment)].upper(), font=face, fill=BACKGROUND, anchor="mm")
    return np.array(image)


def letterbox(picture: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit into width x height on the page background, centered."""
    h, w = picture.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(picture, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[:] = BACKGROUND
    top, left = (height - new_h) // 2, (width - new_w) // 2
    out[top : top + new_h, left : left + new_w] = resized
    return out


def slide(model, picked: tuple[int, int], d: dict, meta: dict, tile_w: int, tile_h: int, device: str) -> dict:
    """The six pictures of one object and their labels."""
    image_id, segment_id = picked
    images = {i["id"]: i for i in meta["images"]}
    item = next(a for a in meta["annotations"] if a["image_id"] == image_id)
    category_index = {c["id"]: i for i, c in enumerate(meta["categories"])}
    names = [c["name"].split("-")[0] for c in meta["categories"]]
    stuff = {i for i, c in enumerate(meta["categories"]) if not c["isthing"]}
    info = images[image_id]
    image = np.asarray(Image.open(COCO / "val2017" / info["file_name"]).convert("RGB"))
    pixels, (h, w) = prepare(image, device)
    shown = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(shown, cv2.COLOR_RGB2GRAY)
    png = np.asarray(Image.open(COCO / "annotations" / "panoptic_val2017" / item["file_name"]).convert("RGB")).astype(np.int64)
    ids = png[..., 0] + 256 * png[..., 1] + 65536 * png[..., 2]
    ids = cv2.resize(ids.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    rows = np.nonzero(d["image"] == image_id)[0]
    row = rows[d["segment"][rows] == segment_id][0]
    colors = _query_colors(200)
    target = ids == segment_id
    scale = min(tile_w / w, tile_h / h)
    ring = max(2, round(2.2 / scale))
    edge = outline(target, ring)
    face = font(max(10, round(tile_w / 44 / scale)))
    outputs, labels = [], []
    for index, (mask_logits, class_logits) in enumerate(read_outs(model, pixels)):
        logits = F.interpolate(mask_logits, size=(SIDE, SIDE), mode="bilinear")[0, :, :h, :w]
        winner, found = assemble_probs(logits, class_logits[0].softmax(-1), (h, w), stuff)
        owner = winner.cpu().numpy()
        picture = paint(gray, owner, colors, {q: names[c] for q, c in found.items()}, face)
        picture[edge] = OUTLINE
        outputs.append(picture)
        iou = float(d["pan"][row, index])
        # The pictures may be drawn on another device than the stored numbers: check that they agree.
        here = 0.0
        for q, c in found.items():
            mine = owner == q
            inter = (mine & target).sum()
            union = (mine | target).sum() - (mine & (ids == 0) & ~target).sum()
            if c == int(d["category"][row]) and inter / union > 0.5:
                here = max(here, float(inter / union))
        if (here > 0) != (iou > 0) or abs(here - iou) > 0.03:
            print(f"warning: COCO {image_id} block {21 + index}: IoU {here:.2f} here, {iou:.2f} stored")
        labels.append(f"Layer {21 + index}/24 · " + (f"IoU {iou:.2f}" if iou > 0 else "missed"))
    # Ground truth in the colors of the last output: a segment takes the color of the output segment that covers
    # it (IoU above 0.5), else that of the query matched to it after the last block, else gray.
    gt_owner = np.full((h, w), -1, dtype=np.int64)
    gt_names: dict[int, str] = {}
    extra = 200
    gt_colors = np.concatenate([colors, np.full((64, 3), 110, dtype=np.uint8)])
    for s in item["segments_info"]:
        mask = ids == s["id"]
        if not mask.any():
            continue
        query = -1
        under, overlap = np.unique(owner[mask], return_counts=True)
        for q, inter in sorted(zip(under.tolist(), overlap.tolist()), key=lambda x: -x[1]):
            if q >= 0 and inter / (mask.sum() + (owner == q).sum() - inter) > 0.5:
                query = q
            break
        mine = rows[d["segment"][rows] == s["id"]]
        if query < 0 and len(mine) and d["query"][mine[0], -1] >= 0:
            query = int(d["query"][mine[0], -1])
        if query < 0:
            query, extra = extra, extra + 1
        gt_owner[mask] = query
        gt_names[query] = names[category_index[s["category_id"]]]
    pictures = [shown.copy(), paint(gray, gt_owner, gt_colors, gt_names, face)] + outputs
    pictures[0][edge] = OUTLINE
    pictures[1][edge] = OUTLINE
    labels = [f"COCO {image_id} · {names[int(d['category'][row])]}", "Ground truth"] + labels
    return {"pictures": [letterbox(p, tile_w, tile_h) for p in pictures], "labels": labels}


def video(picks: list[tuple[int, int]], wide: bool, device: str, tag: str = "", seconds: float = 3.5, fps: int = 12) -> dict:
    d = data(tag)
    meta = annotation()
    model = load(device)
    cols, tile_width, display, crf = (3, 640, 1240, 27) if wide else (2, 384, 350, 28)
    tile_w = tile_width
    tile_h = tile_w * 3 // 4
    steps = [slide(model, p, d, meta, tile_w, tile_h, device) for p in picks]
    hold = int(seconds * fps)
    tiles = []
    for t in range(6):
        frames = [s["pictures"][t] for s in steps for _ in range(hold)]
        labels = [s["labels"][t] for s in steps for _ in range(hold)]
        tiles.append(Tile(labels, frames))
    name = "eomt-objects" + ("" if wide else "-narrow")
    out = RENDERS / "coco" / f"{name}.mp4"
    info = compose(tiles, cols, out, tile_width, hold * len(steps), fps, display, hold // 2, crf, tile_height=tile_h)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for extension in (".mp4", ".jpg"):
        shutil.copyfile(out.with_suffix(extension), PUBLIC / f"{name}{extension}")
    return info


# --------------------------------------------------------------------------
# Charts and numbers


class Percent(Scale):
    """Ticks in whole percent with the sign, bar values with one decimal and without it, so that two
    neighboring values such as 0.7 and 1.3 stay apart and fit over their bars."""

    def label(self, value: float) -> str:
        whole = abs(value * 100 - round(value * 100)) < 1e-9
        return f"{value * 100:.0f}%" if whole else f"{value * 100:.1f}"


def counts(d: dict, margin: float = 0.05) -> dict:
    """Per earlier read-out: the share of objects for which it is better than the last, and the reverse."""
    soft, pan = d["soft"], d["pan"][:, :4]
    n = len(soft)
    out = {"mask_earlier": [], "mask_last": [], "output_earlier": [], "output_last": []}
    for l in range(3):
        out["mask_earlier"].append(float((soft[:, l] > soft[:, 3] + margin).sum() / n))
        out["mask_last"].append(float((soft[:, 3] > soft[:, l] + margin).sum() / n))
        out["output_earlier"].append(float(((pan[:, l] > 0) & (pan[:, 3] == 0)).sum() / n))
        out["output_last"].append(float(((pan[:, 3] > 0) & (pan[:, l] == 0)).sum() / n))
    return out


def chart_panels(tag: str = "") -> list[str]:
    d = data(tag)
    c = counts(d)
    legend = [("earlier layer better", 2), ("layer 24 better", 1)]
    groups = lambda a, b: [(f"{21 + l}", [(2, c[a][l]), (1, c[b][l])]) for l in range(3)]
    top = max(max(v) for v in c.values())
    step = 0.02 if top <= 0.1 else 0.05
    high = step * np.ceil(top / step)
    scale = Percent(0, float(high), [round(float(t), 3) for t in np.arange(0, high + 1e-9, step)], percent=True)
    return [
        charts.bars("The mask of the matched query", groups("mask_earlier", "mask_last"), legend, scale,
                    "Share of COCO objects for which the mask of the query matched to the object is better by more than 0.05 soft IoU when read after an earlier layer than after layer 24, and the reverse.",
                    x_label="earlier layer, against layer 24"),
        charts.bars("The object in the output", groups("output_earlier", "output_last"), legend, scale,
                    "Share of COCO objects that the panoptic output read after an earlier layer finds (IoU above 0.5, right class) and the output after layer 24 misses, and the reverse.",
                    x_label="earlier layer, against layer 24"),
    ]


def charts_main(tag: str = "") -> None:
    folder = PUBLIC / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    for index, svg in enumerate(chart_panels(tag)):
        (folder / f"eomt-{index + 1}.svg").write_text(svg)
    print("eomt-1.svg, eomt-2.svg")


def facts(tag: str) -> None:
    d = data(tag)
    result = json.loads((DATA / f"discard{tag}.json").read_text())
    soft, pan, hard = d["soft"], d["pan"], d["hard"]
    n = len(soft)
    pct = lambda x: f"{100 * x:.1f}%"
    print(f"objects {n}, images {result['images']}")
    print("mean soft IoU per read-out", np.round(soft.mean(0), 4), "best of four", round(float(soft.max(1).mean()), 4))
    print("mean hard IoU per read-out", np.round(hard.mean(0), 4), "best of four", round(float(hard.max(1).mean()), 4))
    gain = soft[:, :3].max(1) - soft[:, 3]
    for m in (0, 0.02, 0.05, 0.1, 0.2, 0.3):
        print(f"  an earlier mask better than the last by more than {m}: {pct((gain > m).mean())}; the last better than all earlier by more than {m}: {pct((-gain > m).mean())}")
    same = (d["query"] == d["query"][:, -1:]).all(1)
    print("matched query the same in all four read-outs:", pct(same.mean()))
    found = pan[:, :4] > 0
    print("found in the output, per read-out:", [pct(x) for x in found.mean(0)], "by any:", pct(found.any(1).mean()))
    print("found by an earlier output and missed by the last:", pct((found[:, :3].any(1) & ~found[:, 3]).mean()),
          " found by the last and by no earlier:", pct((found[:, 3] & ~found[:, :3].any(1)).mean()))
    lost = found[:, :3].any(1) & ~found[:, 3]
    if lost.any():
        dropped = lost & (d["score"][:, 3] < 0.8)
        relabeled = lost & ~dropped & (d["any"][:, 3] >= 0.5)
        print(f"  of the {lost.sum()} lost: matched query's score after the last block below 0.8: {pct(dropped.sum() / lost.sum())};"
              f" an output segment of another class covers it (IoU >= 0.5): {pct(relabeled.sum() / lost.sum())};"
              f" the rest (mask merged, cut or taken by another query): {pct((lost & ~dropped & ~relabeled).sum() / lost.sum())}")
        print("  best earlier output IoU of the lost, median", round(float(np.median(pan[lost, :3].max(1))), 3),
              "; share above 0.7:", pct((pan[lost, :3].max(1) >= 0.7).mean()))
    print("mean output IoU (0 if missed):", np.round(pan.mean(0), 4), "best of four read-outs:", round(float(pan[:, :4].max(1).mean()), 4))
    for size, (low, high) in {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e12)}.items():
        pick = (d["area"] >= low) & (d["area"] < high)
        top = 3 - np.argmax(soft[pick][:, ::-1], axis=1)
        print(f"  {size} ({pick.sum()}): best mask read-out shares", np.round(np.bincount(top, minlength=4) / pick.sum(), 3),
              " earlier better by >0.05:", pct((gain[pick] > 0.05).mean()))
    for name in ("things", "stuff"):
        pick = d["thing"] if name == "things" else ~d["thing"]
        print(f"  {name}: earlier mask better by >0.05: {pct((gain[pick] > 0.05).mean())}, lost from the output: {pct((found[pick, :3].any(1) & ~found[pick, 3]).mean())}")
    # How firm is the count of classes for which a read-out is the best? The class means of the four
    # read-outs lie close together, so the objects of each class are drawn again with replacement.
    for name, values in (("matched query, soft IoU", soft), ("best of all queries", d["oracle"])):
        members = [np.flatnonzero(d["category"] == c) for c in np.unique(d["category"])]
        means = np.stack([values[m].mean(0) for m in members])  # (classes, read-outs)
        ranked = np.sort(means, axis=1)
        margin = ranked[:, -1] - ranked[:, -2]
        rng = np.random.default_rng(0)
        drawn = np.stack([np.bincount(np.argmax(np.stack([values[rng.choice(m, len(m))].mean(0) for m in members]), axis=1), minlength=4)
                          for _ in range(500)])
        low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
        print(f"classes best per read-out, {name}: {np.bincount(means.argmax(1), minlength=4).tolist()} of {len(members)}; "
              f"margin between the best and the second read-out of a class: median {np.median(margin):.4f}, below 0.005 for {pct((margin < 0.005).mean())}; "
              f"objects of each class drawn again 500 times: 95% of the counts within {[f'{int(a)}-{int(b)}' for a, b in zip(low, high)]}")
    print(json.dumps({k: result[k] for k in ("panoptic", "pixel_accuracy", "pixels_lost_to_last_by_read_out", "pixels_right_earlier_wrong_last",
                                              "pixels_right_last_wrong_all_earlier", "pixels_right_in_any_read_out")}, indent=1))
    print("bars:", {k: [pct(x) for x in v] for k, v in counts(d).items()})


BASE58 = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"


def short_link(photo: int) -> str:
    """Flickr's short link to a photo page, which needs no user name."""
    text = ""
    while photo:
        photo, digit = divmod(photo, 58)
        text = BASE58[digit] + text
    return f"https://flic.kr/p/{text}"


def credits(picks: list[tuple[int, int]]) -> None:
    """Where the images of the video come from, for the list of sources."""
    meta = annotation()
    images = {i["id"]: i for i in meta["images"]}
    licenses = {l["id"]: l for l in meta["licenses"]}
    for image_id in dict.fromkeys(p[0] for p in picks):
        info = images[image_id]
        photo = int(info["flickr_url"].rsplit("/", 1)[1].split("_")[0])
        license = licenses[info["license"]]
        print(f"COCO {image_id}: Flickr photo {photo}, {short_link(photo)}, {license['name']} ({license['url']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["pick", "video", "charts", "facts", "credits"])
    parser.add_argument("objects", nargs="*", help="IMAGE:SEGMENT for the video")
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--narrow-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.what == "pick":
        pick(args.tag)
    elif args.what == "facts":
        facts(args.tag)
    elif args.what == "charts":
        charts_main(args.tag)
    elif args.what == "credits":
        credits([tuple(int(x) for x in o.split(":")) for o in args.objects])
    else:
        picks = [tuple(int(x) for x in o.split(":")) for o in args.objects]
        layouts = [False] if args.narrow_only else [True, False]
        with torch.inference_mode():
            for wide in layouts:
                print(video(picks, wide, args.device, args.tag))


if __name__ == "__main__":
    main()
