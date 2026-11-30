"""Draw the chart panels of the post on intermediate layers.

    python -m vfm.layers.charts [FIGURE ...] [--preview DIR]

Reads the statistics of vfm.layers.stats and vfm.layers.poke, the probe results
of vfm.probes.fit and the similarities of vfm.layers.cka, and writes one SVG per
panel to ``out/vision-foundation-models-layer-by-layer/charts/<figure>-<n>.svg``.
Without names it draws the figures of the post; a few more views can be drawn
by name (see ``EXTRA``). ``--preview DIR`` also writes an HTML page with what
was drawn, to look at it in a browser.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from vfm import charts
from vfm.charts import NAMES, PANELS, SLOT, Scale, Series
from vfm.common import FEATURES, OUT, PROBES, spair_keys
# The charts are drawn on the clip of the post, whatever LAYERS_CLIP says.
from vfm.layers.render import POST_CLIP as CLIP, SLUG

PUBLIC = OUT / SLUG / "charts"


def clip_stats(key: str) -> dict:
    return json.loads((FEATURES / CLIP / "layers" / f"{key}.stats.json").read_text())


def poke_stats(key: str) -> dict:
    return json.loads((FEATURES / CLIP / "layers" / f"{key}.poke.json").read_text())


def probe_results(key: str) -> dict:
    return spair_keys(json.loads((PROBES / "results" / f"{key}.json").read_text()))


def per_model(load, name, output=None) -> dict[str, Series]:
    """A statistic per block for every model that has it. `name` is a key or a function of the loaded data."""
    found = {}
    for key in charts.ORDER:
        try:
            data = load(key)
        except FileNotFoundError:
            continue
        values = name(data) if callable(name) else data[name]
        found[key] = Series(NAMES[key], SLOT[key], [float(v) for v in values],
                            None if output is None else output(data), key)
    return found


def family_panels(series: dict[str, Series], scale: Scale, y_label: str, what: str, **options) -> list[str]:
    panels = []
    rows = max(-(-sum(k in series for k in keys) // 2) for _, keys in PANELS)
    for title, keys in PANELS:
        members = [series[k] for k in keys if k in series]
        if members:
            description = f"{what}, after each layer, for {', '.join(s.name for s in members)}."
            panels.append(charts.lines(title, members, scale, description, y_label, legend_rows=rows, x_label="layer ÷ depth", unit="layer", **options))
    return panels


def out_of(name: str):
    return lambda data: float(data["output"][name]) if data.get("has_final_norm") else None


def smoothness() -> list[str]:
    series = per_model(clip_stats, "neighbour_cosine", out_of("neighbour_cosine"))
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]), "cosine to the next token", "Cosine similarity between neighboring tokens")


def position() -> list[str]:
    series = per_model(clip_stats, "position_noise", out_of("position_noise"))
    return family_panels(series, Scale(-0.25, 1, [0, 0.25, 0.5, 0.75, 1]), "position R² on noise", "How well a token's position is read from its feature on frames of random pixels")


def same_place() -> list[str]:
    series = per_model(clip_stats, "noise_same_place_cosine", out_of("noise_same_place_cosine"))
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]), "cosine, same place, two noise frames", "Cosine similarity between the same token position in two frames of random pixels")


def norms() -> list[str]:
    series = per_model(clip_stats, "norm_mean")
    return family_panels(series, Scale(1, 100000, [1, 10, 100, 1000, 10000, 100000], digits=0, log=True), "mean token norm", "Mean norm of the residual stream", show_output=False)


def rank() -> list[str]:
    series = per_model(clip_stats, "effective_rank", out_of("effective_rank"))
    return family_panels(series, Scale(1, 300, [1, 3, 10, 30, 100, 300], digits=0, log=True), "effective rank", "Participation ratio of the covariance spectrum")


def to_last() -> list[str]:
    series = per_model(clip_stats, "cosine_to_last")
    return family_panels(series, Scale(-0.25, 1, [0, 0.25, 0.5, 0.75, 1]), "cosine to the last layer", "Cosine similarity between a token after each layer and the same token after the last", show_output=False)


def outliers() -> list[str]:
    series = per_model(clip_stats, "norm_max_over_median")
    return family_panels(series, Scale(1, 100, [1, 3, 10, 30, 100], digits=0, log=True), "largest norm ÷ median norm", "Largest token norm over the median token norm", show_output=False)


def radial() -> list[str]:
    series = per_model(clip_stats, "norm_cv", out_of("norm_cv"))
    return family_panels(series, Scale(0, 0.6, [0, 0.2, 0.4, 0.6], digits=1), "spread of token norms (std ÷ mean)", "Coefficient of variation of token norms")


def combo(recipe: str, name: str):
    return lambda data: float(data["combos"][recipe][name])


def semantic() -> list[str]:
    series = per_model(probe_results, "miou", combo("output", "miou"))
    return family_panels(series, Scale(0, 0.55, [0, 0.1, 0.2, 0.3, 0.4, 0.5], digits=1), "ADE20K mIoU, linear probe",
                         "Mean intersection over union of a linear probe on ADE20K token labels")


def depth() -> list[str]:
    series = per_model(probe_results, "depth_rmse", combo("output", "depth_rmse"))
    return family_panels(series, Scale(0.4, 1.3, [0.4, 0.6, 0.8, 1.0, 1.2], digits=1), "NYU depth RMSE in m · lower is better",
                         "Root mean squared error in meters of a linear probe for depth on NYU Depth v2")


def correspondence() -> list[str]:
    series = per_model(probe_results, lambda d: d["spair"]["pck_centred"], lambda d: float(d["spair"].get("pck_output_centred", d["spair"]["pck_output"])))
    return family_panels(series, Scale(0, 0.7, [0, 0.2, 0.4, 0.6], digits=1), "SPair-71k PCK@0.1, no training",
                         "Share of keypoints transferred correctly by nearest neighbor on SPair-71k")


def detail() -> list[str]:
    series = per_model(probe_results, "detail_r2", combo("output", "detail_r2"))
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]), "pixel detail R², linear read-out",
                         "Share of the variance of a patch's pixels, after removing its mean color, that a linear read-out recovers")


def color() -> list[str]:
    series = per_model(probe_results, "colour_r2", combo("output", "colour_r2"))
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]), "mean color R², linear read-out",
                         "Share of the variance of a patch's mean color that a linear read-out recovers")


def position_images() -> list[str]:
    series = per_model(probe_results, "position_val_r2", combo("output", "position_val_r2"))
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]), "position R² on held-out images",
                         "How well a token's position is read from its feature on held-out ADE20K images")


def position_noise() -> list[str]:
    series = per_model(probe_results, "position_noise_r2", combo("output", "position_noise_r2"))
    return family_panels(series, Scale(-0.25, 1, [0, 0.25, 0.5, 0.75, 1]), "position R² on noise",
                         "How well a readout fitted on ADE20K reads a token's position on frames of random pixels")


TASKS = [  # name, slot, values of a model, higher is better
    ("semantics", 1, lambda d: d["miou"], True),
    ("depth", 2, lambda d: d["depth_rmse"], False),
    ("correspondence", 3, lambda d: d["spair"]["pck_centred"], True),
]
HALF = ("half of the pixel detail", 4)  # the last block from which a linear read-out still recovers half of it
NEAR = 0.05  # blocks within this share of the curve's range of its best count as "as good"


def best_block(values: list[float], higher: bool) -> tuple[int, int, int]:
    """Zero-based index of the best block, and the first and last block that are nearly as good."""
    v = np.asarray(values, dtype=float) * (1 if higher else -1)
    best = int(v.argmax())
    near = np.flatnonzero(v >= v.max() - NEAR * (v.max() - v.min()))
    return best, int(near.min()), int(near.max())


def best() -> list[str]:
    panels = []
    legend = [(f"best for {name}", slot) for name, slot, _, _ in TASKS] + [HALF]
    for title, keys in PANELS:
        rows = []
        for key in keys:
            try:
                data = probe_results(key)
            except FileNotFoundError:
                continue
            depth_blocks = data["depth"]
            markers = []
            for name, slot, values, higher in TASKS:
                index, first, last = best_block(values(data), higher)
                tip = f"{NAMES[key]}, {name}: best after layer {index + 1} of {depth_blocks}; within 5% of the range from layer {first + 1} to {last + 1}"
                markers.append((slot, (index + 1) / depth_blocks, (first + 1) / depth_blocks, (last + 1) / depth_blocks, tip))
            kept = [i for i, v in enumerate(data["detail_r2"]) if v >= 0.5]
            if kept:
                share = (kept[-1] + 1) / depth_blocks
                markers.append((HALF[1], share, share, share,
                                f"{NAMES[key]}: a linear read-out recovers at least half of the pixel detail up to layer {kept[-1] + 1} of {depth_blocks}"))
            rows.append((NAMES[key], markers))
        if rows:
            panels.append(charts.dots(title, rows, legend, f"The layer that is best for each of three probes, and the last layer that keeps half of the pixel detail, for {', '.join(n for n, _ in rows)}.",
                                      legend_columns=1, x_label="layer ÷ depth"))
    return panels


def similarity(source: str = "ade") -> tuple[list[str], dict]:
    data = np.load(PROBES / f"similarity.{source}.npz")
    present = set(str(m) for m in data["models"])
    return [k for k in charts.ORDER if k in present], data


def between(data, metric: str, a: str, b: str) -> np.ndarray:
    """(blocks of a, blocks of b), whichever way round the pair was stored."""
    name = f"{metric}:{a}|{b}"
    return data[name] if name in data else data[f"{metric}:{b}|{a}"].T


def at_share(matrix: np.ndarray, share_a: float, share_b: float) -> float:
    rows, cols = matrix.shape
    return float(matrix[max(0, round(share_a * rows) - 1), max(0, round(share_b * cols) - 1)])


def agreement(metric: str = "cka") -> list[str]:
    """Model against model at the same relative depth, at four depths."""
    from vfm.render import similarity_ramp

    keys, data = similarity()
    ramp = similarity_ramp()
    groups = [sum(k in keys for k in members) for _, members in PANELS]
    high = 1.0 if metric == "cka" else 0.6
    panels = []
    for share, label in ((0.25, "A quarter of the way in"), (0.5, "Halfway"), (0.75, "Three quarters"), (1.0, "After the last layer")):
        values = np.array([[1.0 if a == b and metric == "cka" else at_share(between(data, metric, a, b), share, share) for b in keys] for a in keys])
        description = f"{'Linear CKA' if metric == 'cka' else 'Share of common nearest neighbors'} between every pair of models, each read at {share:g} of its depth."
        panels.append(charts.matrix(label, [NAMES[k] for k in keys], values, ramp, description, high=high,
                                    note="linear CKA" if metric == "cka" else "shared neighbors", groups=groups))
    return panels


def agreement_curves(metric: str = "cka") -> list[str]:
    """For every block of a model, how alike it is to the other models at the same relative depth, on average."""
    keys, data = similarity()
    series = {}
    for a in keys:
        depth_blocks = between(data, metric, a, a).shape[0]
        values = []
        for block in range(depth_blocks):
            share = (block + 1) / depth_blocks
            values.append(float(np.mean([at_share(between(data, metric, a, b), share, share) for b in keys if b != a])))
        series[a] = Series(NAMES[a], SLOT[a], values, None, a)
    scale = Scale(0, 1, [0, 0.25, 0.5, 0.75, 1]) if metric == "cka" else Scale(0, 0.5, [0, 0.1, 0.2, 0.3, 0.4, 0.5], digits=1)
    label = "mean CKA to the other models" if metric == "cka" else "neighbors shared with other models"
    return family_panels(series, scale, label, "Similarity to the other models at the same relative depth", show_output=False)


def structure(source: str = "ade") -> list[str]:
    """Linear CKA between every pair of blocks of a model."""
    from vfm.render import similarity_ramp

    ramp = similarity_ramp()
    panels = []
    for title, keys in PANELS:
        cells = []
        for key in keys:
            clip_path = FEATURES / CLIP / "layers" / f"{key}.cka.npy"
            ade_path = PROBES / "results" / f"{key}.npz"
            if source == "ade" and ade_path.exists():
                cells.append((NAMES[key], np.load(ade_path)["cka"]))
            elif source == "clip" and clip_path.exists():
                cells.append((NAMES[key], np.load(clip_path)))
        if cells:
            description = f"Linear CKA between the layers of {', '.join(name for name, _ in cells)}. Layer 1 is at the top left."
            panels.append(charts.heatmaps(title, cells, ramp, description, columns=2, note="linear CKA", x_label="layer"))
    return panels


def writes() -> list[str]:
    series = per_model(clip_stats, "write_share")
    return family_panels(series, Scale(-0.1, 1, [0, 0.25, 0.5, 0.75, 1]), "share of the final stream written by the layer",
                         "The share of the stream after the last layer that each layer wrote", show_output=False)


def reach() -> list[str]:
    series = per_model(poke_stats, "reach")
    return family_panels(series, Scale(0, 30, [0, 10, 20, 30], digits=0), "mean distance of the change, in tokens",
                         "How far from a perturbed patch the stream changes, weighted by the squared change", show_output=False)


def far() -> list[str]:
    series = per_model(poke_stats, "far_median")
    return family_panels(series, Scale(0.0003, 0.15, [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], percent=True, log=True),
                         "median far change, share of the spread",
                         "How much a typical token more than eight tokens from a replaced patch changes (the median), relative to the spread of the tokens",
                         show_output=False)


def far_rms() -> list[str]:
    series = per_model(poke_stats, "far_rms")
    return family_panels(series, Scale(0.001, 1, [0.001, 0.01, 0.1, 1], percent=True, log=True), "RMS change of far tokens, share of the spread",
                         "The RMS change of the tokens more than eight tokens from a replaced patch, relative to the spread of the tokens",
                         show_output=False)


def far_jump() -> list[str]:
    series = per_model(poke_stats, lambda d: [max(v, 0.01) for v in d["far_jump"]])
    return family_panels(series, Scale(0.01, 100, [0.01, 0.1, 1, 10, 100], digits=0, log=True), "far tokens moving more than the spread",
                         "How many tokens more than eight tokens from a replaced patch change by more than the spread of the tokens",
                         show_output=False)


def far_share() -> list[str]:
    series = per_model(poke_stats, "far")
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1], percent=True), "share of the change over 8 tokens away",
                         "The share of the squared change of the stream that lies more than eight tokens from the replaced patch",
                         show_output=False)


def moved() -> list[str]:
    series = per_model(poke_stats, "moved")
    return family_panels(series, Scale(0, 1, [0, 0.25, 0.5, 0.75, 1], percent=True), "share of the other tokens that move",
                         "The share of the other tokens that change by more than 5% of the spread when one patch is replaced",
                         show_output=False)


# The figures of the post, in its order.
FIGURES = {
    "smoothness": smoothness,
    "position-images": position_images,
    "outliers": outliers,
    "far": far,
    "far-jump": far_jump,
    "writes": writes,
    "structure": structure,
    "agreement": agreement,
    "semantic": semantic,
    "depth": depth,
    "correspondence": correspondence,
    "best": best,
    "detail": detail,
}
# Drawn only when asked for by name: views that were looked at and did not make it into the post.
EXTRA = {
    "position": position,
    "position-noise": position_noise,
    "same-place": same_place,
    "norms": norms,
    "rank": rank,
    "radial": radial,
    "to-last": to_last,
    "reach": reach,
    "far-rms": far_rms,
    "far-share": far_share,
    "moved": moved,
    "color": color,
    "agreement-knn": lambda: agreement("knn"),
    "agreement-curves": agreement_curves,
    "agreement-curves-knn": lambda: agreement_curves("knn"),
}


def preview(folder, written: dict[str, list[str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    css = charts.STYLESHEET.read_text().replace(".blog-body ", "")
    body = []
    for name, files in written.items():
        panels = "".join(f'<div class="chart-panel">{(PUBLIC / f).read_text()}</div>' for f in files)
        body.append(f'<h2>{name}</h2><figure class="chart-figure" data-panels="{len(files)}"><div class="chart-wall">{panels}</div></figure>')
    page = (
        "<!doctype html><meta charset='utf-8'><style>body{background:#101715;color:#f1f0e8;font-family:system-ui;"
        "margin:24px;container-type:inline-size}h2{font:500 14px system-ui;color:#92a195}"
        f".chart-figure{{width:auto!important;margin:12px 0 36px!important}}{css}</style>" + "".join(body)
    )
    (folder / "index.html").write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*")
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in args.figures or list(FIGURES):
        panels = {**FIGURES, **EXTRA}[name]()
        if not panels:
            continue
        written[name] = []
        for index, svg in enumerate(panels):
            (PUBLIC / f"{name}-{index + 1}.svg").write_text(svg)
            written[name].append(f"{name}-{index + 1}.svg")
    print({name: len(files) for name, files in written.items()})
    if args.preview:
        from pathlib import Path

        preview(Path(args.preview), written)


if __name__ == "__main__":
    main()
