"""Small SVG charts for the blog, one panel per file.

A figure of the post is a row of panels. Each panel is an SVG 300 units wide,
drawn at about that many CSS pixels, so its text keeps one size on a desktop
(four panels to a row) and on a phone (one). The blog places the files in
the page as inline SVG and styles them with ``assets/charts.css``; the
stylesheet is also copied into each file so that it can be opened alone.

Color follows the model, never its rank: a model has one of six hues, fixed
by its place in its panel, in every chart. The six are the first slots of a
categorical palette checked for color-vision deficiency against the page
color. Text is never set in a series color; a line key beside it is.

A panel carries the numbers it shows as data attributes, which a script on
the blog turns into a read-out under the pointer.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from html import escape

import numpy as np
from PIL import Image

from vfm.common import ASSETS

WIDTH = 300
SWARM_HEIGHT = 30.0  # at most, from the highest to the lowest dot of a row
STYLESHEET = ASSETS / "charts.css"
HUES = ["#6f8177", "#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"]  # slot 0 is "no identity"

# The panels every per-model chart is split into, and so each model's color.
PANELS: list[tuple[str, list[str]]] = [
    ("Self-supervised, images", ["dinov2", "dinov3", "franca", "lingbot"]),
    ("Image–text", ["clip", "siglip2", "aimv2", "pe-core", "pe-spatial", "tipsv2"]),
    ("Pixels, video, labels, masks", ["mae", "vjepa2", "vjepa21", "deit3", "sam3"]),
    ("Distillation and language models", ["cradio", "dune", "mimo-patches", "inkling2-patches", "hy4-patches"]),
]
NAMES = {
    "dinov2": "DINOv2", "dinov3": "DINOv3", "franca": "Franca", "lingbot": "LingBot-Vision",
    "clip": "CLIP", "siglip2": "SigLIP 2", "aimv2": "AIMv2", "pe-core": "PE-Core", "pe-spatial": "PE-Spatial",
    "tipsv2": "TIPSv2", "mae": "MAE", "vjepa2": "V-JEPA 2", "vjepa21": "V-JEPA 2.1",
    "deit3": "DeiT III", "sam3": "SAM 3", "cradio": "C-RADIOv4", "dune": "DUNE", "mimo-patches": "MiMo-V2.5",
    "inkling2-patches": "Inkling 2 Small", "hy4-patches": "Hy4",
}  # fmt: skip
SLOT = {key: index + 1 for _, keys in PANELS for index, key in enumerate(keys)}
ORDER = [key for _, keys in PANELS for key in keys]


def number(value: float, digits: int = 2) -> str:
    """A coordinate, short."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


@dataclass
class Series:
    name: str
    slot: int
    values: list[float]  # one per block
    output: float | None = None  # the value after the final norm, drawn to the right of the last block
    key: str = ""
    at: list[int] | None = None  # where only some of the blocks were measured: which ones (from 0), the last one included


@dataclass
class Scale:
    low: float
    high: float
    ticks: list[float]
    digits: int = 2
    percent: bool = False
    log: bool = False  # a logarithmic axis; low, high and ticks are still given as plain values

    def label(self, value: float) -> str:
        if self.percent:
            return f"{value * 100:g}%" if self.log else f"{value * 100:.0f}%"
        if self.log and value >= 1000:
            return f"{value / 1000:g}k"
        if self.log:
            return f"{value:g}"
        text = f"{value:.{self.digits}f}"
        return text.replace("-", "−")

    def place(self, value: float) -> float:
        """Where a value sits between the ends of the axis, 0 to 1."""
        value = min(max(value, self.low), self.high)
        if self.log:
            return (np.log(value) - np.log(self.low)) / (np.log(self.high) - np.log(self.low))
        return (value - self.low) / (self.high - self.low)


@dataclass
class Panel:
    """Collects SVG markup; `height` grows as rows are added."""

    title: str
    description: str
    parts: list[str] = field(default_factory=list)
    attributes: dict[str, str] = field(default_factory=dict)
    height: float = 0.0

    def text(self, x: float, y: float, content: str, cls: str, anchor: str = "start") -> None:
        extra = "" if anchor == "start" else f' text-anchor="{anchor}"'
        self.parts.append(f'<text class="{cls}" x="{number(x)}" y="{number(y)}"{extra}>{escape(content)}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, cls: str) -> None:
        self.parts.append(f'<line class="{cls}" x1="{number(x1)}" y1="{number(y1)}" x2="{number(x2)}" y2="{number(y2)}"/>')

    def svg(self) -> str:
        style = STYLESHEET.read_text()
        # Only the rules of the drawing itself travel with the file.
        style = style.split("/* The figure:")[0].strip()
        attributes = "".join(f' {name}="{escape(value)}"' for name, value in self.attributes.items())
        height = number(self.height, 1)
        return (
            f'<svg class="ch" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
            f'height="{height}" role="img"{attributes}>\n<style>{style}</style>\n'
            f"<title>{escape(self.title)}</title>\n<desc>{escape(self.description)}</desc>\n"
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def _legend(panel: Panel, entries: list[tuple[str, int]], top: float, columns: int = 2, rows: int = 0) -> float:
    """Line keys and names in rows. Returns the y below the legend.

    `rows` reserves that many rows, so that panels with fewer entries line up
    with their neighbors."""
    column_width = (WIDTH - 28) / columns
    for index, (name, slot) in enumerate(entries):
        x = 14 + (index % columns) * column_width
        y = top + (index // columns) * 15
        panel.parts.append(f'<line class="ch-key ch-s{slot}" x1="{number(x)}" y1="{number(y - 3.5)}" x2="{number(x + 12)}" y2="{number(y - 3.5)}"/>')
        panel.text(x + 17, y, name, "ch-legend")
    return top + max(rows, -(-len(entries) // columns)) * 15


def lines(title: str, series: list[Series], scale: Scale, description: str, y_label: str,
          x_label: str = "block ÷ depth", marks: dict[str, list[int]] | None = None, plot_height: float = 168,
          show_output: bool = True, legend_rows: int = 0, unit: str = "block",
          ends: tuple[str, str] | None = None) -> str:
    """One value per block for a few models, against the block's place in the network.

    The x axis is the block number over the number of blocks, so models of
    different depth share it. A model's value after its final normalization
    is an open dot just right of its last block.
    """
    panel = Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    top = _legend(panel, [(s.name, s.slot) for s in series], 41, rows=legend_rows) + 22
    panel.text(14, top - 10, y_label, "ch-axis")
    left, right = 40.0, WIDTH - (30.0 if show_output else 14.0)
    bottom = top + plot_height
    out_x = right + 14

    def x_of(share: float) -> float:
        return left + share * (right - left)

    def y_of(value: float) -> float:
        return bottom - scale.place(value) * plot_height

    for tick in scale.ticks:
        panel.line(left, y_of(tick), right, y_of(tick), "ch-base" if tick == 0 else "ch-grid")
        panel.text(left - 6, y_of(tick) + 3.2, scale.label(tick), "ch-tick", "end")
    if scale.log or 0 not in scale.ticks:
        panel.line(left, bottom, right, bottom, "ch-base")
    for share, label in ((0.0, "0"), (0.25, "¼"), (0.5, "½"), (0.75, "¾"), (1.0, "1")):
        panel.line(x_of(share), bottom, x_of(share), bottom + 3.5, "ch-base")
        panel.text(x_of(share), bottom + 14, label, "ch-tick", "middle")
    panel.text(left, bottom + 29, x_label, "ch-axis")
    if show_output and any(s.output is not None for s in series):
        panel.text(out_x, bottom + 14, "out", "ch-tick", "middle")

    for s in series:
        at = s.at or list(range(len(s.values)))
        depth = at[-1] + 1
        points = [(x_of((i + 1) / depth), y_of(v)) for i, v in zip(at, s.values)]
        path = "M" + "L".join(f"{number(x, 1)},{number(y, 1)}" for x, y in points)
        last_x, last_y = points[-1]
        # on hover, a block that was not measured shows the nearest one that was
        data = ",".join(number(s.values[min(range(len(at)), key=lambda j: abs(at[j] - i))], 4) for i in range(depth))
        output = "" if s.output is None else f' data-out="{number(s.output, 4)}"'
        group = [f'<g class="ch-series" tabindex="0" data-name="{escape(s.name)}" data-slot="{s.slot}" data-y="{data}"{output}>']
        first, last = ends or (f"after {unit} 1", f"after {unit} {depth}")  # `ends` where the first point is not a layer
        summary = f"{s.name}: {scale.label(s.values[0])} {first}, {scale.label(s.values[-1])} {last}"
        if s.output is not None:
            summary += f", {scale.label(s.output)} at the output"
        group.append(f"<title>{escape(summary)}</title>")
        group.append(f'<path class="ch-hit" d="{path}"/>')
        group.append(f'<path class="ch-line ch-s{s.slot}" d="{path}"/>')
        for block in (marks or {}).get(s.key, []):
            x, y = points[block - 1]
            group.append(f'<circle class="ch-dot ch-f{s.slot}" cx="{number(x, 1)}" cy="{number(y, 1)}" r="3"/>')
        if s.output is not None and show_output:
            y = y_of(s.output)
            group.append(f'<line class="ch-mark ch-s{s.slot}" x1="{number(last_x, 1)}" y1="{number(last_y, 1)}" x2="{number(out_x)}" y2="{number(y, 1)}" opacity="0.55"/>')
            group.append(f'<circle class="ch-open ch-s{s.slot}" cx="{number(out_x)}" cy="{number(y, 1)}" r="3.4"/>')
        group.append(f'<circle class="ch-dot ch-f{s.slot}" cx="{number(last_x, 1)}" cy="{number(last_y, 1)}" r="4"/>')
        group.append("</g>")
        panel.parts.append("".join(group))
    panel.parts.append(f'<line class="ch-cross" x1="0" y1="{number(top)}" x2="0" y2="{number(bottom)}" visibility="hidden"/>')
    panel.height = bottom + 40
    panel.attributes.update({
        "data-kind": "lines", "data-plot": f"{number(left)} {number(top)} {number(right)} {number(bottom)}",
        "data-digits": str(scale.digits), "data-percent": "1" if scale.percent else "0", "data-label": y_label,
    })
    return panel.svg()


def ramp_image(matrix: np.ndarray, ramp: np.ndarray, low: float = 0.0, high: float = 1.0) -> str:
    """A matrix as a PNG data URI, one pixel per cell."""
    index = np.clip((matrix - low) / (high - low), 0, 1) * (len(ramp) - 1)
    image = Image.fromarray(ramp[(index + 0.5).astype(int)].astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def heatmaps(title: str, cells: list[tuple[str, np.ndarray]], ramp: np.ndarray, description: str,
             columns: int = 2, low: float = 0.0, high: float = 1.0, x_label: str = "block", note: str = "",
             corner_labels: bool = True) -> str:
    """Square matrices side by side, each with its name; block 1 is at the top left."""
    panel = Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    gap = 14.0
    size = (WIDTH - 28 - (columns - 1) * gap) / columns
    top = 34.0
    for index, (name, matrix) in enumerate(cells):
        col, row = index % columns, index // columns
        x, y = 14 + col * (size + gap), top + row * (size + 34)
        panel.text(x, y + 9, name, "ch-legend")
        rows, cols = matrix.shape
        data = ";".join(",".join(number(v, 2) for v in line) for line in matrix)
        panel.parts.append(
            f'<image class="ch-heat" x="{number(x)}" y="{number(y + 14)}" width="{number(size)}" height="{number(size)}" '
            f'preserveAspectRatio="none" href="{ramp_image(matrix, ramp, low, high)}" data-name="{escape(name)}" '
            f'data-rows="{rows}" data-cols="{cols}" data-values="{data}"><title>{escape(name)}</title></image>'
        )
        if corner_labels:
            panel.text(x, y + size + 24, "1", "ch-tick")
            panel.text(x + size, y + size + 24, str(cols), "ch-tick", "end")
    rows_used = -(-len(cells) // columns)
    bottom = top + rows_used * (size + 34)
    # The scale.
    bar_w, bar_h = 90.0, 6.0
    panel.text(14, bottom + 12, number(low, 1), "ch-tick")
    panel.parts.append(
        f'<image x="26" y="{number(bottom + 5.5)}" width="{bar_w}" height="{bar_h}" preserveAspectRatio="none" '
        f'href="{ramp_image(np.linspace(0, 1, 90)[None], ramp)}"/>'
    )
    panel.text(26 + bar_w + 5, bottom + 12, number(high, 1), "ch-tick")
    if note:
        panel.text(26 + bar_w + 24, bottom + 12, note, "ch-axis")
    panel.height = bottom + 24
    panel.attributes.update({"data-kind": "heat", "data-label": x_label})
    return panel.svg()


def matrix(title: str, names: list[str], values: np.ndarray, ramp: np.ndarray, description: str,
           low: float = 0.0, high: float = 1.0, note: str = "", groups: list[int] | None = None) -> str:
    """One square matrix with a name on every row; the columns are in the same order.

    `groups` gives the sizes of consecutive groups of rows, which are set
    apart by a hairline in the page color.
    """
    panel = Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    label_width = 86.0
    size = WIDTH - 28 - label_width
    left, top = 14 + label_width, 34.0
    step = size / len(names)
    data = ";".join(",".join(number(v, 2) for v in line) for line in values)
    listed = "|".join(names)
    panel.parts.append(
        f'<image class="ch-heat" x="{number(left)}" y="{number(top)}" width="{number(size)}" height="{number(size)}" '
        f'preserveAspectRatio="none" href="{ramp_image(values, ramp, low, high)}" data-name="{escape(title)}" '
        f'data-row-names="{escape(listed)}" data-col-names="{escape(listed)}" data-values="{data}"/>'
    )
    for index, name in enumerate(names):
        panel.text(left - 6, top + (index + 0.5) * step + 3.2, name, "ch-tick", "end")
    edge = 0
    for count in (groups or [])[:-1]:
        edge += count
        at = edge * step
        panel.parts.append(f'<line x1="{number(left)}" y1="{number(top + at)}" x2="{number(left + size)}" y2="{number(top + at)}" stroke="#141c19" stroke-width="1.5"/>')
        panel.parts.append(f'<line x1="{number(left + at)}" y1="{number(top)}" x2="{number(left + at)}" y2="{number(top + size)}" stroke="#141c19" stroke-width="1.5"/>')
    bottom = top + size
    bar_w = 90.0
    panel.text(left, bottom + 16, number(low, 1), "ch-tick")
    panel.parts.append(
        f'<image x="{number(left + 12)}" y="{number(bottom + 9.5)}" width="{bar_w}" height="6" preserveAspectRatio="none" '
        f'href="{ramp_image(np.linspace(0, 1, 90)[None], ramp)}"/>'
    )
    panel.text(left + 12 + bar_w + 5, bottom + 16, number(high, 1), "ch-tick")
    if note:
        panel.text(left + 12 + bar_w + 24, bottom + 16, note, "ch-axis")
    panel.height = bottom + 28
    panel.attributes.update({"data-kind": "heat"})
    return panel.svg()


def _aside(xs: list[float], gap: float) -> list[float]:
    """How far each dot of a row steps off its line so that no two centers are closer than `gap`.

    The dot that can stay closest to the line is placed first, which keeps the row low; then every group of dots
    that touch is centered on the line.
    """
    offsets: dict[int, float] = {}
    while len(offsets) < len(xs):
        best: dict[int, float] = {}
        for i in (i for i in range(len(xs)) if i not in offsets):
            near = [j for j in offsets if abs(xs[i] - xs[j]) < gap]
            steps = [0.0] + [offsets[j] + sign * (gap ** 2 - (xs[i] - xs[j]) ** 2) ** 0.5 for j in near for sign in (-1, 1)]
            best[i] = min((s for s in steps if all((xs[i] - xs[j]) ** 2 + (s - offsets[j]) ** 2 >= gap ** 2 - 1e-6 for j in near)), key=abs)
        i = min(best, key=lambda i: (abs(best[i]), xs[i]))
        offsets[i] = best[i]
    order = sorted(offsets, key=lambda i: xs[i])
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or xs[order[end]] - xs[order[end - 1]] >= gap:
            group = [offsets[i] for i in order[start:end]]
            offsets.update({i: offsets[i] - (max(group) + min(group)) / 2 for i in order[start:end]})
            start = end
    return [offsets[i] for i in range(len(xs))]


def dots(title: str, rows: list[tuple[str, list[tuple[int, float, float, float, str]]]], legend: list[tuple[str, int]],
         description: str, low: float = 0.0, high: float = 1.0, ticks: list[tuple[float, str]] | None = None,
         x_label: str = "block ÷ depth", label_width: float = 92.0, legend_columns: int = 2,
         legend_rows: int = 0, overlay: bool = False, radius: float = 3.6, swarm: bool = False) -> str:
    """A row per model and, inside it, a lane per quantity along one shared axis.

    rows: (name, [(slot, x, range_low, range_high, tooltip), ...]). Each
    quantity is a dot at x with a thin line over its range, and keeps its lane
    in every row, so dots that share a place stay apart. With `overlay` the
    dots of a row share one lane instead: a before and an after on one line,
    the range of the second drawn back to the first. With `swarm` the dots of a
    row sit on one line and step aside where they would cover each other, and a
    row is as high as that takes.
    """
    panel = Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    top = _legend(panel, legend, 41, legend_columns, legend_rows) + 12
    left, right = 14 + label_width, WIDTH - 18.0
    lanes = 1 if overlay else max(len(markers) for _, markers in rows)
    lane_gap = 5.0
    heights = [lanes * lane_gap + 10] * len(rows)
    ticks = ticks or [(0.0, "0"), (0.25, "¼"), (0.5, "½"), (0.75, "¾"), (1.0, "1")]

    def x_of(value: float) -> float:
        return left + (min(max(value, low), high) - low) / (high - low) * (right - left)

    if swarm:
        aside = []
        for _, markers in rows:
            gap, places = 2 * radius - 1.2, [x_of(marker[1]) for marker in markers]
            while True:
                steps = _aside(places, gap)
                if max(steps) - min(steps) <= SWARM_HEIGHT:
                    break
                gap *= 0.94  # a crowded row: let its dots cover each other in part
            aside.append(steps)
        heights = [max(15.0, 2 * (max(map(abs, steps)) + radius) + 4) for steps in aside]
    bottom = top + sum(heights)
    for value, label in ticks:
        panel.line(x_of(value), top - 4, x_of(value), bottom, "ch-base" if swarm and value == 0 else "ch-grid")
        panel.text(x_of(value), bottom + 13, label, "ch-tick", "middle")
    for index, (name, markers) in enumerate(rows):
        y = top + sum(heights[:index]) + heights[index] / 2
        panel.text(14, y + 3.5, name, "ch-legend")
        if index:
            panel.line(14, y - heights[index] / 2, right, y - heights[index] / 2, "ch-grid")
        for lane, (slot, value, range_low, range_high, tip) in enumerate(markers):
            lane_y = y + aside[index][lane] if swarm else y if overlay else y + (lane - (lanes - 1) / 2) * lane_gap
            group = [f'<g class="ch-series" tabindex="0"><title>{escape(tip)}</title>']
            if range_high > range_low:
                group.append(f'<line class="ch-key ch-s{slot}" x1="{number(x_of(range_low), 1)}" y1="{number(lane_y, 1)}" '
                             f'x2="{number(x_of(range_high), 1)}" y2="{number(lane_y, 1)}" opacity="0.45"/>')
            # The ring in the page's color takes one unit of the radius; in a swarm, where few dots touch, it is thinner.
            ring = ' style="stroke-width:0.6"' if swarm else ""
            group.append(f'<circle class="ch-dot ch-f{slot}" cx="{number(x_of(value), 1)}" cy="{number(lane_y, 1)}" '
                         f'r="{number(radius - 0.7 if swarm else radius, 1)}"{ring}/></g>')
            panel.parts.append("".join(group))
    panel.text(left, bottom + 28, x_label, "ch-axis")
    panel.height = bottom + 38
    panel.attributes.update({"data-kind": "dots"})
    return panel.svg()


def bars(title: str, groups: list[tuple[str, list[tuple[int, float]]]], legend: list[tuple[str, int]], scale: Scale,
         description: str, x_label: str = "", plot_height: float = 150, legend_columns: int = 2) -> str:
    """Columns in groups: (group label, [(slot, value), ...])."""
    panel = Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    top = (_legend(panel, legend, 41, legend_columns) if legend else 30) + 12
    left, right = 40.0, WIDTH - 14.0
    bottom = top + plot_height

    def y_of(value: float) -> float:
        return bottom - scale.place(value) * plot_height

    for tick in scale.ticks:
        panel.line(left, y_of(tick), right, y_of(tick), "ch-base" if tick == scale.low else "ch-grid")
        panel.text(left - 6, y_of(tick) + 3.2, scale.label(tick), "ch-tick", "end")
    band = (right - left) / len(groups)
    for index, (label, values) in enumerate(groups):
        width = min(22.0, (band - 12) / len(values) - 2)
        start = left + index * band + (band - len(values) * (width + 2) + 2) / 2
        for position, (slot, value) in enumerate(values):
            x, y = start + position * (width + 2), y_of(value)
            height = bottom - y
            radius = min(4.0, height, width / 2)
            # Rounded at the data end, square at the baseline.
            path = (f"M{number(x)},{number(bottom)}V{number(y + radius)}Q{number(x)},{number(y)} {number(x + radius)},{number(y)}"
                    f"H{number(x + width - radius)}Q{number(x + width)},{number(y)} {number(x + width)},{number(y + radius)}V{number(bottom)}Z")
            panel.parts.append(f'<path class="ch-bar ch-f{slot}" d="{path}"><title>{escape(label)}: {scale.label(value)}</title></path>')
            panel.text(x + width / 2, y - 4, scale.label(value), "ch-value", "middle")
        panel.text(left + index * band + band / 2, bottom + 14, label, "ch-tick", "middle")
    if x_label:
        panel.text(left, bottom + 29, x_label, "ch-axis")
    panel.height = bottom + (40 if x_label else 24)
    panel.attributes.update({"data-kind": "bars"})
    return panel.svg()
