"""Print the measured numbers of the study as Markdown tables.

    python -m vfm.features.table

Reads the ``*.pca.json`` files written by vfm.features.pca, ``position.json`` written by
vfm.features.position and ``benchmark.json`` written by vfm.features.benchmark. The tables in the
blog post are pasted from here. The first is ordered by the similarity between
neighbouring tokens, and the second by how well position is read on noise.
Scores are printed as they are, also below zero: a negative R2 is a readout
that does worse than always answering the middle of the frame, which is not
the same as one that finds nothing.
"""

from __future__ import annotations

import json

from vfm import encoders
from vfm.common import FEATURES, GRID_H, GRID_W, LAB

GRID = f"{GRID_W}x{GRID_H}"
CLIPS = ["defence"]  # the clips of the post; with two, cells read "first / second"
# Listed apart: a second reading of an encoder that is already in the tables, or
# (siglip2-512) another checkpoint of one, run as a check and not shown in the post.
VARIANTS = [
    "vjepa2-video", "vjepa21-video", "franca-rasa", "siglip2-512", "sam3-neck", "mimo-patches", "inkling2-patches",
]


def signed(value: float) -> str:
    """Two decimals, with a typographic minus, and no sign on a rounded zero."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "\u2212")


def load(clip: str, key: str) -> dict | None:
    path = FEATURES / clip / GRID / f"{key}.pca.json"
    return json.loads(path.read_text()) if path.exists() else None


def read(name: str) -> dict:
    path = LAB / name
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    bench, position = read("benchmark.json"), read("position.json")
    stats = {key: [load(clip, key) for clip in CLIPS] for key in encoders.ENCODERS}
    stats = {key: value for key, value in stats.items() if all(value)}
    name = {key: encoders.ENCODERS[key].name for key in stats}

    def smoothness(key: str) -> float:
        return sum(s["neighbour_cosine"] for s in stats[key]) / len(CLIPS)

    def numbers(key: str) -> str:
        cells = [
            " / ".join(f"{s['neighbour_cosine']:.2f}" for s in stats[key]),
            " / ".join(f"{s['temporal_cosine']:.2f}" for s in stats[key]),
            " / ".join(f"{100 * s['top3_variance']:.0f}%" for s in stats[key]),
        ]
        b = bench.get(key)
        cells += [f"{b['ms_per_frame']:,.0f} ms" if b else "", f"{b['peak_gpu_gb']:.1f} GB" if b else ""]
        return f"| {name[key]} | " + " | ".join(cells) + " |"

    def place(key: str) -> str:
        p = position[key]
        noise = p.get("noise")
        names = ("mean", "neighbour_cosine", "same_place_cosine")
        cells = [signed(noise[n]) for n in names] if noise else ["", "", ""]
        return f"| {name[key]} | " + " | ".join(cells) + " |"

    def on_noise(key: str) -> float:
        return position[key].get("noise", {}).get("mean", float("-inf"))

    numbers_header = (
        "| Encoder | Similarity to the next token | Similarity two frames later | Variance in three components "
        "| Time per frame | GPU memory |\n| --- | ---: | ---: | ---: | ---: | ---: |"
    )
    place_header = (
        "| Encoder | Position read on noise "
        "| On noise: similarity to the next token | On noise: similarity to the same place in another frame |\n"
        "| --- | ---: | ---: | ---: |"
    )
    main_keys = [k for k in stats if k not in VARIANTS]
    variants = [k for k in VARIANTS if k in stats]

    print(numbers_header)
    for key in sorted(main_keys, key=smoothness, reverse=True):
        print(numbers(key))
    print(f"\nValues are given as {' / '.join(CLIPS)}.\n")

    print(place_header)
    placed = sorted((k for k in main_keys if k in position), key=on_noise, reverse=True)
    for key in placed:
        print(place(key))
    print()

    # What the ridge penalty is worth: the same score with a tenth and with ten times the penalty.
    print("| Encoder | Position read on noise, penalty x0.1 | x1 | x10 |")
    print("| --- | ---: | ---: | ---: |")
    for key in placed:
        sweep = position[key].get("noise", {}).get("by_penalty", {})
        print(f"| {name[key]} | " + " | ".join(signed(v) for v in sweep.values()) + " |")
    print()

    # With two clips: the readout of one scored on the other, centred by its own mean and unchanged.
    if any("across_mean" in position[k] for k in placed):
        print("| Encoder | Position read on the other clip | The same, with the readout applied unchanged |")
        print("| --- | ---: | ---: |")
        for key in placed:
            if "across_mean" in position[key]:
                print(f"| {name[key]} | {signed(position[key]['across_mean'])} | {signed(position[key]['strict_mean'])} |")
        print()

    print("Second readings and checks, not in the tables of the post:\n")
    print(numbers_header)
    for key in variants:
        print(numbers(key))
    print()
    print(place_header)
    for key in variants:
        if key in position:
            print(place(key))

    print("\n| Encoder | Parameters | Feature size | Input for 64x36 tokens | Effective rank | Outlier tokens |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key in stats:
        meta_path = FEATURES / CLIPS[0] / GRID / f"{key}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        print(
            f"| {name[key]} | {meta['params_millions']:.0f}M | {meta['channels']} | "
            f"{meta['input'][0]}x{meta['input'][1]} | "
            + " / ".join(f"{s['effective_rank']:.0f}" for s in stats[key])
            + " | "
            + " / ".join(f"{100 * s['outlier_share']:.2f}%" for s in stats[key])
            + " |"
        )


if __name__ == "__main__":
    main()
