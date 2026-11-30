"""A control for the semantic probe: is a score limited by the solver or by the penalty?

    python -m vfm.probes.check_fit MODEL [MODEL ...]

vfm.probes.fit stops L-BFGS after 200 iterations and takes the L2 weight from
two values, chosen on the last fifth of the training images. The fits reach
that limit, and every concatenation of blocks takes the larger of the two
weights. The post says that concatenating four blocks lowers the semantic
score of some encoders, so the question is whether a longer fit or a
stronger penalty would undo that.

For the last block, the last four blocks and the four spaced blocks of a
model, this fits the probe on all training tokens with four L2 weights (two
of them beyond those of vfm.probes.fit), and scores it on the validation tokens
after 200 iterations and again after going on to 1,000. The validation scores
of a whole grid are an upper bound on what choosing from it could give. It
also records the norm of the gradient where the solver stopped.

The tokens are banked again, and ``probes/check/<model>.fit.json`` gets the
scores.

For DINOv3, going on to 1,000 iterations moved no score by more than 0.002,
and the weight vfm.probes.fit had chosen, 1e-3, was the best of the four for
all three recipes (0.516, 0.508 and 0.498 mIoU).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import torch
import torch.nn.functional as F

from vfm.probes import fit as P
from vfm.common import PROBES

L2S = (1e-4, 1e-3, 1e-2, 1e-1)
ITERATIONS = (200, 1000)


def gradient_norm(parts: list[torch.Tensor], labels: torch.Tensor, l2: float, weight: torch.Tensor, bias: torch.Tensor) -> float:
    """Norm of the gradient of the objective that softmax_fit minimizes, at (weight, bias)."""
    weight, bias = weight.clone().requires_grad_(True), bias.clone().requires_grad_(True)
    count = int((labels != P.IGNORE).sum())
    for at, end, z in P.chunks(parts):
        (F.cross_entropy(z @ weight + bias, labels[at:end], reduction="sum", ignore_index=P.IGNORE) / count).backward()
    (0.5 * l2 * weight.pow(2).sum()).backward()
    return float(torch.sqrt(weight.grad.pow(2).sum() + bias.grad.pow(2).sum()))


def run(key: str) -> None:
    folder = PROBES / "bank" / key
    out = PROBES / "check"
    out.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, "-m", "vfm.probes.bank", key, "--only", "ade", "noise", "nyu"], check=True)
        probes = P.Probes(key)
        depth = probes.depth
        stored = json.loads((PROBES / "results" / f"{key}.json").read_text())
        recipes = {"last": [depth - 1], "last4": list(range(depth - 4, depth)), "taps4": P.taps(depth)}
        result = {"key": key, "l2": list(L2S), "iterations": list(ITERATIONS), "recipes": {}}
        for name, blocks in recipes.items():
            train = probes.blocks(probes.ade_train, probes.ade_train, blocks)
            val = probes.blocks(probes.ade_val, probes.ade_train, blocks)
            was = stored["miou"][-1] if name == "last" else stored["combos"][name]["miou"]
            rows = []
            for l2 in L2S:
                start, done, row = None, 0, {"l2": l2, "miou": [], "evaluations": [], "gradient": []}
                for target in ITERATIONS:
                    weight, bias = P.softmax_fit(train, probes.y_train, l2, iterations=target - done, start=start)
                    scores, _ = P.segmentation_scores(P.softmax_logits(val, weight, bias).argmax(1), probes.y_val)
                    row["miou"].append(round(scores["miou"], 5))
                    row["evaluations"].append(P.softmax_fit.evaluations)
                    row["gradient"].append(gradient_norm(train, probes.y_train, l2, weight, bias))
                    start, done = (weight, bias), target
                rows.append(row)
                print(f"[{key}] {name} (blocks {[b + 1 for b in blocks]}), L2 {l2:g}: " + "; ".join(
                    f"{it} iterations mIoU {m:.3f} ({e} evaluations, gradient {g:.1e})"
                    for it, m, e, g in zip(ITERATIONS, row["miou"], row["evaluations"], row["gradient"])) + f" | vfm.probes.fit: {was:.3f}", flush=True)
            result["recipes"][name] = {"blocks": [b + 1 for b in blocks], "stored_miou": was, "fits": rows}
            del train, val
            torch.cuda.empty_cache()
        (out / f"{key}.fit.json").write_text(json.dumps(result) + "\n")
    finally:
        for path in folder.glob("*.npy"):
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    for key in args.models:
        run(key)


if __name__ == "__main__":
    main()
