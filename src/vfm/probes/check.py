"""A control for the probes: does the conditioning of a block's features decide its score?

    python -m vfm.probes.check MODEL [MODEL ...]

vfm.probes.fit standardizes every channel and penalizes large weights. Where a
few tokens have a norm far above the rest (SigLIP 2: 190 times the median
after block 10), they set the scale of the channels they load on, the other
tokens are squeezed into a small part of the standardized range, and the
penalty then weighs more for them. A block with such tokens could score
lower for that reason alone, and these are the encoders whose best block is
inside the network.

This repeats the semantic and the depth probe on whitened features: the
standardized channels are rotated onto their principal axes and every axis is
scaled to unit variance (axes with less than a millionth of the mean variance
are left as they are, since they hold only the rounding of the stored
features). A probe on whitened features does not care how the variance was
spread over directions or tokens. It is run on every third block and the
last, with one more value of the penalty than vfm.probes.fit tries.

For each model the tokens are banked again (without the correspondence set), and
``probes/check/<model>.json`` gets the scores of both versions per block.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np
import torch

from vfm.probes import fit as P
from vfm.common import PROBES

FLOOR = 1e-6  # relative to the mean variance of the standardized channels, which is 1
L2S = (1e-4, 1e-3, 1e-2)


def whitener(z: torch.Tensor) -> torch.Tensor:
    """(C, C) matrix that turns standardized training tokens into whitened ones."""
    covariance = torch.zeros(z.shape[1], z.shape[1], dtype=torch.float64, device=z.device)
    mean = torch.zeros(z.shape[1], dtype=torch.float64, device=z.device)
    for _, _, chunk in P.chunks([z]):
        covariance += (chunk.T @ chunk).double()
        mean += chunk.sum(0).double()
    mean /= len(z)
    values, vectors = torch.linalg.eigh(covariance / len(z) - torch.outer(mean, mean))
    scale = torch.where(values > FLOOR, values.clamp_min(FLOOR).rsqrt(), torch.ones_like(values))
    return (vectors * scale).float()


def apply(z: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return torch.cat([(chunk @ matrix).half() for _, _, chunk in P.chunks([z])])


def run(key: str) -> None:
    folder = PROBES / "bank" / key
    out = PROBES / "check"
    out.mkdir(parents=True, exist_ok=True)
    P.L2S = L2S
    try:
        subprocess.run([sys.executable, "-m", "vfm.probes.bank", key, "--only", "ade", "noise", "nyu"], check=True)
        probes = P.Probes(key)
        depth = probes.depth
        standard = json.loads((PROBES / "results" / f"{key}.json").read_text())
        blocks = sorted({*range(2, depth, 3), depth - 1})
        result = {"key": key, "blocks": [b + 1 for b in blocks], "standard": {"miou": [], "depth_rmse": []},
                  "whitened": {"miou": [], "depth_rmse": []}, "directions_scaled_up": []}
        for block in blocks:
            train = probes.z(probes.ade_train, probes.ade_train, block)
            matrix = whitener(train)
            result["directions_scaled_up"].append(int((matrix.norm(dim=0) > 1.5).sum()))  # axes with less than 0.44 of the mean variance
            train = apply(train, matrix)
            weight, bias, _ = P.softmax_select([train], probes.y_train, probes.held_ade)
            del train
            val = apply(probes.z(probes.ade_val, probes.ade_train, block), matrix)
            scores, _ = P.segmentation_scores(P.softmax_logits([val], weight, bias).argmax(1), probes.y_val)
            del val, matrix
            torch.cuda.empty_cache()
            train = probes.z(probes.nyu_train, probes.nyu_train, block)
            matrix = whitener(train)
            train = apply(train, matrix)
            w, b, _, _ = P.ridge_fit([train], probes.log_train, probes.held_nyu)
            del train
            test = apply(probes.z(probes.nyu_test, probes.nyu_train, block), matrix)
            found = P.depth_scores(P.predict([test], w, b).squeeze(1), probes.log_test.double())
            del test, matrix
            torch.cuda.empty_cache()
            result["whitened"]["miou"].append(round(scores["miou"], 5))
            result["whitened"]["depth_rmse"].append(round(found["depth_rmse"], 5))
            result["standard"]["miou"].append(standard["miou"][block])
            result["standard"]["depth_rmse"].append(standard["depth_rmse"][block])
            print(f"[{key}] block {block + 1}/{depth}: mIoU {standard['miou'][block]:.3f} -> {scores['miou']:.3f} whitened; "
                  f"depth RMSE {standard['depth_rmse'][block]:.3f} -> {found['depth_rmse']:.3f}", flush=True)
        (out / f"{key}.json").write_text(json.dumps(result) + "\n")
        w_m, s_m = np.array(result["whitened"]["miou"]), np.array(result["standard"]["miou"])
        print(f"[{key}] best block for mIoU: {result['blocks'][int(s_m.argmax())]} standard, {result['blocks'][int(w_m.argmax())]} whitened", flush=True)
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
