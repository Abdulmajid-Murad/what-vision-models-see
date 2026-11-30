"""Bank the tokens of each encoder, fit its probes, and free the disk again.

    python -m vfm.probes.run [MODEL ...] [--keep]

The bank of one ViT-L is about 30 GB, so the models are handled one after
the other: vfm.probes.bank, then vfm.probes.fit, then the banked arrays are
deleted, whether the fit succeeded or not (``--keep`` leaves them). A model
whose results exist is skipped, and the run stops when the disk has less room
than a bank can take. Each step runs in a process of its own, so a failure
leaves the others alone.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time

from vfm.layers import tap as layers
from vfm.common import PROBES


MIN_FREE_GB = 80  # a ViT-L bank is about 30 GB; the largest, Hy4's (40 blocks, 1,536 channels), about 77 GB


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    for key in args.models or layers.POST_KEYS:
        if (PROBES / "results" / f"{key}.json").exists():
            print(f"[{key}] already probed", flush=True)
            continue
        started = time.time()
        folder = PROBES / "bank" / key
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free / 2**30
        if free < MIN_FREE_GB:
            print(f"[{key}] stopped: {free:.0f} GB free, a bank needs up to {MIN_FREE_GB} GB", flush=True)
            break
        try:
            if not (folder / "ade.train.npy").exists() or not (folder / "spair.json").exists():
                subprocess.run([sys.executable, "-m", "vfm.probes.bank", key], check=True)
            subprocess.run([sys.executable, "-m", "vfm.probes.fit", key], check=True)
            print(f"[{key}] done in {(time.time() - started) / 60:.1f} min", flush=True)
        except subprocess.CalledProcessError as error:
            print(f"[{key}] FAILED: {error}", flush=True)
        finally:
            # Also after a failure: banks left behind by failed fits soon fill the disk.
            if not args.keep:
                for path in folder.glob("*.npy"):
                    path.unlink()


if __name__ == "__main__":
    main()
