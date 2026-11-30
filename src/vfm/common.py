"""Shared paths and settings.

Everything heavy (model weights, cloned model code, clips, datasets, extracted
features, probes) lives in a working directory, ``lab/`` in the checkout by
default; set ``VFM_LAB`` to put it elsewhere. The figures of the posts are
written to ``out/<post>/`` (``VFM_OUT`` moves it).
"""

from __future__ import annotations

import os
from pathlib import Path

# Let the CUDA allocator grow its segments instead of fragmenting them: without it the stream after every
# block of Hy4 (a ViT-g) does not fit on an 8 GB GPU. Read at the first CUDA allocation, so set here.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ASSETS =Path(__file__).resolve().parent / "assets"  # the font of the video labels, the chart stylesheet
REPO = Path(__file__).resolve().parents[2]  # the checkout, for an editable install
if not (REPO / "pyproject.toml").exists():
    REPO = Path.cwd()
LAB = Path(os.environ.get("VFM_LAB", REPO / "lab")).resolve()
OUT = Path(os.environ.get("VFM_OUT", REPO / "out")).resolve()

WEIGHTS = LAB / "weights"  # partial checkpoints and non-Hub downloads
REPOS = LAB / "repos"  # third-party code that is not on PyPI
CLIPS = LAB / "clips"  # <clip>/frames/00000.png ...
FEATURES = LAB / "features"  # <clip>/<grid>/<model>.npy + .json
RENDERS = LAB / "renders"  # intermediate PCA frames and videos
DATASETS = LAB / "datasets"  # public datasets for the layer-wise probes, as downloaded
PROBES = LAB / "probes"  # those datasets prepared, token features per layer, fitted probes

# Every encoder is fed an input sized so that it produces the same number of
# patch tokens: GRID_W x GRID_H. A 16-pixel-patch model therefore sees
# 1024x576, a 14-pixel-patch model 896x504, and so on. Both sides are even
# because MiMo's vision tower orders its tokens in 2x2 blocks.
GRID_W, GRID_H = 64, 36

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)


def hf_token() -> str | None:
    """The locally stored Hugging Face token, if there is one."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path.home() / ".cache" / "huggingface" / "token"
    return path.read_text().strip() if path.exists() else None


def spair_keys(result: dict | None) -> dict | None:
    """A probe result with its correspondence scores under the keys the rest of the code reads.

    The keys are "pck_centred" and "pck_output_centred". A result file that spells them "pck_centered"
    and "pck_output_centered" gets copies under the usual names; the file itself is not changed."""
    scores = (result or {}).get("spair")
    if scores:
        for new, old in (("pck_centered", "pck_centred"), ("pck_output_centered", "pck_output_centred")):
            if new in scores:
                scores.setdefault(old, scores[new])
    return result
