# What do vision foundation models see?

Code behind two blog posts:

- [What do vision foundation models see?](https://amurad.com/blog/what-vision-foundation-models-see/)
  The patch features of twenty vision encoders on one short clip, shown as PCA colors, with measurements of
  how noisy they are and how much position they encode.
- [What do vision foundation models see before the last layer?](https://amurad.com/blog/vision-foundation-models-layer-by-layer/)
  The patch tokens after every layer of twenty encoders: where smoothness, position and artifacts appear,
  what each layer is good for (linear probes for semantics, depth, correspondence and pixels), and what
  combining layers adds.

The encoders: DINOv2, DINOv3, Franca, LingBot-Vision, MAE, V-JEPA 2, V-JEPA 2.1, CLIP, SigLIP 2, AIMv2,
PE-Core, PE-Spatial, TIPSv2, DeiT III, SAM 3, CleanDIFT, C-RADIOv4, DUNE, and the vision towers of
MiMo-V2.5, Inkling 2 Small and Hy4. Most are ViT-L size (DUNE is a ViT-B, Hy4's tower a ViT-g), and every
one is run so that it gives the same 64×36 grid of patch tokens. Each post has twenty of them: CleanDIFT is
only in the first, Hy4 only in the second.

## What you need

- An NVIDIA GPU with a driver for CUDA 13 (the 580 series or later). Everything ran on one RTX 2070 SUPER
  with 8 GB and 16 GB of RAM, one model at a time. The code fits the largest encoder (Hy4, a ViT-g) on
  that card by itself ([docs/encoders.md](docs/encoders.md)).
- Python 3.12, `ffmpeg` and `ffprobe` (with libx264), `git`, `curl`, `unzip` and `tar`.
- Disk:
  - about 55 GB for weights (35 GB in the Hugging Face cache, 19 GB written by `fetch_weights`);
  - 27 GB of features for one clip with every encoder (0.6 GB per ViT-L);
  - the probe datasets, about 6 GB as downloaded and 9 GB more once prepared;
  - up to 70 GB while the second post's every-layer stream of a clip is on disk;
  - the probes' token banks, 30 GB for a ViT-L and 77 GB for Hy4, deleted after each fit.
- A Hugging Face account that has accepted the licenses of the two gated models (DINOv3, SAM 3), logged in
  with `hf auth login`. The other repositories are open.

No results are included: the figures and numbers come from running the code.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e . --no-deps
bash scripts/clone_repos.sh                 # official code of V-JEPA 2, Franca, LingBot-Vision, DUNE
python -m vfm.fetch_weights mimo inkling2 hy4 vjepa2 vjepa21 franca dune
```

`requirements.lock` is the environment the posts ran in (PyTorch 2.15 with CUDA 13.2, transformers 5.22.2,
timm 1.0.31, diffusers 0.43.0). For an older CUDA, install `torch==2.15.0` and `torchvision==0.29.2` from
the PyTorch index of your version, then the lock without its `torch`, `torchvision`, `triton`, `nvidia-*`
and `cuda-*` lines (not tested).

Weights from the Hugging Face Hub download on first use into the Hugging Face cache (`HF_HOME`). The
weights `fetch_weights` writes, the cloned code, clips, features and datasets go to `lab/` in the checkout
(set `VFM_LAB` to put them elsewhere). Figures go to `out/<post>/` (`VFM_OUT`).

## Quick start

```bash
python -m vfm.features.prepare_clip myclip path/to/video.mp4 --start 0 --frames 135
python -m vfm.features.extract myclip dinov3 siglip2     # features, one .npy per model
python -m vfm.features.pca myclip                        # one PCA per model over the whole clip
python -m vfm.render myclip --tiles clip-frames dinov3 siglip2 --cols 3 --out first
```

The video lands in `lab/renders/myclip/first.mp4`. `python -m vfm.layers.tap dinov3` checks that the
layer taps of an encoder reproduce its output and that its weights are trained.

## Reproducing the posts

- [docs/first-post.md](docs/first-post.md): the clip, features, PCA videos, similarity, the position
  readout, speed and memory, the tables and the training diagrams.
- [docs/second-post.md](docs/second-post.md): every layer on the clip, the linear probes on ADE20K,
  NYU Depth v2 and SPair-71k, the EoMT read-outs, charts, videos and every number the text quotes.
- [docs/encoders.md](docs/encoders.md): how each encoder is loaded, the ports of the three language-model
  vision towers, and how to add an encoder.

The clip of the posts is my own video and is not distributed. The code calls it `defence`, and the
scripts that draw the posts' figures, charts and tables use that name. To run the whole pipeline on your
own video, prepare it under that name and choose your own query point
([docs/first-post.md](docs/first-post.md), steps 1 and 4).

## Layout

```
src/vfm/
  common.py         paths (lab/, out/) and shared settings
  encoders.py       every encoder behind one interface: frames in, a (B, H, W, C) grid of patch tokens out
  ports/            standalone vision towers of MiMo-V2.5, Inkling 2 Small and Hy4
  fetch_weights.py  weights that are not a plain from_pretrained (HTTP range reads out of large checkpoints)
  render.py         PCA and similarity videos
  charts.py         SVG chart panels
  features/         first post: clip, extraction, PCA, similarity, position readout, benchmark, tables, figures
  layers/           second post: taps after every layer, statistics, the replaced-patch test, CKA, videos, charts, numbers
  probes/           second post: probe datasets, token banks, linear probes, controls
  eomt/             second post: EoMT's class and mask heads read after each of its last layers
diagrams/           the training diagrams of the first post (Node, no dependencies)
scripts/            clone the model code, download the probe datasets
```

## License

The code is under the Apache License 2.0. The weights, the cloned model code and the datasets have their
own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md); several are for research only.

If you use this code, please cite it with the metadata in [CITATION.cff](CITATION.cff).
