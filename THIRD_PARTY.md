# Third-party code, weights and data

The code in this repository is under the Apache License 2.0 (`LICENSE`). Some files are adapted from other
projects, and everything the code downloads comes with its own terms. Nothing below is redistributed here
except the files in the first table.

## Code and assets in this repository

| File | Origin | License |
| --- | --- | --- |
| `src/vfm/ports/mimo_vit.py` | Adapted from `modeling_mimo_v2.py` in [XiaomiMiMo/MiMo-V2.5](https://huggingface.co/XiaomiMiMo/MiMo-V2.5) (Copyright 2026 Xiaomi Corporation and The HuggingFace Inc. team) | Apache-2.0 |
| `src/vfm/ports/inkling2_vit.py` | Written from `Inkling2VisionModel` in [transformers](https://github.com/huggingface/transformers) 5.23 | Apache-2.0 |
| `src/vfm/ports/hy4_vit.py` | Written from `HYV4VLVisionModel` in transformers (main branch, commit `42efcfde46`) | Apache-2.0 |
| `src/vfm/assets/ibm-plex-mono-latin-500-normal.woff` | IBM Plex Mono, via [@fontsource/ibm-plex-mono](https://fontsource.org/fonts/ibm-plex-mono) | SIL Open Font License 1.1 (`src/vfm/assets/IBM-Plex-Mono-OFL.txt`) |

The three ports were checked against the reference implementations on the same inputs: MiMo-V2.5 and
Inkling 2 Small to a relative error below 1e-5, Hy4 exactly after every one of its 40 blocks
([docs/encoders.md](docs/encoders.md)).

## Model code cloned at run time

`scripts/clone_repos.sh` clones these into the lab folder at the commits in `third_party/repos.txt`. They
are imported from there, not copied.

| Repository | Used for | License |
| --- | --- | --- |
| [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | V-JEPA 2 and 2.1 | see the repository |
| [valeoai/Franca](https://github.com/valeoai/Franca) | Franca | see the repository |
| [robbyant/lingbot-vision](https://github.com/robbyant/lingbot-vision) | LingBot-Vision | see the repository |
| [naver/dune](https://github.com/naver/dune) | DUNE | see the repository |

## Weights

Downloaded on first use from the Hugging Face Hub, or by `python -m vfm.fetch_weights NAME`. The license
column is a pointer, not advice: read each license before using the weights for anything.

| Encoder | Where it comes from | License |
| --- | --- | --- |
| DINOv2 ViT-L/14 | `facebook/dinov2-with-registers-large` | Apache-2.0 |
| DINOv3 ViT-L/16 | `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated: accept the license on the Hub) | DINOv3 License |
| Franca ViT-L/14 | `fetch_weights franca` (GitHub release v1.1.0, with its RASA head) | research only |
| LingBot-Vision ViT-L/16 | `robbyant/lingbot-vision-vit-large` | Apache-2.0 |
| MAE ViT-L/16 | `timm/vit_large_patch16_224.mae` | CC BY-NC 4.0 |
| CleanDIFT on SD 2.1 | `CompVis/cleandift` and `sd2-community/stable-diffusion-2-1` | MIT, OpenRAIL++-M |
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14-336` | MIT |
| SigLIP 2 So400m/16 | `google/siglip2-so400m-patch16-naflex` (and `-512`, a control) | Apache-2.0 |
| AIMv2 ViT-L/14 | `apple/aimv2-large-patch14-native` | Apple, research only |
| PE-Core ViT-L/14 | `timm/vit_pe_core_large_patch14_336.fb` | Apache-2.0 |
| PE-Spatial ViT-L/14 | `timm/vit_pe_spatial_large_patch14_448.fb` | Apache-2.0 |
| TIPSv2 ViT-L/14 | `google/tipsv2-l14` | Apache-2.0 |
| DeiT III ViT-L/16 | `timm/deit3_large_patch16_384.fb_in22k_ft_in1k` | Apache-2.0 |
| SAM 3 image encoder | `facebook/sam3` (gated; the whole checkpoint is downloaded, only the `detector_model.vision_encoder.*` tensors are loaded) | SAM License |
| C-RADIOv4 So400m/16 | `nvidia/C-RADIOv4-SO400M` (runs NVIDIA's model code from the Hub repository) | NVIDIA Open Model License |
| DUNE ViT-B/14 | `fetch_weights dune` (NAVER's file server) | non-commercial |
| V-JEPA 2 ViT-L/16 | `fetch_weights vjepa2` (5 GB checkpoint from Meta's repository on the Hub) | MIT |
| V-JEPA 2.1 ViT-L/16 | `fetch_weights vjepa21` (5 GB checkpoint from Meta's file server) | MIT |
| MiMo-V2.5 vision tower | `fetch_weights mimo` (1.46 GB read out of a 316 GB checkpoint) | MIT |
| Inkling 2 Small encoder | `fetch_weights inkling2` (0.66 GB out of a 393 GB checkpoint) | Apache-2.0 |
| Hy4 vision tower | `fetch_weights hy4` (2.47 GB out of a 1.5 TB checkpoint) | Tencent Hy License |
| EoMT (second post, part C) | `tue-mps/coco_panoptic_eomt_large_640` | see the model card |

## Data

Nothing from these datasets is in the repository. `scripts/fetch_datasets.sh` downloads them from their
publishers; all are for research use.

- [ADE20K scene parsing](http://sceneparsing.csail.mit.edu/) (MIT CSAIL)
- [NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), the labeled part and its split
- [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/)
- [COCO](https://cocodataset.org/) val2017 with its panoptic annotations

The clip of the posts is my own video and is not distributed. Any video works in its place
(`python -m vfm.features.prepare_clip`).
