# Encoders

Every encoder is an `Encoder` record in `src/vfm/encoders.py` with a builder. A builder returns
`(run, model)`: `run` takes a batch of RGB frames in [0, 1], already resized to the model's input size, and
returns a float32 grid of patch tokens `(B, H, W, C)`, with class, register and summary tokens dropped and
the model's own final normalization applied where it has one; `model` is the `torch.nn.Module`, which
`vfm.layers.tap` hooks to get the stream after every block. Where the weights come from and their
licenses: [THIRD_PARTY.md](../THIRD_PARTY.md).

Most encoders are a plain `from_pretrained` from transformers or timm. Notes on the others:

- **The three language-model vision towers.** MiMo-V2.5, Inkling 2 Small and Hy4 ship their vision towers
  only inside full multimodal checkpoints of 0.3 to 1.5 TB. `vfm.fetch_weights` reads the safetensors
  headers and requests just the byte ranges of the vision tensors (Hy4's lie in four of its 280 shards).
  `vfm/ports/` has standalone versions of the three towers, checked against the reference implementations
  on the same inputs (Xiaomi's `modeling_mimo_v2.py`; `Inkling2VisionModel` in transformers 5.23;
  `HYV4VLVisionModel` on the main branch of transformers at commit `42efcfde46`): MiMo and Inkling 2 match
  to a relative error below 1e-5, Inkling 2 at 640x360, 1280x720 and 2560x1440, and Hy4 matches exactly
  after every one of its 40 blocks at three grid sizes, with 1e-6 after the merger. MiMo's windowed
  attention is computed in blocks of queries, which needs far less memory than the reference's full mask
  and changes only the order of the sums. The three run in float32.
- **SigLIP 2.** The posts use the NaFlex variant, which takes any aspect ratio. Its paper says of that
  variant's last stage of training: "we do not apply self-distillation and masked prediction".
  `siglip2-512` is the fixed-resolution model of the same size (`google/siglip2-so400m-patch16-512`),
  which keeps all losses to the end. It is in no figure; it shows that the fixed-resolution model is grainy
  too: at the same 1024x576, with its 32x32 grid of positions interpolated, neighboring tokens have a
  cosine similarity of 0.43, against 0.35 for the NaFlex variant.
- **V-JEPA 2.** Meta's checkpoint holds two encoders. Its own loader takes the EMA teacher
  (`target_encoder`), and so does this code. The Hub repository `facebook/vjepa2-vitl-fpc64-256` holds
  both Meta's original checkpoint (`original/model.pth`, which this code reads) and the port in
  transformers, whose weights are the student (`encoder`). With the student's weights loaded, the code
  here and the port agree, and the two sets of weights give equally grainy tokens.
- **SAM 3.** Only the image encoder is loaded: a windowed ViT and its neck. The model normally squashes
  every image to 1008x1008. Here it sees 896x504, and its four global-attention layers get rotary positions
  for that grid at the spacing they have natively. At 1008x1008 it gives the same share of high-norm tokens
  and much the same grain. `sam3` is the output of the transformer, `sam3-neck` the 256-channel map one step
  later.
- **CleanDIFT.** The fine-tuned U-Net is loaded into diffusers, fed clean latents (the mode of the VAE
  posterior) at the timestep the authors learned (260, read from their full checkpoint), with the embedding
  of an empty prompt. Features are the output of the second up block, as in DIFT: computed at 32 pixels per
  token and upsampled to 16 by the block itself. On the same input the result equals that of the authors'
  own U-Net class.
- **Franca.** `franca` is the backbone's normalized patch tokens, and `franca-rasa` the same tokens after
  the released RASA head.
- **DUNE.** The checkpoint is a pickle that carries its training arguments. It is loaded with
  `weights_only=True` and an allow-list of the three classes it needs. The repository uses package names as
  plain as `model`, so it is on the import path only while the encoder class is imported.
- **Hy4.** Tencent's model card (`tencent/Hy4-base`, pinned to commit `590e462`) gives the shape of the
  vision tower (40 blocks, width 1536, 16 heads, 16-pixel patches, a learned 128x128 grid of positions) and
  not where it comes from. Its weights say SigLIP 2 g-opt/16: against
  `google/siglip2-giant-opt-patch16-384` the cosine similarity of the four attention matrices of a block is
  on average 0.94 in block 1, 0.78 in blocks 10 and 20, 0.72 in block 30 and 0.61 in block 40, against 0.00
  for mismatched blocks, and 0.98 for the patch embedding. It has no class token, no registers, no rotary
  positions and no norm after the last block; the RMSNorm at the start of its adapter (`perceive.norm`) is
  taken as its final norm, as for MiMo-V2.5. `hy4` is the output of the adapter, one 6144-wide token per
  32x32 pixels, and `hy4-patches` the 1536-wide token per 16-pixel patch after that norm; the second post
  uses `hy4-patches`. Under float16 autocast its last block, where one direction holds 99% of the variance,
  differs by 2.5% of the centered stream, so it runs in float32. On an 8 GB GPU the probes bank it one image
  at a time (for the correspondence pairs with each block's tokens waiting in main memory,
  `Tapped.offload`), and its stream after every block fits only because `vfm.common` lets PyTorch's
  allocator grow its segments (`expandable_segments`) instead of fragmenting them. Nothing needs setting.
- **Inkling 2 Small.** Thinking Machines says only that the encoder is "based on Perception Encoder". Its
  weights say which one: layer by layer, its weight matrices have a mean cosine similarity of 0.979 with
  those of PE-Lang L/14 (`timm/vit_pe_lang_large_patch14_448.fb`), 0.961 with PE-Core L/14 and 0.795 with
  PE-Spatial L/14, against 0.002 for mismatched layers. It also has PE-Lang's layout: 23 blocks, layer
  scale, a class token and no norm after the last block. `inkling2` is the output of the projector, one
  4608-wide token per 40x40 pixels, which is what the language model reads; `inkling2-patches` is the last
  block's 1024-wide token per 20-pixel patch, before the 2x2 merge. The weights are pinned to commit
  `8361e7a` of the Hub repository.

## Adding an encoder

1. A builder and an `Encoder(...)` entry in `vfm/encoders.py`, and a label in `SHORT_NAMES` of `vfm/render.py`.
2. An entry in `_SPEC` of `vfm/layers/tap.py`: where its blocks are, how many prefix tokens, its final norm.
3. Check that the weights are trained: `python -m vfm.layers.tap KEY` counts the normalization layers still
   at weight 1 and bias 0. A clean load report proves nothing, since a checkpoint of random weights loads
   without a warning when its keys match.
4. First post: `vfm.features.extract`, `pca`, `similarity`, `position --noise`, `benchmark`, a tile in
   `vfm.features.figures`, then `vfm.features.table`. The overview figure is a 6x4 wall of tiles, so a new
   encoder means rethinking that layout.

Another package can add encoders without changing this one: name a function in the entry point group
`vfm.encoders` that returns a list of `Encoder` records. Their `blocks` field takes the place of the entry in
`_SPEC`, and once the package is installed every command here accepts their keys. The commands of the posts
still run on the encoders of the posts when no key is given.
[llm-vision-encoders](https://github.com/Abdulmajid-Murad/llm-vision-encoders), the code of a later post,
adds 26 encoders this way:

```toml
[project.entry-points."vfm.encoders"]
llmenc = "llmenc.registry:encoders"
```
5. Second post: the key in `POST_KEYS` of `vfm/layers/tap.py` (the default of every second-post script), a
   name in `NAMES` and a place in `PANELS` of `vfm/charts.py` for its color (a panel holds six), a place in
   the model lists of `vfm/layers/figures.py`, then the pipeline of [second-post.md](second-post.md) for
   that key.
6. A training diagram: a card in `diagrams/cards/` and its name in `diagrams/cards/index.mjs`. A card
   describes the exact checkpoint, so read its paper for which tokens each loss lands on and whether the
   released weights are a distilled student.
