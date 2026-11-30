# Second post: What do vision foundation models see before the last layer?

[The post](https://amurad.com/blog/vision-foundation-models-layer-by-layer/) looks at the patch tokens
after every transformer layer of twenty encoders (`vfm.layers.tap.POST_KEYS`: those of the first post
without the diffusion U-Net, each in one variant: the V-JEPA models frame by frame, MiMo-V2.5 and
Inkling 2 Small before their patch mergers, plus the vision tower of Hy4). It has three kinds of evidence,
each with its own modules. The post says "layer" for one transformer block; the code says "block".

```bash
# A. The clip. The residual stream after every block.
python -m vfm.layers.tap                    # checks: last block + final norm == the encoder's output; weights are trained
python -m vfm.layers.extract defence        # 24 frames and 4 noise frames, all blocks (about 66 GB)
python -m vfm.layers.stats defence          # per-block statistics, PCA bases, CKA between blocks
python -m vfm.layers.poke defence           # replace one patch with noise and follow the change through the blocks
python -m vfm.layers.project defence        # all 135 frames at 128x72, reduced to what the videos need

# B. Linear probes on public datasets, fitted on every block.
bash scripts/fetch_datasets.sh              # ADE20K, NYU Depth v2, SPair-71k, COCO val2017 panoptic
python -m vfm.probes.data ade nyu spair     # cut them down to fixed arrays
python -m vfm.probes.run                    # per model: bank the tokens, fit the probes, delete the bank
python -m vfm.layers.cka ade                # similarity between the blocks of different models
python -m vfm.probes.check siglip2 clip dinov3   # control: the semantic and depth probes on whitened features
python -m vfm.probes.check_fit dinov3       # control: the semantic fit with more iterations and stronger penalties
python -m vfm.probes.raev2                  # RAEv2's K = 1, 7 and 23 latents of DINOv3-L through the same probes
python -m vfm.layers.project defence --force     # again, now with the probes applied to the clip

# C. A mask transformer read after each of its last blocks.
python -m vfm.eomt.layers coco              # statistics on COCO val2017 panoptic
python -m vfm.eomt.layers clip defence      # the same read-outs on the clip
python -m vfm.eomt.discard coco             # per object: matched query and output segment at each read-out

# Figures, into out/vision-foundation-models-layer-by-layer/.
python -m vfm.layers.charts                 # every chart panel as SVG (--preview DIR: a page with all of them)
python -m vfm.layers.figures                # the videos, in a wide and a narrow layout
python -m vfm.eomt.figures charts           # the two panels of what the last block loses
python -m vfm.eomt.figures pick             # candidate COCO objects for the video (CC BY, no known copyright, US government work)
python -m vfm.eomt.figures video 118367:5211773 146489:5331815 249643:5393723 143998:2573516 \
    567197:6184284 132116:3964773 452084:7440021 --device cpu   # the objects video of the post

# Numbers.
python -m vfm.layers.facts text             # every number the prose quotes, section by section
python -m vfm.layers.writes_norm            # the share of the last layers counted after the final norm (CPU)
python -m vfm.layers.facts tables           # the two large tables, and the averages over the encoders
python -m vfm.layers.facts post             # the same two tables as Markdown
python -m vfm.layers.facts check            # the control of vfm.probes.check: what whitening changes
python -m vfm.eomt.figures facts            # the numbers of the EoMT section
```

The videos use the first post's PCA of DINOv3 on the clip as their color reference
(`features/<clip>/64x36/dinov3.pca.npz`) and its query patch (`queries.json`, on frame 0): run the first
post's steps 1 to 4 for DINOv3 first. The scripts use the clip name `defence`; some read `LAYERS_CLIP`
instead, but the charts and `writes_norm` do not, so prepare your own video under that name. `QUERIES` in
`vfm.layers.render` names the query of each clip.

## The taps

`vfm.layers.tap` wraps each encoder of `vfm.encoders` so that one call returns the stream after every block
as a patch grid, with class and register tokens dropped and no normalization applied. Each model keeps its
blocks somewhere else, and three need more than a hook: SAM 3 keeps a map and not a sequence, MiMo-V2.5
reorders its tokens between row-major and column-major windows, and V-JEPA 2 sees a still as two frames.
`python -m vfm.layers.tap` checks, for every encoder, that the last block passed through the model's own
final norm equals the output of the first post, and prints how many normalization layers are still at
weight 1 and bias 0. If all are, the weights were never trained and the check stops.

## The videos have 128x72 values

A model gives 64x36 tokens per frame. `vfm.layers.project` runs every frame four times, with the picture
moved up and to the left by half a patch in turn (the edge that comes in repeats the last row and column),
and interleaves the four token grids. Each value is still the token of one whole patch; the patches of
neighboring values overlap by half. Nothing is interpolated or sharpened with the image. The PCA bases, the
query token and the probes are those of the plain grid, and every number in the post is computed on the
plain grid. The output of a model is projected in the same pass as one more entry after the blocks.

`vfm.layers.render.block_colors` rotates the three components of each block to agree with the block after
it, the last block with the output, and the output with DINOv3's, which is itself rotated to the colors of
the first post. Each component is then scaled between its 1st and 99th percentile, but the range ends at
most three robust standard deviations from the median (`REACH` in `vfm.layers.render`). Without that limit
the output tiles of Hy4 and MiMo-V2.5, whose percentiles lie 42 and 15 robust standard deviations out, are
one color with a few bright tokens. The colored blocks of a model are cached beside its projection
(`<model>.colors.npy`; delete them after changing `REACH`). A ViT-L takes 80 seconds, MiMo-V2.5 and Hy4
about ten minutes each, and the files take 10 GB together.

## How far a replaced patch reaches

`vfm.layers.poke` replaces one patch by random pixels, at 24 places in each of three frames, and compares
the stream after every block with that of the untouched frame, in float32. The change of a token is divided
by the spread of the block, the RMS distance of the frame's tokens from their mean token. The number the
post quotes is the median change of the tokens more than eight tokens away: what a typical far token does.
In encoders with high-norm tokens an RMS would be decided by a handful of tokens that change by more than
the whole spread, so those are counted on their own (`far_jump`), tokens of outlying norm in either pass
are left out of the medians, and the RMS is kept in the file under two names for the two masks. Per block
the file also has the change of the nearer tokens and of the replaced token, and the share of the other
tokens that move by more than 5% of the spread.

## What a probe is

- **Tokens.** Every image is resized so that every model gives the same token grid (32x32 for ADE20K,
  40x30 for NYU, 48x48 for SPair-71k), and all models are probed at the same token positions: 32 labeled
  tokens per training image and 64 per validation image for ADE20K (256,000 and 128,000 tokens), 160 per
  frame for NYU (127,200 and 104,640). `vfm.probes.bank` stores those tokens for every block, about 30 GB
  for a ViT-L, and `vfm.probes.run` deletes them once the probes are fitted.
- **Features.** The raw stream of a block, standardized per channel with the statistics of the training
  tokens. The scale of a block therefore plays no role, and a concatenation of blocks is not dominated by
  the largest.
- **Semantic.** Multinomial logistic regression on the class of a token (the class of most of its pixels;
  tokens without one are not sampled; 150 classes), L2-regularized, 200 iterations of L-BFGS, which is
  where the solver stops and not where it has converged (`vfm.probes.check_fit` runs it to 1,000 for a
  control: on DINOv3 that moves no score by more than 0.002). The score is the mean IoU over classes with at
  least 30 validation tokens, on token labels. It is lower than a published linear-probe mIoU, which is
  computed per pixel with a probe trained on all 20,210 images.
- **Depth.** Ridge regression to the mean log depth of a token. Only the 795 labeled training frames are
  used, so the error is higher than in papers that train on the 24,000-frame split.
- **Pixels.** Ridge regression to the 768 pixel values of the token's patch, split into the patch's mean
  color and the rest.
- **Position.** Ridge regression to the token's column and row, scored on held-out images and on frames of
  random pixels.
- **Correspondence.** No fitting: a keypoint of the source image is matched to the target token with the
  highest cosine similarity, after subtracting the mean token of the pair. PCK@0.1 of the target box on 900
  test pairs.
- **Regularization.** Chosen per block on the last fifth of the training images in file order, from two L2
  weights for the semantic probe and five ridge penalties for the others, then fitted on all training
  images.
- **Combinations.** The same probes on the concatenation of several blocks (the last four; four evenly
  spaced, as DPT taps them; three), on the mean of the last K blocks, and for depth on up to four blocks
  chosen greedily. A concatenation of more than 6,000 channels (four blocks of Hy4) gets the semantic and
  depth probes only; its pixel and position readouts are NaN in the results.

The probe fit peaks near 6 GB of GPU memory. Hy4 is banked one image at a time, and for the
correspondence pairs its blocks wait in main memory (`Tapped.offload`). Its bank takes about 77 GB.

## EoMT

`vfm.eomt.layers` loads the public EoMT checkpoint (`tue-mps/coco_panoptic_eomt_large_640`) and applies its
class and mask heads after each of the four blocks that process the queries, which the model does during
training and skips at inference. On COCO it reports, per ground-truth segment, which read-out holds the
query with the best mask (the best of all queries, and the query the model's own matcher assigns), the same
count per class, and the panoptic quality of each read-out with the reference post-processing, computed at
the model's input resolution. The panoptic quality of the last read-out should come out close to the 56.0
of the EoMT paper; that is the check on the code.

`vfm.eomt.discard coco` asks whether the final layer discards better predictions from earlier ones. For
every ground-truth segment and read-out it keeps the matched query, its soft and hard IoU, its class score,
and the IoU of the segment of the panoptic output that matches the object (same class, IoU above 0.5, void
left out, as panopticapi counts it). It also assembles four outputs that combine read-outs without
training (the mean of the last two and of all four, and of the masks or the classes alone), with their
panoptic quality, and per-pixel counts of what each read-out gets right and the last one gets wrong. Its
first 20 images reproduce `vfm.eomt.layers coco` exactly.

`vfm.eomt.figures credits IMAGE:SEGMENT ...` prints the credits of the COCO photos in the objects video;
`pick` offers only images under CC BY, with no known copyright or by the US government. Check each photo's
Flickr page before using it: the license field in COCO can be out of date.
