# First post: What do vision foundation models see?

[The post](https://amurad.com/blog/what-vision-foundation-models-see/) runs twenty encoders on one clip
and shows the first three principal components of their patch features as red, green and blue, the
cosine similarity to one chosen patch, and how much of a token's position a linear readout finds.

## Pipeline

```bash
# 1. Cut a clip into 1920x1080 frames (the post: 135 frames from 0:16.5 of its source video). The frames are
#    scaled to 1920x1080 without keeping the aspect ratio: use a 16:9 source, or --crop.
python -m vfm.features.prepare_clip defence path/to/video.mov --start 16.5 --frames 135

# 2. Features: one .npy per model, float16, (frames, 36, 64, channels).
python -m vfm.features.extract defence                 # every encoder, or name some: ... defence dinov3 clip

# 3. One PCA per model over the whole clip, plus summary statistics (*.pca.json).
python -m vfm.features.pca defence

# 4. Similarity to one patch, given as fractions of width and height (a point on the face of the post's
#    clip: on your own clip pick a point on frame 0 and keep the name `face`, which the figures look up).
python -m vfm.features.similarity defence face --frame 0 --x 0.469 --y 0.403

# 5. How well a token's position is read from its feature: fitted on the clip, scored on noise frames.
python -m vfm.features.position --noise
python -m vfm.features.position --pixels --noise       # the control: raw pixels as features

# 6. One video, or every figure of the post in a wide and a narrow layout.
python -m vfm.render defence --tiles clip-frames dinov2 dinov3 --cols 3 --out ssl
python -m vfm.render defence --tiles clip-frames dinov3 tipsv2 --cols 3 --out face --similarity face
python -m vfm.features.figures                         # into out/what-vision-foundation-models-see/

# 7. Speed and memory (with nothing else on the GPU), then the post's tables as Markdown.
python -m vfm.features.benchmark
python -m vfm.features.table
```

On an RTX 2070 SUPER, extraction takes under a minute per ViT-L and clip. MiMo-V2.5 and Inkling 2 Small
take about three seconds per frame, because they run in float32 on four times as many patches. The
features of one clip take about 27 GB with every encoder (0.6 GB per ViT-L), 3 GB of it Inkling 2's
4608-dimensional tokens; the PCA keeps what the videos need, so the raw features can be deleted after
step 5.

The figures, the position readout, the benchmark and the tables use the clip name `defence`, the clip of the
post. To run them on your own video, prepare it under that name. `prepare_clip` also takes `--fps` and
`--crop W:H:X:Y`, for resampling a source or zooming into a 4K one.

## Choices that affect what you see

- **Same token grid for every model.** Each input is resized (antialiased bicubic) so that the model
  yields 64 by 36 tokens: 1024x576 for 16-pixel patches and 896x504 for 14-pixel patches. Models differ in
  how far this is from their training resolution.
- **The tokens a language model reads.** For MiMo-V2.5 the tokens are the output of its 2x2 patch merger,
  so its input is 2048x1152; `mimo-patches` gives the 16-pixel patch tokens before the merger instead.
  Inkling 2 Small merges 20-pixel patches the same way, so its input is 2560x1440, and `inkling2-patches`
  sees 1280x720.
- **Last layer, after the model's own final normalization** where it has one. Class, register and summary
  tokens are dropped.
- **Video mode.** `vjepa2-video` and `vjepa21-video` show the model the whole clip in one pass, sampled at
  about 4 frames per second as in training. The stride is a whole number of frames: every 7th frame of the
  29.97 fps clip (4.28 per second). The pass is repeated with the start shifted one frame at a time, so
  every frame gets a feature map; each map describes that frame and the one about a quarter of a second
  later. Frame by frame, V-JEPA 2.1 uses its image tokenizer, and V-JEPA 2, which has none, sees each frame
  as a clip of two identical frames.
- **Input size.** Many of these models were trained at 224 to 384 pixels and run here at 896 or 1024 pixels
  wide. For the ones whose pictures looked poor (AIMv2, PE-Core, V-JEPA 2, MAE, DeiT III) the run was
  repeated at 32x18, 24x14 and 16x9 tokens (`--grid`). The pictures keep their character.
- **Position readout.** `vfm.features.position` fits a ridge regression from features to the column and row
  of a token on 24 frames of the clip, with a penalty of a tenth of the mean eigenvalue of the feature
  covariance. Scored on the clip itself (`within`) it says little, because inside one scene a readout can
  learn where things stand. With `--noise` it is scored on four frames of uniform random pixels, where there
  is no scene: that is the number in the post. A score can be negative, and a low score means the readout
  does not carry over, not that the features hold no position. `by_penalty` gives the score for a tenth
  and for ten times the penalty. `--pixels` runs the same readout on the raw pixels of each 16-pixel patch,
  which carry no position: the floor of the method.
- **Similarities on noise.** `--noise` also records three similarities between the tokens of the noise
  frames, each frame centered by its own mean. The one that shows a map of the frame is
  `same_place_cosine`, between the same token position in two different noise frames, which share no pixel.
- **PCA over all frames of a clip at once**, on centered, otherwise raw features. Colors are therefore
  stable in time. Each channel is scaled to unit variance and clipped at its 1st and 99th percentile.
- **Outlier tokens are left out of the fit.** Tokens with more than three times the median norm do not
  enter the mean and covariance, nor the scaling and rotation of the colors. This matters for C-RADIOv4,
  which puts two or three tokens of about twenty times the usual norm at a fixed place in the top row, and
  for SAM 3, where about 2% of the tokens have three to six times the usual norm. They are still projected
  and drawn.
- **Colors are rotated to match a reference model** (DINOv3) by an orthogonal 3x3 matrix, because the sign
  of a principal component is arbitrary and the components of two models do not correspond. This changes
  which color a structure gets, not which structure is visible. `vfm.render --no-align` shows the unrotated
  components.
- **Nearest-neighbor upscaling**: one square in a tile is one patch token.
- **Precision**: float16 autocast, except the three language-model towers, which run in float32.

## Training diagrams

The post has a diagram for each encoder of how it was trained. `diagrams/` draws them with Node alone:

```bash
node diagrams/build.mjs                       # every card, into out/what-vision-foundation-models-see/training/
node diagrams/build.mjs clip siglip2          # some of them
npm install && node diagrams/build.mjs --preview /tmp/cards   # and a page to look at them
```

- `diagrams/kit.mjs` holds the parts every card is made of: a grid for what a network is shown, a box for a
  network (its color and a word on its edge say whether it is trained, a moving average or frozen), a strip
  of tokens, a loss, and a link. A card is 360 units wide and as tall as it needs to be.
- `diagrams/cards/` has one file per encoder, with its coordinates written by hand. Cards that should be
  compared share their layout through a helper: `autoencoder` (MAE), `students` (C-RADIOv4, DUNE), `jepa`
  (the two V-JEPA models), `eyes` (MiMo-V2.5, Inkling 2 Small), and `distil` for a second stage in which a
  smaller model is trained against a finished one.
- `diagrams/style.css` is the one stylesheet, copied into each SVG file so that a file can be opened by
  itself.

A card describes the checkpoint the post uses, not the method in general: where the released ViT-L is a
student of a larger model, the card shows both stages. In a strip of tokens a token is orange if a loss
lands on it. Each card carries its content in words as well (`<desc>` in the SVG), which is what a screen
reader gets.
