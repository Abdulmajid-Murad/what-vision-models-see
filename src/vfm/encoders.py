"""The encoders in the study, behind one interface.

Every encoder takes a batch of RGB frames in [0, 1], already resized to its
own input size, and returns a float32 grid of patch features (B, H, W, C).
Class, register and summary tokens are dropped. Where a model has a final
normalisation layer, the features are taken after it.

Another installed package can add encoders: it names a function in the entry
point group ``vfm.encoders`` that returns a list of ``Encoder`` records, and
every command here then takes their keys (docs/encoders.md).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Callable

import torch

from vfm.common import CLIP_MEAN, CLIP_STD, HALF_MEAN, HALF_STD, IMAGENET_MEAN, IMAGENET_STD, REPOS, WEIGHTS


def _normalise(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def _grid(tokens: torch.Tensor, x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, N, C) patch tokens in raster order -> (B, H, W, C)."""
    return tokens.reshape(x.shape[0], x.shape[-2] // patch, x.shape[-1] // patch, -1)


def _repo(name: str) -> None:
    """Put a cloned repository on the import path."""
    path = str(REPOS / name)
    if path not in sys.path:
        sys.path.insert(0, path)


def _timm_vit(name: str, mean, std, patch: int):
    """A ViT from timm, run at any input size, with its prefix tokens dropped."""

    def build(device):
        import timm

        model = timm.create_model(name, pretrained=True, dynamic_img_size=True).to(device).eval()
        skip = model.num_prefix_tokens

        def run(x):
            out = model.forward_features(_normalise(x, mean, std))
            return _grid(out[:, skip:], x, patch)

        return run, model

    return build


def untrained_norms(model) -> tuple[int, int]:
    """(normalization layers still at weight 1 and bias 0, normalization layers).

    A trained network has none or a few unused ones. All of them means the weights were never trained."""
    untouched = total = 0
    for module in model.modules():
        weight, bias = getattr(module, "weight", None), getattr(module, "bias", None)
        if "Norm" in type(module).__name__ and isinstance(weight, torch.Tensor) and weight.dim() == 1:
            total += 1
            untouched += int(bool((weight == 1).all()) and (bias is None or bool((bias == 0).all())))
    return untouched, total


@dataclass
class Encoder:
    key: str
    name: str
    org: str
    year: int
    family: str
    supervision: str
    patch: int
    source: str  # where the weights come from
    licence: str
    build: Callable[[str], Callable[[torch.Tensor], torch.Tensor]] = field(repr=False)
    amp: bool = True  # run under float16 autocast
    # For a video model: the frame rate it was trained at. The clip is then sampled
    # at that rate and the model sees it in one pass (see vfm.features.extract).
    sample_fps: float | None = None
    note: str = ""
    # For vfm.layers.tap: (name of the block stack, prefix tokens or None to ask the model, name of the final
    # normalization or None). The encoders of this package have theirs in vfm.layers.tap itself.
    blocks: tuple[str, int | None, str | None] | None = None


# --------------------------------------------------------------------------
# Self-supervised, images


def _dinov2(device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained("facebook/dinov2-with-registers-large").to(device).eval()
    skip = 1 + model.config.num_register_tokens

    def run(x):
        out = model(pixel_values=_normalise(x, IMAGENET_MEAN, IMAGENET_STD)).last_hidden_state
        return _grid(out[:, skip:], x, 14)

    return run, model


def _dinov3(device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m").to(device).eval()
    skip = 1 + model.config.num_register_tokens

    def run(x):
        out = model(pixel_values=_normalise(x, IMAGENET_MEAN, IMAGENET_STD)).last_hidden_state
        return _grid(out[:, skip:], x, 16)

    return run, model


def _franca(rasa: bool):
    def build(device):
        _repo("franca")
        from franca.hub.backbones import franca_vitl14

        model = franca_vitl14(
            weights="LAION_518",
            use_rasa_head=True,
            local_state_dict=str(WEIGHTS / "franca_vitl14_Laion_518.pth"),
            RASA_local_state_dict=str(WEIGHTS / "franca_vitl14_Laion_518_rasa.pth"),
        )
        model = model.to(device).eval()
        key = "patch_token_rasa" if rasa else "x_norm_patchtokens"

        def run(x):
            out = model.forward_features(_normalise(x, IMAGENET_MEAN, IMAGENET_STD), use_rasa_head=True)
            return _grid(out[key], x, 14)

        return run, model

    return build


def _lingbot(device):
    _repo("lingbot-vision")
    from lingbot_vision import load_pretrained_backbone

    model, _ = load_pretrained_backbone(
        "robbyant/lingbot-vision-vit-large", variant="large", device=device, dtype=torch.float32, verbose=False
    )

    def run(x):
        out = model(_normalise(x, IMAGENET_MEAN, IMAGENET_STD), is_training=True)
        return _grid(out["x_norm_patchtokens"], x, 16)

    return run, model


# --------------------------------------------------------------------------
# Self-supervised, video


def _checkpoint_encoder(checkpoint: str, key: str, slim: str) -> dict:
    """One encoder out of a 5 GB V-JEPA training checkpoint, cached as safetensors."""
    from safetensors.torch import load_file, save_file

    slim_path = WEIGHTS / slim
    if not slim_path.exists():
        loaded = torch.load(WEIGHTS / checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = {k.replace("module.", "").replace("backbone.", ""): v.clone() for k, v in loaded[key].items()}
        save_file(state, str(slim_path))
    return load_file(str(slim_path))


def _vjepa2_model(device):
    _repo("vjepa2")
    from src.models import vision_transformer as vit

    model = vit.vit_large(
        patch_size=16,
        img_size=(256, 256),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
    )
    state = _checkpoint_encoder("vjepa2_vitl.pt", "target_encoder", "vjepa2_vitl_encoder.safetensors")
    state.pop("pos_embed", None)  # stored in the checkpoint, unused: positions are rotary
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _vjepa2_image(device):
    model = _vjepa2_model(device)

    def run(x):
        # V-JEPA 2 has no image tokenizer. A still is a clip of two identical frames.
        out = model(_normalise(x, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(2).repeat(1, 1, 2, 1, 1))
        return _grid(out, x, 16)

    return run, model


def _vjepa21_model(device):
    _repo("vjepa2")
    from app.vjepa_2_1.models import vision_transformer as vit

    model = vit.vit_large(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    )
    state = _checkpoint_encoder("vjepa2_1_vitl_dist_vitG_384.pt", "ema_encoder", "vjepa2_1_vitl_encoder.safetensors")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _vjepa21_image(device):
    model = _vjepa21_model(device)

    def run(x):
        # (B, C, T=1, H, W) selects the image tokenizer.
        out = model(_normalise(x, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(2))
        return _grid(out, x, 16)

    return run, model


def _video(make_model):
    def build(device):
        model = make_model(device)

        def run(x):
            # x holds an even number of frames of one clip, in order. A tubelet spans
            # two of them, so the model returns one feature map per pair of frames.
            frames = x.shape[0]
            clip = _normalise(x, IMAGENET_MEAN, IMAGENET_STD).permute(1, 0, 2, 3).unsqueeze(0)
            out = model(clip)  # (1, T/2 * H * W, C)
            return out.reshape(frames // 2, x.shape[-2] // 16, x.shape[-1] // 16, -1)

        return run, model

    return build


# --------------------------------------------------------------------------
# Image-text


def _clip(device):
    from transformers import CLIPVisionModel

    model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14-336").to(device).eval()

    def run(x):
        out = model(pixel_values=_normalise(x, CLIP_MEAN, CLIP_STD), interpolate_pos_encoding=True)
        # The library applies the final LayerNorm to the class token only.
        tokens = model.post_layernorm(out.last_hidden_state[:, 1:])
        return _grid(tokens, x, 14)

    return run, model


def _siglip2(device):
    from transformers import Siglip2VisionModel

    model = Siglip2VisionModel.from_pretrained("google/siglip2-so400m-patch16-naflex").to(device).eval()

    def run(x):
        batch, channels, height, width = x.shape
        rows, cols = height // 16, width // 16
        pixels = _normalise(x, HALF_MEAN, HALF_STD)
        # NaFlex takes flattened patches, each laid out (16, 16, channels).
        patches = pixels.reshape(batch, channels, rows, 16, cols, 16).permute(0, 2, 4, 3, 5, 1)
        patches = patches.reshape(batch, rows * cols, 16 * 16 * channels)
        out = model(
            pixel_values=patches,
            pixel_attention_mask=torch.ones(batch, rows * cols, dtype=torch.long, device=x.device),
            spatial_shapes=torch.tensor([[rows, cols]] * batch, device=x.device),
        ).last_hidden_state
        return _grid(out, x, 16)

    return run, model


def _siglip2_fixed(device):
    from transformers import SiglipVisionModel

    # A fixed-resolution SigLIP 2. Unlike the NaFlex variant, it was trained with
    # self-distillation and masked prediction to the end. Its 32x32 grid of
    # learned positions is interpolated to the grid of the input.
    model = SiglipVisionModel.from_pretrained("google/siglip2-so400m-patch16-512").to(device).eval()

    def run(x):
        out = model(pixel_values=_normalise(x, HALF_MEAN, HALF_STD), interpolate_pos_encoding=True)
        return _grid(out.last_hidden_state, x, 16)

    return run, model


def _aimv2(device):
    from transformers import Aimv2VisionModel

    # The native-resolution variant: sinusoidal positions, any aspect ratio.
    model = Aimv2VisionModel.from_pretrained("apple/aimv2-large-patch14-native").to(device).eval()

    def run(x):
        out = model(pixel_values=_normalise(x, CLIP_MEAN, CLIP_STD)).last_hidden_state
        return _grid(out, x, 14)  # no class token

    return run, model


def _tipsv2(device):
    from transformers import AutoConfig, Tipsv2VisionModel

    config = AutoConfig.from_pretrained("google/tipsv2-l14").vision_config
    model = Tipsv2VisionModel.from_pretrained("google/tipsv2-l14", config=config).to(device).eval()
    skip = 1 + config.num_register_tokens

    def run(x):
        # TIPSv2 takes pixels in [0, 1] without mean/std normalisation.
        out = model(pixel_values=x).last_hidden_state
        return _grid(out[:, skip:], x, 14)

    return run, model


# --------------------------------------------------------------------------
# Supervised with segmentation masks


def _sam3(output: str):
    def build(device):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import Sam3VisionConfig, Sam3VisionModel

        # Only the image encoder of SAM 3: a windowed ViT-L+ and the neck after it.
        config = Sam3VisionConfig()
        model = Sam3VisionModel(config)
        prefix = "detector_model.vision_encoder."
        with safe_open(hf_hub_download("facebook/sam3", "model.safetensors"), "pt") as handle:
            state = {k[len(prefix) :]: handle.get_tensor(k) for k in handle.keys() if k.startswith(prefix)}
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        vit = model.backbone
        level = model.neck.fpn_layers[config.scale_factors.index(1.0)]
        native = config.backbone_config.image_size // config.backbone_config.patch_size
        per_token = config.backbone_config.window_size / native

        def run(x):
            rows, cols = x.shape[-2] // 14, x.shape[-1] // 14
            # The four global layers hold rotary positions for the 72x72 grid of a
            # 1008-pixel square. Give them this grid instead, at the same spacing.
            ys, xs = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
            positions = torch.stack([xs.flatten(), ys.flatten()], dim=-1).to(x.device) * per_token
            for layer in vit.layers:
                if layer.window_size == 0:
                    layer.position_ids = positions
            tokens = vit(_normalise(x, HALF_MEAN, HALF_STD)).last_hidden_state
            if output == "neck":
                maps = tokens.reshape(x.shape[0], rows, cols, -1).permute(0, 3, 1, 2)
                return level(maps).permute(0, 2, 3, 1)
            return _grid(tokens, x, 14)

        return run, model

    return build


# --------------------------------------------------------------------------
# Image generation


# The timestep CleanDIFT learned during fine-tuning: the scalar `timestep` in
# cleandift_sd21_full.safetensors.
CLEANDIFT_TIMESTEP = 260.0


class _Stop(Exception):
    """Raised from a hook to end a forward pass once the wanted features exist."""


def _cleandift(device):
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTokenizer

    base = "sd2-community/stable-diffusion-2-1"  # Stability AI's own repository is gone from the Hub
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base, subfolder="unet"))
    unet.load_state_dict(load_file(hf_hub_download("CompVis/cleandift", "cleandift_sd21_unet.safetensors")))
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae")

    # The conditioning is the embedding of an empty prompt, computed once.
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", variant="fp16")
    ids = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
    with torch.no_grad():
        empty = text_encoder(ids)[0].float().to(device)
    del text_encoder

    # Features are read at the output of the second up block, as in DIFT, so the
    # two blocks after it never run and are dropped.
    del unet.up_blocks[2:], unet.conv_norm_out, unet.conv_out, vae.decoder, vae.post_quant_conv
    captured = {}

    def grab(module, args, output):
        captured["features"] = output
        raise _Stop

    unet.up_blocks[1].register_forward_hook(grab)
    model = torch.nn.ModuleDict({"vae": vae, "unet": unet}).to(device).eval()

    def run(x):
        # Clean latents and one fixed timestep: no noise is added.
        latents = vae.encode(x * 2 - 1).latent_dist.mode() * vae.config.scaling_factor
        steps = torch.full((x.shape[0],), CLEANDIFT_TIMESTEP, device=x.device)
        try:
            unet(latents, steps, encoder_hidden_states=empty.expand(x.shape[0], -1, -1))
        except _Stop:
            pass
        return captured.pop("features").permute(0, 2, 3, 1)

    return run, model


# --------------------------------------------------------------------------
# Agglomerative


def _dune(device):
    import argparse

    # DUNE's repository uses top-level package names as plain as `model`, so it is
    # put on the import path only while its encoder class is being imported.
    path = str(REPOS / "dune")
    sys.path.insert(0, path)
    try:
        from model.encoder import vision_transformer
        from model.options import EncoderOptions, ProjectorOptions
    finally:
        sys.path.remove(path)
        for name in [n for n in sys.modules if n == "model" or n.startswith("model.")]:
            del sys.modules[name]

    from dataclasses import asdict

    with torch.serialization.safe_globals([argparse.Namespace, EncoderOptions, ProjectorOptions]):
        checkpoint = torch.load(WEIGHTS / "dune_vitbase14_448_paper.pth", map_location="cpu", weights_only=True)
    options = asdict(EncoderOptions())
    options.update(checkpoint["args"].enc_args)
    options["image_size"] = checkpoint["args"].image_size
    model = vision_transformer.get_model(**options)
    state = {
        k.replace("module.", "").replace("_orig_mod.", "").replace("encoder.", ""): v
        for k, v in checkpoint["model"].items()
        if "encoder." in k
    }
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    def run(x):
        out = model(_normalise(x, IMAGENET_MEAN, IMAGENET_STD))
        return _grid(out["x_norm_patchtokens"], x, 14)

    return run, model


def _cradio(device):
    from transformers import AutoModel

    # NVIDIA's own model code from the Hub repository.
    model = AutoModel.from_pretrained("nvidia/C-RADIOv4-SO400M", trust_remote_code=True).to(device).eval()

    def run(x):
        # RADIO normalises internally and expects pixels in [0, 1].
        _, spatial = model(x)
        return _grid(spatial, x, 16)

    return run, model


# --------------------------------------------------------------------------
# Vision towers taken out of multimodal language models


def _mimo(output):
    def build(device):
        from vfm.ports import mimo_vit

        model = mimo_vit.load(WEIGHTS / "mimo-v2.5-vision.safetensors", device=device, dtype=torch.float32)

        def run(x):
            return model(_normalise(x, CLIP_MEAN, CLIP_STD), output=output)

        return run, model

    return build


def _inkling2(output):
    def build(device):
        from vfm.ports import inkling2_vit

        model = inkling2_vit.load(WEIGHTS / "inkling2-small-vision.safetensors", device=device, dtype=torch.float32)

        def run(x):
            # The processor maps pixels to [-1, 1]: mean and std of 0.5.
            return model(_normalise(x, HALF_MEAN, HALF_STD), output=output)

        return run, model

    return build


def _hy4(output):
    def build(device):
        from vfm.ports import hy4_vit

        model = hy4_vit.load(WEIGHTS / "hy4-vision.safetensors", device=device, dtype=torch.float32)

        def run(x):
            # The processor maps pixels to [-1, 1]: mean and std of 0.5.
            return model(_normalise(x, HALF_MEAN, HALF_STD), output=output)

        return run, model

    return build


SSL_IMAGE = "Self-supervised, images"
SSL_PIXELS = "Self-supervised, pixel reconstruction"
SSL_VIDEO = "Self-supervised, video"
IMAGE_TEXT = "Image-text"
SUPERVISED = "Supervised"
GENERATIVE = "Image generation"
AGGLOMERATIVE = "Distilled from several teachers"
IN_LLM = "Inside a multimodal LLM"

ENCODERS: dict[str, Encoder] = {
    e.key: e
    for e in [
        Encoder(
            "dinov2", "DINOv2 ViT-L/14 (registers)", "Meta", 2023, SSL_IMAGE,
            "Self-distillation with masked patch prediction on 142M curated images",
            14, "facebook/dinov2-with-registers-large", "Apache-2.0", _dinov2,
        ),
        Encoder(
            "dinov3", "DINOv3 ViT-L/16", "Meta", 2025, SSL_IMAGE,
            "DINOv2 recipe plus Gram anchoring on 1.7B images, distilled from a 7B-parameter teacher",
            16, "facebook/dinov3-vitl16-pretrain-lvd1689m", "DINOv3 License", _dinov3,
        ),
        Encoder(
            "franca", "Franca ViT-L/14", "valeo.ai", 2025, SSL_IMAGE,
            "DINOv2-style self-distillation with nested clustering heads, on public LAION-600M",
            14, "github.com/valeoai/Franca v1.1.0 (franca_vitl14_Laion_518.pth)", "Research-only RAIL", _franca(False),
        ),
        Encoder(
            "franca-rasa", "Franca ViT-L/14 (after RASA)", "valeo.ai", 2025, SSL_IMAGE,
            "The same weights, after the head that removes linearly decodable position",
            14, "github.com/valeoai/Franca v1.1.0 (franca_vitl14_Laion_518_rasa.pth)", "Research-only RAIL", _franca(True),
        ),
        Encoder(
            "lingbot", "LingBot-Vision ViT-L/16", "Robbyant", 2026, SSL_IMAGE,
            "Masked boundary modelling on 161M images, distilled from a 1.1B-parameter teacher",
            16, "robbyant/lingbot-vision-vit-large", "Apache-2.0", _lingbot,
        ),
        Encoder(
            "mae", "MAE ViT-L/16", "Meta", 2021, SSL_PIXELS,
            "Reconstructing the pixels of masked patches, on ImageNet-1k",
            16, "timm/vit_large_patch16_224.mae", "CC-BY-NC-4.0",
            _timm_vit("vit_large_patch16_224.mae", IMAGENET_MEAN, IMAGENET_STD, 16),
        ),
        Encoder(
            "vjepa2", "V-JEPA 2 ViT-L/16 (per frame)", "Meta", 2025, SSL_VIDEO,
            "Predicting masked features of video and images in latent space, with the loss on masked tokens only",
            16, "facebook/vjepa2-vitl-fpc64-256 (original/model.pth)", "MIT", _vjepa2_image,
        ),
        Encoder(
            "vjepa2-video", "V-JEPA 2 ViT-L/16 (video)", "Meta", 2025, SSL_VIDEO,
            "The same weights, shown the whole clip at once, sampled at 4 frames per second",
            16, "facebook/vjepa2-vitl-fpc64-256 (original/model.pth)", "MIT", _video(_vjepa2_model),
            sample_fps=4.0,
        ),
        Encoder(
            "vjepa21", "V-JEPA 2.1 ViT-L/16 (per frame)", "Meta", 2026, SSL_VIDEO,
            "Predicting masked video features in latent space, with a dense loss on all tokens "
            "at several depths; distilled from a larger model",
            16, "dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt", "MIT", _vjepa21_image,
        ),
        Encoder(
            "vjepa21-video", "V-JEPA 2.1 ViT-L/16 (video)", "Meta", 2026, SSL_VIDEO,
            "The same weights, shown the whole clip at once, sampled at 4 frames per second as in training",
            16, "dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt", "MIT", _video(_vjepa21_model),
            sample_fps=4.0,
        ),
        Encoder(
            "clip", "CLIP ViT-L/14", "OpenAI", 2021, IMAGE_TEXT,
            "Contrastive image-text matching on 400M pairs",
            14, "openai/clip-vit-large-patch14-336", "MIT", _clip,
        ),
        Encoder(
            "siglip2", "SigLIP 2 So400m/16 (NaFlex)", "Google DeepMind", 2025, IMAGE_TEXT,
            "Sigmoid image-text loss plus captioning, self-distillation and masked prediction; "
            "the last two are switched off in the NaFlex stage that ends its training",
            16, "google/siglip2-so400m-patch16-naflex", "Apache-2.0", _siglip2,
        ),
        Encoder(
            "siglip2-512", "SigLIP 2 So400m/16 (fixed 512)", "Google DeepMind", 2025, IMAGE_TEXT,
            "The fixed-resolution model of the same size, trained with all four losses to the end",
            16, "google/siglip2-so400m-patch16-512", "Apache-2.0", _siglip2_fixed,
        ),
        Encoder(
            "pe-core", "PE-Core ViT-L/14", "Meta", 2025, IMAGE_TEXT,
            "Contrastive image/video-text pretraining, before any spatial alignment",
            14, "timm/vit_pe_core_large_patch14_336.fb", "Apache-2.0",
            _timm_vit("vit_pe_core_large_patch14_336.fb", HALF_MEAN, HALF_STD, 14),
        ),
        Encoder(
            "pe-spatial", "PE-Spatial ViT-L/14", "Meta", 2025, IMAGE_TEXT,
            "Contrastive image/video-text pretraining, then distilled from PE-Spatial G, "
            "which is aligned to its own middle layers and to SAM 2.1",
            14, "timm/vit_pe_spatial_large_patch14_448.fb", "Apache-2.0",
            _timm_vit("vit_pe_spatial_large_patch14_448.fb", HALF_MEAN, HALF_STD, 14),
        ),
        Encoder(
            "tipsv2", "TIPSv2 ViT-L/14", "Google DeepMind", 2026, IMAGE_TEXT,
            "Contrastive image-text loss with synthetic captions plus self-distillation and iBOT++",
            14, "google/tipsv2-l14", "Apache-2.0", _tipsv2,
        ),
        Encoder(
            "aimv2", "AIMv2 ViT-L/14 (native resolution)", "Apple", 2024, IMAGE_TEXT,
            "A decoder predicts the next image patches and then the caption, token by token",
            14, "apple/aimv2-large-patch14-native", "Apple Model License for Research", _aimv2,
        ),
        Encoder(
            "deit3", "DeiT III ViT-L/16", "Meta", 2022, SUPERVISED,
            "Image classification with labels, on ImageNet-21k and then ImageNet-1k",
            16, "timm/deit3_large_patch16_384.fb_in22k_ft_in1k", "Apache-2.0",
            _timm_vit("deit3_large_patch16_384.fb_in22k_ft_in1k", IMAGENET_MEAN, IMAGENET_STD, 16),
        ),
        Encoder(
            "sam3", "SAM 3 image encoder", "Meta", 2025, SUPERVISED,
            "A Perception Encoder trained further to segment whatever a prompt names, on masks",
            14, "facebook/sam3 (detector_model.vision_encoder.backbone.* tensors)", "SAM License", _sam3("backbone"),
        ),
        Encoder(
            "sam3-neck", "SAM 3 image encoder (after the neck)", "Meta", 2025, SUPERVISED,
            "The same weights, one step later: the 256-channel map the detector and mask decoder read",
            14, "facebook/sam3 (detector_model.vision_encoder.* tensors)", "SAM License", _sam3("neck"),
        ),
        Encoder(
            "cleandift", "CleanDIFT (Stable Diffusion 2.1)", "CompVis", 2024, GENERATIVE,
            "A text-to-image diffusion U-Net, fine-tuned to give its features from a clean image",
            16, "CompVis/cleandift (cleandift_sd21_unet.safetensors)", "MIT; CreativeML Open RAIL++-M", _cleandift,
            note="features of the second up block: computed at 32 pixels per token, upsampled to 16 inside the U-Net",
        ),
        Encoder(
            "cradio", "C-RADIOv4 So400m/16", "NVIDIA", 2026, AGGLOMERATIVE,
            "Distilled from SigLIP 2, DINOv3 and SAM 3",
            16, "nvidia/C-RADIOv4-SO400M", "NVIDIA Open Model License", _cradio,
        ),
        Encoder(
            "dune", "DUNE ViT-B/14", "NAVER LABS Europe", 2025, AGGLOMERATIVE,
            "Distilled from DINOv2, MASt3R and Multi-HMR: one 2D teacher and two 3D ones",
            14, "download.europe.naverlabs.com/dune/dune_vitbase14_448_paper.pth", "NAVER non-commercial", _dune,
        ),
        Encoder(
            "mimo", "MiMo-V2.5 vision tower", "Xiaomi", 2026, IN_LLM,
            "Trained as the eyes of a multimodal language model",
            32, "XiaomiMiMo/MiMo-V2.5 (visual.* tensors)", "MIT", _mimo("merged"), amp=False,
            note="16-pixel patches, merged 2x2 into the tokens the language model receives",
        ),
        Encoder(
            "mimo-patches", "MiMo-V2.5 vision tower (before the merger)", "Xiaomi", 2026, IN_LLM,
            "The same weights, read one step earlier: one token per 16-pixel patch",
            16, "XiaomiMiMo/MiMo-V2.5 (visual.* tensors)", "MIT", _mimo("patches"), amp=False,
        ),
        Encoder(
            "inkling2", "Inkling 2 Small encoder", "Thinking Machines", 2026, IN_LLM,
            "Meta's PE-Lang L with 20-pixel patches, trained further as the eyes of a language model",
            40, "thinkingmachines/Inkling-2-Small@8361e7a (model.visual.* tensors)", "Apache-2.0", _inkling2("merged"),
            amp=False, note="20-pixel patches, merged 2x2 into the tokens the language model receives",
        ),
        Encoder(
            "inkling2-patches", "Inkling 2 Small encoder (before the merger)", "Thinking Machines", 2026, IN_LLM,
            "The same weights, read one step earlier: one token per 20-pixel patch",
            20, "thinkingmachines/Inkling-2-Small@8361e7a (model.visual.* tensors)", "Apache-2.0",
            _inkling2("patches"), amp=False,
        ),
        Encoder(
            "hy4", "Hy4 vision tower", "Tencent", 2026, IN_LLM,
            "A ViT of SigLIP 2's g-opt/16 size, trained as the vision encoder of a multimodal language model",
            32, "tencent/Hy4-base@590e462 (vit.* tensors)", "Tencent Hy License", _hy4("merged"), amp=False,
            note="16-pixel patches, merged 2x2 into the tokens the language model receives",
        ),
        Encoder(
            "hy4-patches", "Hy4 vision tower (before the merger)", "Tencent", 2026, IN_LLM,
            "The same weights, read one step earlier: one token per 16-pixel patch",
            16, "tencent/Hy4-base@590e462 (vit.* tensors)", "Tencent Hy License", _hy4("patches"), amp=False,
        ),
    ]
}
OWN = list(ENCODERS)  # what the commands of the posts run on when no model is named

for _plugin in entry_points(group="vfm.encoders"):
    ENCODERS.update({e.key: e for e in _plugin.load()()})


def load(key: str, device: str = "cuda"):
    """Return (encoder record, callable, parameter count in millions)."""
    encoder = ENCODERS[key]
    run, model = encoder.build(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6

    def forward(x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=encoder.amp):
            return run(x).float()

    return encoder, forward, params
