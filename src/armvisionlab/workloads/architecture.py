"""Build the model components from their architecture, without downloading weights."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from ..config import Workload


class Components(NamedTuple):
    text_encoder: Any
    denoiser: Any
    vae: Any


def factories(source: str, image_size: int) -> Components:
    """A constructor for each component, so that a caller can build only what it needs.

    `random-sd15` is Stable Diffusion 1.5 and `random-tiny-sd` is Segmind's Tiny-SD, which has a
    smaller denoiser. Both are full size. `random-mini` is a miniature for testing the code.
    The tests check the parameter counts of the two real architectures.
    """
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    if source not in ("random-sd15", "random-tiny-sd", "random-mini"):
        raise ValueError(f"no built-in architecture for {source!r}")
    mini = source == "random-mini"

    def text_encoder() -> Any:
        size = (
            {"vocab_size": 1000, "hidden_size": 32, "intermediate_size": 37}
            if mini
            else {"vocab_size": 49408, "hidden_size": 768, "intermediate_size": 3072}
        )
        depth = 2 if mini else 12
        heads = 4 if mini else 12
        return CLIPTextModel(
            CLIPTextConfig(**size, num_hidden_layers=depth, num_attention_heads=heads)
        )

    def denoiser() -> Any:
        settings: dict[str, Any] = {"sample_size": image_size // 8, "cross_attention_dim": 768}
        if source == "random-tiny-sd":
            settings |= {
                "block_out_channels": (320, 640, 1280),
                "layers_per_block": 1,
                "down_block_types": ("CrossAttnDownBlock2D",) * 3,
                "up_block_types": ("CrossAttnUpBlock2D",) * 3,
                "mid_block_type": None,
            }
        elif mini:
            settings |= {
                "block_out_channels": (32, 64),
                "layers_per_block": 1,
                "down_block_types": ("DownBlock2D", "CrossAttnDownBlock2D"),
                "up_block_types": ("CrossAttnUpBlock2D", "UpBlock2D"),
                "cross_attention_dim": 32,
                "attention_head_dim": 2,
            }
        # For SD 1.5 the remaining settings are the library's defaults.
        return UNet2DConditionModel(**settings)

    def vae() -> Any:
        return AutoencoderKL(
            block_out_channels=(32, 32, 32, 32) if mini else (128, 256, 512, 512),
            layers_per_block=1 if mini else 2,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            latent_channels=4,
        )

    return Components(text_encoder, denoiser, vae)


def standard_form(module: Any) -> Any:
    """FP32 weights in PyTorch's default memory layout.

    A checkpoint can carry another layout. The 1x1 convolutions of the published Tiny-SD do,
    although `is_contiguous()` does not show it. PyTorch would then change layout in the middle
    of the model, and with it the kernels being measured.
    """
    return module.to(dtype=torch.float32, memory_format=torch.contiguous_format).eval()


def load(spec: Workload, seed: int, name: str) -> Any:
    """One component in memory, in FP32: trained weights, or random ones from a fixed seed."""
    if spec.source != "pretrained":
        torch.manual_seed(seed)
        return standard_form(getattr(factories(spec.source, spec.height), name)())

    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel

    cls, folder = {
        "text_encoder": (CLIPTextModel, "text_encoder"),
        "denoiser": (UNet2DConditionModel, "unet"),
        "vae": (AutoencoderKL, "vae"),
    }[name]
    part: Any = cls.from_pretrained(spec.model_id, subfolder=folder, revision=spec.revision)
    return standard_form(part)


def build_on_meta(spec: Workload) -> Components:
    """The same components with shapes but no storage. Only small config files are fetched."""
    with torch.device("meta"):
        if spec.source != "pretrained":
            parts = Components(*(make() for make in factories(spec.source, spec.height)))
        else:
            from diffusers import AutoencoderKL, UNet2DConditionModel
            from transformers import CLIPTextConfig, CLIPTextModel

            at: dict[str, Any] = {"revision": spec.revision}
            model = spec.model_id
            text = CLIPTextConfig.from_pretrained(model, subfolder="text_encoder", **at)
            unet = UNet2DConditionModel.load_config(model, subfolder="unet", **at)
            vae = AutoencoderKL.load_config(model, subfolder="vae", **at)
            parts = Components(
                CLIPTextModel(text),
                UNet2DConditionModel.from_config(unet),
                AutoencoderKL.from_config(vae),
            )
    for module in parts:
        module.eval()
    return parts
