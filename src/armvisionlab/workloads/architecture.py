"""Build the model components from their architecture, without downloading weights."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from ..config import Workload


class Components(NamedTuple):
    text_encoder: Any
    denoiser: Any
    vae: Any


def build(source: str, image_size: int) -> Components:
    """`random-sd15` is Stable Diffusion 1.5 at full size; `random-tiny` is a miniature."""
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    vae_blocks: dict[str, Any] = {
        "down_block_types": ("DownEncoderBlock2D",) * 4,
        "up_block_types": ("UpDecoderBlock2D",) * 4,
        "latent_channels": 4,
    }
    if source == "random-sd15":
        # The remaining UNet settings are the library defaults, which are SD 1.5's.
        # tests/test_counting.py checks the exact parameter counts.
        return Components(
            CLIPTextModel(
                CLIPTextConfig(
                    vocab_size=49408,
                    hidden_size=768,
                    intermediate_size=3072,
                    num_hidden_layers=12,
                    num_attention_heads=12,
                )
            ),
            UNet2DConditionModel(sample_size=image_size // 8, cross_attention_dim=768),
            AutoencoderKL(
                block_out_channels=(128, 256, 512, 512), layers_per_block=2, **vae_blocks
            ),
        )
    if source == "random-tiny":
        return Components(
            CLIPTextModel(
                CLIPTextConfig(
                    vocab_size=1000,
                    hidden_size=32,
                    intermediate_size=37,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                )
            ),
            UNet2DConditionModel(
                sample_size=image_size // 8,
                block_out_channels=(32, 64),
                layers_per_block=1,
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                cross_attention_dim=32,
                attention_head_dim=2,
            ),
            AutoencoderKL(block_out_channels=(32, 32, 32, 32), **vae_blocks),
        )
    raise ValueError(f"no built-in architecture for {source!r}")


def build_on_meta(spec: Workload) -> Components:
    """The same components with shapes but no storage. Only small config files are fetched."""
    with torch.device("meta"):
        if spec.source != "pretrained":
            parts = build(spec.source, spec.height)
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
