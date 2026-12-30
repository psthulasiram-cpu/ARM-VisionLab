"""Text-to-image latent diffusion, written as an explicit loop.

A library pipeline call gives one number. Driving the components directly shows where the time
goes: text encoder, denoiser, scheduler and VAE decoder.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import torch

from ..config import Workload

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@dataclass
class Generation:
    image: torch.Tensor
    total_s: float
    components_s: dict[str, float]
    step_s: list[float]


class LatentDiffusion:
    def __init__(self, spec: Workload, dtype: str, seed: int) -> None:
        self.spec = spec
        self.seed = seed
        self.dtype = DTYPES[dtype]
        if spec.source == "random-tiny":
            self._build_random()
        else:
            self._load_pretrained()
        for module in (self.text_encoder, self.unet, self.vae):
            module.to(device="cpu", dtype=self.dtype).eval()

    def _build_random(self) -> None:
        """A miniature model with random weights: exercises the code, says nothing about speed."""
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel

        torch.manual_seed(self.seed)
        self.unet = UNet2DConditionModel(
            sample_size=self.spec.height // 8,
            block_out_channels=(32, 64),
            layers_per_block=1,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=32,
            attention_head_dim=2,
        )
        self.vae = AutoencoderKL(
            block_out_channels=(32, 32, 32, 32),
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            latent_channels=4,
        )
        self.text_encoder = CLIPTextModel(
            CLIPTextConfig(
                vocab_size=1000,
                hidden_size=32,
                intermediate_size=37,
                num_hidden_layers=2,
                num_attention_heads=4,
            )
        )
        ids = torch.randint(0, 1000, (1, 77), generator=torch.Generator().manual_seed(self.seed))
        self._prompt_ids, self._empty_ids = ids, torch.zeros_like(ids)
        self._scheduler_config: dict[str, Any] = {}

    def _load_pretrained(self) -> None:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        def load(cls: Any, folder: str) -> Any:
            return cls.from_pretrained(
                self.spec.model_id, subfolder=folder, revision=self.spec.revision
            )

        self.unet = load(UNet2DConditionModel, "unet")
        self.vae = load(AutoencoderKL, "vae")
        self.text_encoder = load(CLIPTextModel, "text_encoder")
        tokenizer = load(CLIPTokenizer, "tokenizer")
        self._scheduler_config = dict(load(DDIMScheduler, "scheduler").config)

        def encode(text: str) -> torch.Tensor:
            ids: torch.Tensor = tokenizer(
                text,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids
            return ids

        self._prompt_ids, self._empty_ids = encode(self.spec.prompt), encode("")

    def _scheduler(self) -> Any:
        from diffusers import DDIMScheduler, EulerDiscreteScheduler

        cls = {"ddim": DDIMScheduler, "euler": EulerDiscreteScheduler}[self.spec.scheduler]
        scheduler = cls.from_config(self._scheduler_config) if self._scheduler_config else cls()
        scheduler.set_timesteps(self.spec.steps)
        return scheduler

    @torch.inference_mode()
    def generate(self) -> Generation:
        spec = self.spec
        guided = spec.guidance_scale > 1.0
        scheduler = self._scheduler()
        # Fresh generator each call: every repeat does exactly the same work.
        noise = torch.randn(
            (spec.batch_size, self.unet.config.in_channels, spec.height // 8, spec.width // 8),
            generator=torch.Generator("cpu").manual_seed(self.seed),
        )
        prompt = self._prompt_ids.expand(spec.batch_size, -1)
        empty = self._empty_ids.expand(spec.batch_size, -1)
        ids = torch.cat([empty, prompt]) if guided else prompt
        step_s: list[float] = []
        scheduler_s = 0.0

        start = time.perf_counter()
        context = self.text_encoder(ids)[0]
        encoded = time.perf_counter()

        latents = noise * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            t0 = time.perf_counter()
            model_in = scheduler.scale_model_input(torch.cat([latents] * (1 + guided)), t)
            t1 = time.perf_counter()
            predicted = self.unet(
                model_in.to(self.dtype), t, encoder_hidden_states=context, return_dict=False
            )[0]
            t2 = time.perf_counter()
            if guided:
                uncond, cond = predicted.float().chunk(2)
                predicted = uncond + spec.guidance_scale * (cond - uncond)
            latents = scheduler.step(predicted.float(), t, latents, return_dict=False)[0]
            step_s.append(t2 - t1)
            scheduler_s += (t1 - t0) + (time.perf_counter() - t2)

        before_vae = time.perf_counter()
        scaled = (latents / self.vae.config.scaling_factor).to(self.dtype)
        image = self.vae.decode(scaled, return_dict=False)[0]
        end = time.perf_counter()

        return Generation(
            image=image.float(),
            total_s=end - start,
            components_s={
                "text_encoder": encoded - start,
                "denoiser": sum(step_s),
                "scheduler": scheduler_s,
                "vae_decoder": end - before_vae,
            },
            step_s=step_s,
        )

    def parameter_bytes(self) -> dict[str, int]:
        return {
            name: sum(p.numel() * p.element_size() for p in module.parameters())
            for name, module in (
                ("text_encoder", self.text_encoder),
                ("denoiser", self.unet),
                ("vae", self.vae),
            )
        }


def image_digest(image: torch.Tensor) -> str:
    """Hash of the 8-bit image, so runs that should match can be checked for equality."""
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest()[:16]
