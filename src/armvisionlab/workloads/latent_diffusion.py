"""Text-to-image latent diffusion, written as an explicit loop.

A library pipeline call gives one number. Driving the components directly shows where the time
goes: text encoder, denoiser, scheduler and VAE decoder.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..config import Experiment
from . import architecture

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# Stable Diffusion's noise schedule, for the architectures that come without a settings file.
NOISE_SCHEDULE = {
    "_class_name": "DDIMScheduler",
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "set_alpha_to_one": False,
}
# The Diffusers pipeline forces these two settings, whatever the model's file says.
FORCED_BY_PIPELINE = {"steps_offset": 1, "clip_sample": False}


@dataclass
class Generation:
    image: torch.Tensor
    total_s: float
    components_s: dict[str, float]
    step_s: list[float]


class LatentDiffusion:
    def __init__(self, exp: Experiment) -> None:
        self.spec = exp.workload
        self.seed = exp.seed
        compiled = exp.runtime.backend == "executorch"
        # With a compiled denoiser, `dtype` describes the denoiser alone.
        name = (exp.runtime.pytorch_dtype or "float32") if compiled else exp.runtime.dtype
        self.dtype = DTYPES[name]
        self.text_encoder = self._load("text_encoder")
        self.vae = self._load("vae")
        self.unet = None if compiled else self._load("denoiser")
        self.program = None
        if compiled:
            from ..executorch_backend import Program, program_path

            self.program = Program(program_path(exp), exp.runtime.threads)
        self._read_settings()
        self.use(self.spec.prompt, exp.seed)

    def _load(self, name: str) -> Any:
        return architecture.load(self.spec, self.seed, name).to(device="cpu", dtype=self.dtype)

    def _read_settings(self) -> None:
        self._scheduler_config: dict[str, Any] = dict(NOISE_SCHEDULE)
        self._tokenizer: Any = None
        if self.spec.source != "pretrained":
            return

        from diffusers import DDIMScheduler
        from transformers import CLIPTokenizer

        pinned: dict[str, Any] = {"revision": self.spec.revision}
        model = self.spec.model_id
        self._tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer", **pinned)
        # Read through DDIM only to get the settings: each scheduler takes the ones it knows.
        self._scheduler_config = dict(
            DDIMScheduler.load_config(model, subfolder="scheduler", **pinned)
        )

    def use(self, prompt: str, seed: int) -> None:
        """Switch to this prompt and starting noise, without loading the model again."""
        self.seed = seed
        if self._tokenizer is None:  # random weights: the prompt is random as well
            gen = torch.Generator().manual_seed(seed)
            self._prompt_ids = torch.randint(0, 1000, (1, 77), generator=gen)
            self._empty_ids = torch.zeros_like(self._prompt_ids)
            return
        self._prompt_ids, self._empty_ids = self._tokenizer(
            [prompt, ""],
            padding="max_length",
            max_length=self._tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.split(1)

    def _scheduler(self) -> Any:
        import diffusers

        cls: Any = {
            "ddim": diffusers.DDIMScheduler,
            "euler": diffusers.EulerDiscreteScheduler,
            "dpmpp-2m": diffusers.DPMSolverMultistepScheduler,
        }[self.spec.scheduler]
        settings = cls.from_config(self._scheduler_config).config
        forced = {k: v for k, v in FORCED_BY_PIPELINE.items() if k in settings}
        scheduler = cls.from_config(settings, **forced)
        scheduler.set_timesteps(self.spec.steps)
        return scheduler

    def _denoise(self, noisy: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> Any:
        if self.program is None:
            assert self.unet is not None
            noisy, context = noisy.to(self.dtype), context.to(self.dtype)
            return self.unet(noisy, t, encoder_hidden_states=context, return_dict=False)[0]
        # A compiled denoiser takes one guidance branch at a time. Doing both at once would
        # double its largest buffers, the attention matrices.
        size = self.spec.batch_size
        branches = zip(torch.split(noisy, size), torch.split(context.float(), size), strict=True)
        return torch.cat([self.program(x, t, c) for x, c in branches])

    @torch.inference_mode()
    def generate(self, nudge: float = 0.0) -> Generation:
        """One batch of images. `nudge` scales the starting noise by 1 + nudge: with a value
        near rounding error, it shows how much of a difference between images means nothing.
        """
        spec = self.spec
        guided = spec.guidance_scale > 1.0
        scheduler = self._scheduler()
        # Fresh generator each call: every repeat does exactly the same work.
        noise = torch.randn(
            (spec.batch_size, self.vae.config.latent_channels, spec.height // 8, spec.width // 8),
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

        latents = noise * (1.0 + nudge) * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            t0 = time.perf_counter()
            model_in = scheduler.scale_model_input(torch.cat([latents] * (1 + guided)), t)
            t1 = time.perf_counter()
            predicted = self._denoise(model_in, t, context)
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
        def size(module: Any) -> int:
            return sum(p.numel() * p.element_size() for p in module.parameters())

        denoiser = size(self.unet) if self.program is None else self.program.file_bytes
        return {
            "text_encoder": size(self.text_encoder),
            "denoiser": denoiser,
            "vae": size(self.vae),
        }


def to_pixels(image: torch.Tensor) -> torch.Tensor:
    """The decoder's -1 to 1 range as 8-bit values."""
    return ((image.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).contiguous()


def image_digest(image: torch.Tensor) -> str:
    """Hash of the 8-bit image, so runs that should match can be checked for equality."""
    return hashlib.sha256(to_pixels(image).numpy().tobytes()).hexdigest()[:16]


def save_image(image: torch.Tensor, path: Path) -> None:
    """Save the first image of a batch."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_pixels(image)[0].permute(1, 2, 0).numpy()).save(path)
