"""The model under test must be the model it claims to be, run the way its authors run it."""

from pathlib import Path

import pytest
import torch

from armvisionlab import config
from armvisionlab.workloads import architecture
from armvisionlab.workloads.latent_diffusion import LatentDiffusion

SMOKE = Path(__file__).parents[1] / "configs" / "smoke-fp32.yaml"


def experiment(**workload):
    data = config.load(SMOKE).to_dict()
    data["workload"].update(workload)
    return config.from_dict(data)


@pytest.mark.parametrize("guidance", [1.0, 7.5])
@pytest.mark.parametrize("scheduler", config.SCHEDULERS)
def test_same_image_as_the_diffusers_pipeline(scheduler, guidance):
    from diffusers import StableDiffusionPipeline

    exp = experiment(scheduler=scheduler, guidance_scale=guidance, steps=4)
    model = LatentDiffusion(exp)
    noise = torch.randn((1, 4, 8, 8), generator=torch.Generator().manual_seed(exp.seed))
    reference = StableDiffusionPipeline(
        vae=model.vae,
        text_encoder=model.text_encoder,
        tokenizer=None,
        unet=model.unet,
        scheduler=model._scheduler(),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    reference.set_progress_bar_config(disable=True)
    with torch.no_grad():
        expected = reference(
            prompt_embeds=model.text_encoder(model._prompt_ids)[0],
            negative_prompt_embeds=model.text_encoder(model._empty_ids)[0],
            latents=noise,
            num_inference_steps=exp.workload.steps,
            guidance_scale=guidance,
            output_type="pt",
        ).images
    ours = (model.generate().image / 2 + 0.5).clamp(0, 1)
    assert torch.allclose(ours, expected, atol=1e-5)


def test_weights_lose_the_memory_layout_of_their_checkpoint():
    conv = torch.nn.Conv2d(8, 16, kernel_size=1)
    channels_last = conv.weight.data.as_strided((16, 8, 1, 1), (8, 1, 8, 8))
    conv.weight.data = channels_last
    x = torch.randn(1, 8, 4, 4)
    before = conv(x)
    assert conv.weight.is_contiguous()  # the usual check sees nothing wrong...
    assert not before.is_contiguous()  # ...but the output has changed layout

    architecture.standard_form(conv)
    assert conv.weight.stride() == torch.empty(16, 8, 1, 1).stride()
    assert conv(x).is_contiguous()
    assert torch.allclose(conv(x), before, atol=1e-6)
