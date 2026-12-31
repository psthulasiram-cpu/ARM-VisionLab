from pathlib import Path

import pytest
import torch

from armvisionlab import config, executorch_backend
from armvisionlab.workloads import architecture
from armvisionlab.workloads.latent_diffusion import LatentDiffusion

pytest.importorskip("executorch")
SMOKE = Path(__file__).parents[1] / "configs" / "smoke-executorch-int8.yaml"


def experiment(**runtime):
    data = config.load(SMOKE).to_dict()
    data["runtime"].update(runtime)
    return config.from_dict(data)


def pytorch():
    return experiment(backend="pytorch-eager", dtype="float32", softmax_guard=None)


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    """Every version of the miniature denoiser, compiled once."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("compiled"))
        found = {}
        for dtype in ("float32", "int8"):
            for guard in (True, False):
                exp = experiment(dtype=dtype, softmax_guard=guard)
                found[dtype, guard] = (exp, executorch_backend.compile_denoiser(exp))
        yield found


def image(exp):
    return LatentDiffusion(exp).generate().image


def signal_to_noise_db(reference, other):
    return 10 * torch.log10(reference.pow(2).mean() / (reference - other).pow(2).mean())


def test_the_guard_is_exported_only_when_asked(programs):
    for (_, guard), (_, compiled) in programs.items():
        outside = compiled["instructions"]["forward"]
        assert all((op in outside) == guard for op in executorch_backend.GUARD)


def call(exp):
    """One denoiser call on the example inputs."""
    unet = architecture.load(exp.workload, exp.seed, "denoiser")
    inputs = executorch_backend._example(exp, unet.config.cross_attention_dim)
    program = executorch_backend.Program(executorch_backend.program_path(exp), threads=2)
    return unet, inputs, program(*inputs)


def test_removing_the_guard_does_not_change_the_result(programs):
    with_guard, without = (image(programs["float32", g][0]) for g in (True, False))
    assert signal_to_noise_db(with_guard, without) > 80
    # INT8 finds its scales at run time, so a rounding difference can shift a whole tensor by
    # its own quantisation error. Only a difference larger than that error would mean anything.
    with_guard, without = (call(programs["int8", g][0])[2] for g in (True, False))
    assert torch.equal(with_guard, without) or signal_to_noise_db(with_guard, without) > 25


def test_int8_amplifies_a_nudge_that_fp32_ignores(programs):
    """The reason INT8 images need a control before a difference between them means anything."""
    found = {}
    for dtype in ("float32", "int8"):
        data = programs[dtype, False][0].to_dict()
        data["workload"].update(steps=10, guidance_scale=7.5)
        model = LatentDiffusion(config.from_dict(data))
        found[dtype] = signal_to_noise_db(model.generate().image, model.generate(1e-6).image)
    assert found["float32"] > 80 > found["int8"]


def test_compiled_fp32_matches_pytorch_with_guidance(programs):
    # Also fails if the second guidance branch overwrites the first one's output.
    expected = image(pytorch())
    assert signal_to_noise_db(expected, image(programs["float32", True][0])) > 60


def test_int8_is_close_and_really_quantised(programs):
    # One call, not a whole image: guidance and repeated steps multiply small differences.
    exp, compiled = programs["int8", False]
    unet, (noisy, t, context), result = call(exp)
    with torch.no_grad():
        expected = unet(noisy, t, encoder_hidden_states=context).sample
    assert signal_to_noise_db(expected, result) > 20
    assert compiled["bytes"] < 0.6 * programs["float32", False][1]["bytes"]


def test_an_identical_program_is_reused_and_a_different_one_is_not(programs):
    paths = {executorch_backend.program_path(exp) for exp, _ in programs.values()}
    assert len(paths) == 4
    exp = programs["int8", False][0]
    assert executorch_backend.program_path(exp.with_threads(1)) in paths


def test_profile_accounts_for_the_whole_call(programs):
    result = executorch_backend.profile(programs["int8", True][0])
    parts = result["self_s"]["denoiser"]
    assert {"convolution", "linear", "attention", "softmax guard", "normalisation"} <= set(parts)
    assert parts.get("other", 0) < 0.02 * sum(parts.values())
    assert 0 <= parts["framework"] < 0.6 * sum(parts.values())


def test_enclosing_events_are_not_counted_twice():
    events = {
        "Method::execute": (2, 20.0),
        "DELEGATE_CALL": (4, 12.0),
        "OPERATOR_CALL": (2, 7.0),
        "Convolution (NHWC, F32) IGEMM #1": (4, 12.0),
        "native_call_where.self_out": (2, 6.0),
    }
    out = executorch_backend.summarise_events(events, repeats=2)["self_s"]["denoiser"]
    assert out == pytest.approx({"convolution": 0.006, "softmax guard": 0.003, "framework": 0.001})


def test_masked_attention_keeps_pytorchs_rule():
    q = torch.randn(1, 2, 5, 4)
    mask = torch.zeros(5, 5, dtype=torch.bool)
    attention = torch.nn.functional.scaled_dot_product_attention
    expected = attention(q, q, q, attn_mask=mask)
    with executorch_backend.plain_softmax():
        inside = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        plain = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    assert torch.equal(inside, expected)
    assert torch.allclose(plain, attention(q, q, q), atol=1e-6)
    assert torch.nn.functional.scaled_dot_product_attention is attention


def test_tiny_sd_has_the_parameter_count_arm_publishes():
    data = pytorch().to_dict()
    data["workload"].update(source="random-tiny-sd", height=512, width=512)
    parts = architecture.build_on_meta(config.from_dict(data).workload)
    assert sum(p.numel() for p in parts.denoiser.parameters()) == 323_384_964
