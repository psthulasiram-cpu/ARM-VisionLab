from pathlib import Path

import pytest
import torch

from armvisionlab import config, executorch_backend, fidelity, runner
from armvisionlab.fidelity import signal_to_noise_db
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
            exp = experiment(dtype=dtype, softmax_guard=False, attention_dtype="float16")
            found[dtype, "half"] = (exp, executorch_backend.compile_denoiser(exp))
        yield found


def image(exp):
    return LatentDiffusion(exp).generate().image


def test_the_guard_is_exported_only_when_asked(programs):
    for (_, guard), (_, compiled) in programs.items():
        outside = compiled["instructions"]["forward"]
        assert all((op in outside) == (guard is True) for op in executorch_backend.GUARD)


def test_only_attention_runs_in_fp16_and_nothing_falls_out_of_xnnpack(programs):
    for dtype in ("float32", "int8"):
        exp, compiled = programs[dtype, "half"]
        assert compiled["instructions"] == programs[dtype, False][1]["instructions"]
        half = {op for op in executorch_backend.profile(exp)["operators"] if "F16" in op}
        assert half and all(
            op.startswith(("Batch Matrix Multiply", "Softmax", "Convert")) for op in half
        )


def test_single_call_errors_are_ranked_as_expected(programs):
    data = pytorch().to_dict()
    data["workload"].update(guidance_scale=7.5)
    reference = config.from_dict(data)
    names = {("float32", False): "full", ("float32", "half"): "half", ("int8", False): "int8"}
    names["int8", "half"] = "int8-half"
    data["runtime"]["dtype"] = "bfloat16"
    candidates = [reference, config.from_dict(data | {"name": "bf16"})]
    for key, name in names.items():
        changed = programs[key][0].to_dict() | {"name": name, "workload": data["workload"]}
        candidates.append(config.from_dict(changed))
    found = fidelity.compare(reference, candidates, every=2)
    assert found["steps_compared"] == [0, 2]
    guided = {n: v["median_db"]["guided"] for n, v in found["versions"].items()}
    assert guided[reference.name] is None  # identical
    assert guided["full"] > guided["half"] > guided["int8"] + 10
    assert guided["int8"] < guided["bf16"] < guided["full"]
    assert abs(guided["int8"] - guided["int8-half"]) < 3  # INT8's own error dominates


def test_parts_left_in_pytorch_can_use_bf16(programs):
    data = programs["float32", False][0].to_dict()
    data["runtime"]["pytorch_dtype"] = "bfloat16"
    model = LatentDiffusion(config.from_dict(data))
    assert next(model.vae.parameters()).dtype == torch.bfloat16
    assert signal_to_noise_db(image(pytorch()), model.generate().image) > 20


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
    assert len(paths) == 6
    exp = programs["int8", False][0]
    assert executorch_backend.program_path(exp.with_threads(1)) in paths


def test_profile_accounts_for_every_layer(programs):
    # Names and counts, not shares of time: a call lasts about 1 ms here, too short to time well.
    exp = programs["int8", True][0]
    result = executorch_backend.profile(exp)
    parts, operators = result["self_s"]["denoiser"], result["operators"]
    assert {"convolution", "linear", "attention", "softmax guard", "normalisation"} <= set(parts)
    assert parts["framework"] >= 0
    groups = {op: executorch_backend.category(op) for op in operators}
    small = ("Slice", "Depth To Space", "Exp", "Sine", "Cosine", "native_call_arange")
    assert [op for op, g in groups.items() if g == "other" and not op.startswith(small)] == []
    modules = architecture.load(exp.workload, exp.seed, "denoiser").modules()
    layers = [m for m in modules if isinstance(m, torch.nn.Conv2d | torch.nn.Linear)]
    timed = [op for op, g in groups.items() if g in ("convolution", "linear")]
    assert sum(operators[op]["calls"] for op in timed) == len(layers)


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


def test_error_check_refuses_versions_that_do_different_work():
    other = config.override(experiment(), ["workload.steps=9"])
    with pytest.raises(config.ConfigError, match="same work"):
        runner.run_error(pytorch(), [other], every=1)
