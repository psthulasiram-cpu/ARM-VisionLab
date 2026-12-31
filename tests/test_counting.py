import pytest

from armvisionlab import config, counting, operators
from armvisionlab.workloads import architecture

BASE = {
    "name": "t",
    "seed": 0,
    "workload": {
        "source": "random-sd15",
        "height": 512,
        "width": 512,
        "steps": 20,
        "guidance_scale": 7.5,
    },
    "runtime": {"threads": 1},
    "protocol": {"processes": 1, "warmup": 0, "repeats": 1},
}


def count(dtype="float32", **workload):
    data = {**BASE, "workload": {**BASE["workload"], **workload}}
    data["runtime"] = {"threads": 1, "dtype": dtype}
    return counting.count(config.from_dict(data))


@pytest.fixture(scope="module")
def sd15():
    return count()


def test_architecture_has_sd15s_parameter_counts(sd15):
    assert sd15["parameters"] == {
        "text_encoder": 123_060_480,
        "denoiser": 859_520_964,
        "vae": 83_653_863,
    }


def test_convolution_matches_hand_arithmetic():
    import torch

    conv = torch.nn.Conv2d(4, 8, 3, padding=1, bias=False, device="meta")
    tally = counting._count(lambda: conv(torch.empty(1, 4, 16, 16, device="meta"))).tally
    entry = tally["convolution"]
    assert entry["flops"] == 2 * (16 * 16) * (3 * 3) * 4 * 8
    assert entry["bytes"] == 4 * (4 * 256 + 8 * 256 + 4 * 8 * 9)


def test_attention_is_one_operator_without_a_stored_attention_matrix():
    import torch

    x = torch.empty(1, 2, 100, 8, device="meta")
    sdpa = torch.nn.functional.scaled_dot_product_attention
    tally = counting._count(lambda: sdpa(x, x + 0, x + 1)).tally
    entry = tally["scaled_dot_product_attention"]
    assert "bmm" not in tally
    assert "softmax" not in tally
    assert entry["flops"] == 2 * (2 * 2 * 100 * 100 * 8)
    assert entry["bytes"] == 4 * 4 * (2 * 100 * 8)


def test_attention_scores_match_hand_arithmetic():
    # Tiny-SD's denoiser has three transformer blocks at each of three resolutions. Each has
    # eight heads, one self-attention and one attention over the 77 prompt tokens.
    tiny = count(source="random-tiny-sd", guidance_scale=1.0)["components"]
    expected = sum(3 * 8 * (n * n + n * 77) for n in (64 * 64, 32 * 32, 16 * 16))
    assert tiny["denoiser"]["attention_scores"] == expected
    assert tiny["vae_decoder"]["attention_scores"] == (64 * 64) ** 2


def test_int8_is_refused_and_not_miscounted():
    data = {**BASE, "runtime": {"threads": 1, "backend": "executorch", "dtype": "int8"}}
    data["runtime"]["softmax_guard"] = True
    with pytest.raises(config.ConfigError, match="count the FP32 model"):
        counting.count(config.from_dict(data))


def test_total_agrees_with_pytorchs_own_counter(sd15):
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    unet = architecture.build_on_meta(config.from_dict(BASE).workload).denoiser
    noisy = torch.empty(2, 4, 64, 64, device="meta")
    context = torch.empty(2, 77, 768, device="meta")
    step = torch.empty((), device="meta", dtype=torch.long)
    with torch.no_grad(), FlopCounterMode(display=False) as reference:
        unet(noisy, step, encoder_hidden_states=context)
    assert sd15["components"]["denoiser"]["flops"] == reference.get_total_flops()


def test_switched_off_dropout_is_not_work(sd15):
    for part in sd15["components"].values():
        assert not any("dropout" in op or "view" in op for op in part["operators"])


def test_guidance_doubles_the_denoiser_but_not_the_decoder(sd15):
    plain = count(guidance_scale=1.0)
    for name, factor in (("denoiser", 2), ("vae_decoder", 1)):
        assert sd15["components"][name]["flops"] == factor * plain["components"][name]["flops"]


def test_precision_changes_bytes_and_not_flops(sd15):
    half = count("bfloat16")["components"]["vae_decoder"]
    full = sd15["components"]["vae_decoder"]
    assert half["flops"] == full["flops"]
    assert half["bytes"] == pytest.approx(full["bytes"] / 2, rel=0.01)


def test_almost_nothing_is_uncategorised(sd15):
    for part in sd15["components"].values():
        assert part["categories"].get("other", {"bytes": 0})["bytes"] < 0.01 * part["bytes"]
        assert set(part["categories"]) <= set(operators.CATEGORIES)


@pytest.mark.parametrize("name", ["aten::addmm", "aten.addmm.default"])
def test_operator_names(name):
    assert operators.category(name) == "linear"


def test_thread_sweep_names_stay_distinct():
    exp = config.from_dict(BASE)
    a, b = exp.with_threads(1), exp.with_threads(8)
    assert (a.name, b.name) == ("t-t1", "t-t8")
    assert a.config_hash != b.config_hash
    with pytest.raises(config.ConfigError):
        exp.with_threads(0)
