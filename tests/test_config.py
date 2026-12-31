import copy
import json
from pathlib import Path

import pytest

from armvisionlab import config

ROOT = Path(__file__).parents[1]
BASE = {
    "name": "t",
    "seed": 0,
    "workload": {
        "source": "random-mini",
        "height": 64,
        "width": 64,
        "steps": 2,
        "guidance_scale": 7.5,
    },
    "runtime": {"threads": 1},
    "protocol": {"processes": 1, "warmup": 0, "repeats": 1},
}


def changed(section, **values):
    data = copy.deepcopy(BASE)
    (data if section is None else data[section]).update(values)
    return data


@pytest.mark.parametrize(
    "path",
    sorted(p for p in ROOT.glob("configs/**/*.yaml") if "template" not in p.name),
    ids=lambda p: p.name,
)
def test_shipped_configs_are_valid(path):
    assert config.load(path).name == path.stem


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("runtime", {"thread": 4}, "unknown key"),
        ("runtime", {"threads": True}, "expected int"),
        ("runtime", {"threads": "4"}, "expected int"),
        ("runtime", {"dtype": "int8"}, "not one of"),
        ("runtime", {"backend": "tflite"}, "not one of"),
        ("runtime", {"backend": "executorch", "dtype": "bfloat16"}, "not one of"),
        ("runtime", {"backend": "executorch", "dtype": "int8"}, "softmax_guard"),
        ("runtime", {"softmax_guard": True}, "softmax_guard"),
        ("runtime", {"softmax_guard": 1}, "expected bool"),
        ("runtime", {"attention_dtype": "float16"}, "softmax_guard: false"),
        ("runtime", {"pytorch_dtype": "bfloat16"}, "only with executorch"),
        ("workload", {"height": 65}, "divide by 8"),
        ("workload", {"steps": 0}, "must be >= 1"),
        ("protocol", {"repeats": 0}, "must be >= 1"),
    ],
)
def test_bad_values_are_rejected(section, values, message):
    with pytest.raises(config.ConfigError, match=message):
        config.from_dict(changed(section, **values))


@pytest.mark.parametrize("revision", [None, "main", "FILL_IN", "a" * 39])
def test_pretrained_models_must_be_pinned(revision):
    data = changed("workload", source="pretrained", model_id="org/model", revision=revision)
    with pytest.raises(config.ConfigError, match="40-character commit"):
        config.from_dict(data)


def test_an_option_that_does_not_apply_leaves_the_hash_alone():
    exp = config.from_dict(BASE)
    condition = json.dumps(exp.to_dict()["runtime"])
    assert "softmax_guard" in condition  # recorded in full...
    without = {k: v for k, v in exp.to_dict()["runtime"].items() if v is not None}
    data = copy.deepcopy(exp.to_dict())
    data["runtime"] = without
    assert config.from_dict(data).config_hash == exp.config_hash  # ...but not part of the name


def test_hash_tracks_the_condition_and_not_the_protocol():
    base = config.from_dict(BASE).config_hash
    assert config.from_dict(changed(None, name="other")).config_hash == base
    assert config.from_dict(changed("protocol", repeats=9)).config_hash == base
    assert config.from_dict(changed("runtime", threads=2)).config_hash != base
    assert config.from_dict(changed("workload", steps=3)).config_hash != base


def test_override_changes_one_value_and_is_checked():
    exp = config.from_dict(BASE)
    changed_exp = config.override(exp, ["workload.steps=25", "workload.guidance_scale=1.0"])
    assert (changed_exp.workload.steps, changed_exp.workload.guidance_scale) == (25, 1.0)
    assert changed_exp.config_hash != exp.config_hash
    for bad in ("steps=3", "workload.step=3", "workload.steps", "workload.steps=none at all"):
        with pytest.raises(config.ConfigError):
            config.override(exp, [bad])
