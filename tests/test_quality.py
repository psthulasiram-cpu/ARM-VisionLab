import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from armvisionlab import config, quality, runner
from armvisionlab.workloads.latent_diffusion import LatentDiffusion, image_digest

ROOT = Path(__file__).parents[1]
PROMPTS = ROOT / "prompts" / "coco-val2014.tsv"


@pytest.fixture(scope="module")
def smoke():
    return config.load(ROOT / "configs" / "smoke-fp32.yaml")


def test_prompt_rows():
    rows = quality.read_prompts(PROMPTS, "1-24")
    assert len(rows) == 24
    assert rows[4] == quality.read_prompts(PROMPTS, "5")[0]
    everything = quality.read_prompts(PROMPTS, "1-500")
    assert len({number for number, _ in everything}) == 500
    assert all(prompt == " ".join(prompt.split()) and prompt for _, prompt in everything)
    for rows in ("0-3", "3-2", "499-501", "a-b", "-3"):
        with pytest.raises(quality.QualityError, match="rows"):
            quality.read_prompts(PROMPTS, rows)


def test_switching_prompts_leaves_nothing_behind(smoke):
    model = LatentDiffusion(smoke)
    first = image_digest(model.generate().image)
    model.use("another prompt", seed=7)
    assert image_digest(model.generate().image) != first
    model.use(smoke.workload.prompt, seed=smoke.seed)
    assert image_digest(model.generate().image) == first


@pytest.mark.slow
def test_gallery_saves_the_images_it_describes(smoke, tmp_path):
    folder = tmp_path / "a"
    record = runner.run_gallery(smoke, [(0, "x"), (7, "y")], folder)
    assert json.loads((folder / "record.json").read_text()) == record
    assert record["evidence"] == "random-weights"
    loaded, pixels = quality._load(folder)
    assert loaded == record
    for image, saved in zip(record["result"]["images"], pixels, strict=True):
        assert image["image_sha256"] == image_digest(saved.float()[None] / 127.5 - 1)
    with pytest.raises(FileExistsError):
        runner.run_gallery(smoke, [(0, "x")], folder)


def test_a_gallery_needs_one_image_per_prompt(smoke, tmp_path):
    two = config.override(smoke, ["workload.batch_size=2"])
    with pytest.raises(config.ConfigError, match="batch_size 1"):
        runner.run_gallery(two, [(0, "x")], tmp_path / "a")


def test_machine_load_matters_for_timings_only(smoke):
    trained = config.override(
        smoke,
        ["workload.source=pretrained", "workload.model_id=a/b", f"workload.revision={'a' * 40}"],
    )
    arm, ci = {"platform_class": "arm-linux"}, {"ci": True, "git_commit": "c", "git_dirty": False}
    assert runner.evidence_class(trained, arm, ci) == "ci-smoke"
    assert runner.evidence_class(trained, arm, ci, timed=False) == "measurement"
    dirty = ci | {"git_dirty": True}
    assert runner.evidence_class(trained, arm, dirty, timed=False) == "uncommitted-code"


def test_psnr():
    grey = torch.full((3, 8, 8), 100, dtype=torch.uint8)
    assert quality.psnr_db(grey, grey) is None
    assert quality.psnr_db(grey, grey + 1) == pytest.approx(48.13, abs=0.01)
    assert quality.psnr_db(grey, grey - 1) == pytest.approx(48.13, abs=0.01)  # no wrap-around


def test_agreement_pairs_each_image_with_its_own_prompt():
    from transformers import CLIPConfig, CLIPModel

    torch.manual_seed(0)
    shape = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1}
    shape["num_attention_heads"] = 2
    text = shape | {"vocab_size": 50, "bos_token_id": 48, "eos_token_id": 49}
    vision = shape | {"image_size": 16, "patch_size": 8}
    model = CLIPModel(CLIPConfig(text_config=text, vision_config=vision, projection_dim=8)).eval()
    ids = torch.tensor([[48, 1, 49], [48, 2, 49], [48, 3, 49]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    inputs["pixel_values"] = torch.randn(3, 3, 16, 16)
    own, other = quality.agreement(model, inputs)
    with torch.no_grad():
        table = model(**inputs).logits_per_image
    assert own == pytest.approx(table.diagonal().tolist(), abs=1e-5)
    assert other == pytest.approx([float(table[i, (i + 1) % 3]) for i in range(3)], abs=1e-5)


def test_lpips_grows_with_damage(monkeypatch):
    pytest.importorskip("torchmetrics")
    from torchmetrics.functional.image import lpips as library

    torch.manual_seed(0)
    real = library._get_tv_model_features  # the trained network would have to be downloaded
    monkeypatch.setattr(library, "_get_tv_model_features", lambda net, pretrained: real(net))
    monkeypatch.setattr(quality, "_lpips_network", quality._lpips_network.__wrapped__)
    weights = quality._lpips_network().lin4.model[1].weight  # these come with the package
    assert weights.min() >= 0 and float(weights.max()) > 0.1
    image = torch.randint(60, 190, (3, 64, 64))
    noise = torch.randn(3, 64, 64)
    damaged = torch.stack([image + (k * noise).round().long() for k in (0, 10, 40)])
    found = quality.lpips(image.expand(3, -1, -1, -1), damaged)
    assert found[0] == pytest.approx(0, abs=1e-6)
    assert found[0] < found[1] < found[2]


def gallery(folder, prompts, shade):
    folder.mkdir()
    images = [{"id": n, "prompt": p} for n, p in prompts]
    (folder / "record.json").write_text(json.dumps({"result": {"images": images}}))
    for n, _ in prompts:
        Image.fromarray(np.full((8, 8, 3), shade + n, np.uint8)).save(folder / f"{n}.png")
    return folder


def test_score_compares_the_same_prompts(tmp_path, monkeypatch):
    def judge(_, galleries):
        return {
            name: {"own_prompt": pixels.float().mean((1, 2, 3)).tolist()}
            for name, (_, pixels) in galleries.items()
        }

    monkeypatch.setattr(quality, "_judge", judge)
    monkeypatch.setattr(quality, "lpips", lambda a, b: (b.float() - a).mean((1, 2, 3)).tolist())
    prompts = [(1, "one"), (2, "two")]
    a, b = gallery(tmp_path / "a", prompts, 10), gallery(tmp_path / "b", prompts, 13)
    first, second = quality.score([a, b], ["a"])
    assert (first["gallery"], first["distance"]) == ("a", {})
    assert second["scores"]["pickscore"]["own_prompt"] == [14.0, 15.0]
    assert second["distance"]["a"]["lpips"] == [3.0, 3.0]
    other = gallery(tmp_path / "c", [(1, "one"), (2, "changed")], 10)
    with pytest.raises(quality.QualityError, match="different prompts"):
        quality.score([a, other], ["a"])
    with pytest.raises(quality.QualityError, match="not among the folders: z"):
        quality.score([a, b], ["z"])


def test_scorers_are_pinned():
    for scorer in quality.SCORERS.values():
        assert len(scorer.revision) == len(scorer.processor_revision) == 40
