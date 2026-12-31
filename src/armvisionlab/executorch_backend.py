"""Compile the denoiser with ExecuTorch and run it through XNNPACK.

This is the route Arm uses for its own published models. Only the denoiser is compiled: the
text encoder and VAE decoder stay in PyTorch, in FP32.

Compiling happens once, in a process of its own, and the program is kept in `models/`. The
processes that are timed only load it.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import struct
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from .config import ConfigError, Experiment
from .workloads import architecture

MODELS = Path("models")  # not committed: see .gitignore
RECIPE = 2  # raise this when programs are exported differently, so old files are not reused
# What PyTorch adds around softmax, so that a fully masked row gives zeros and not NaN.
GUARD = ("eq", "logical_not", "any", "full_like", "where")


def require() -> None:
    if importlib.util.find_spec("executorch") is None:
        raise ConfigError("ExecuTorch is not installed. Run: uv sync --group backends")


def program_path(exp: Experiment) -> Path:
    """Where this denoiser's program lives. Anything that changes the program changes the name."""
    w, r = exp.workload, exp.runtime
    identity = {
        "recipe": RECIPE,
        "model": [w.source, w.model_id, w.revision],
        "seed": exp.seed if w.source != "pretrained" else None,
        "shape": [w.batch_size, w.height, w.width],
        "precision": r.dtype,
        "softmax_guard": r.softmax_guard,
        "attention_dtype": r.attention_dtype,
        "versions": {p: version(p) for p in ("executorch", "torch", "torchao", "diffusers")},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    return MODELS / f"denoiser-{digest}.pte"


class _Denoiser(torch.nn.Module):
    """The UNet with tensors in and one tensor out, as an exported program needs."""

    def __init__(self, unet: Any) -> None:
        super().__init__()
        self.unet = unet

    def forward(self, noisy: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> Any:
        return self.unet(noisy, t, encoder_hidden_states=context, return_dict=False)[0]


@contextlib.contextmanager
def plain_softmax(dtype: torch.dtype = torch.float32) -> Iterator[None]:
    """Within this block, attention without a mask uses an ordinary softmax, computed in `dtype`.

    The scale goes on the queries, not on the scores. The scores are far larger, so scaling them
    costs more, and in FP16 they could overflow before they were scaled.

    ExecuTorch builds its own attention patterns while lowering, so this must wrap the export of
    the model and nothing else.
    """
    functional: Any = torch.nn.functional
    original = functional.scaled_dot_product_attention

    def attention(q: Any, k: Any, v: Any, attn_mask: Any = None, **options: Any) -> Any:
        scale = options.pop("scale", None) or 1 / math.sqrt(q.shape[-1])
        if attn_mask is not None or any(options.values()):
            return original(q, k, v, attn_mask=attn_mask, scale=scale, **options)
        q, k, v = (x if x.dtype == dtype else x.to(dtype) for x in (q * scale, k, v))
        out = torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v
        return out if out.dtype == torch.float32 else out.to(torch.float32)

    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original


def _example(exp: Experiment, context_size: int) -> tuple[torch.Tensor, ...]:
    w = exp.workload
    gen = torch.Generator().manual_seed(0)
    return (
        torch.randn(w.batch_size, 4, w.height // 8, w.width // 8, generator=gen),
        torch.tensor([500.0]),
        torch.randn(w.batch_size, 77, context_size, generator=gen),
    )


def compile_denoiser(exp: Experiment) -> dict[str, Any]:
    """Export, quantise if asked, lower to XNNPACK and save. Reuses an identical program."""
    path = program_path(exp)
    if not path.exists():
        unet = architecture.load(exp.workload, exp.seed, "denoiser")
        example = _example(exp, unet.config.cross_attention_dim)
        program = _lower(_Denoiser(unet).eval(), example, exp.runtime)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")  # an interrupted write never looks finished
        with partial.open("wb") as f:
            program.write_to_file(f)
        partial.rename(path)
    return {"file": path.name, "bytes": path.stat().st_size, "instructions": instructions(path)}


def _lower(module: torch.nn.Module, example: tuple[torch.Tensor, ...], runtime: Any) -> Any:
    from executorch.backends.xnnpack.partition.config.xnnpack_config import ConfigPrecisionType
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer,
        get_symmetric_quantization_config,
    )
    from executorch.backends.xnnpack.utils.configs import get_transform_passes
    from executorch.exir import to_edge_transform_and_lower
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    partitioners = [XnnpackPartitioner()]
    with torch.no_grad():
        half = runtime.attention_dtype == "float16"
        plain = plain_softmax(torch.float16 if half else torch.float32)
        with contextlib.nullcontext() if runtime.softmax_guard else plain:
            exported = torch.export.export(module, example)
        if runtime.dtype == "int8":
            # Arm's published recipe: symmetric per-channel weights, activation ranges found
            # at run time, for every convolution and linear layer.
            quantizer = XNNPACKQuantizer()
            quantizer.set_global(
                get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
            )
            prepared = prepare_pt2e(exported.module(), quantizer)
            prepared(*example)
            exported = torch.export.export(convert_pt2e(prepared), example)
            dynamic = ConfigPrecisionType.DYNAMIC_QUANT
            partitioners.insert(0, XnnpackPartitioner(config_precisions=dynamic, per_op_mode=True))
        lowered = to_edge_transform_and_lower(
            exported, partitioner=partitioners, transform_passes=get_transform_passes()
        )
        return lowered.to_executorch()


def instructions(path: Path) -> dict[str, dict[str, int]]:
    """What each method of a .pte file runs: calls into XNNPACK, and operators left outside it.

    Only the program at the front of the file is read, not the weights behind it.
    """
    from executorch.exir._serialize._flatbuffer import _program_flatbuffer_to_json

    with path.open("rb") as f:
        head = f.read(24)
        if head[8:12] != b"eh00":
            raise ValueError(f"{path} is not an ExecuTorch program with an extended header")
        size = struct.unpack_from("<Q", head, 16)[0]
        f.seek(0)
        program = json.loads(_program_flatbuffer_to_json(f.read(size)))
    methods = {}
    for plan in program["execution_plan"]:
        operators = [o["name"].removeprefix("aten::") for o in plan["operators"]]
        delegates = [d["id"] for d in plan["delegates"]]
        count: Counter[str] = Counter()
        for chain in plan["chains"]:
            for step in chain["instructions"]:
                args = step["instr_args"]
                if "op_index" in args:
                    count[operators[args["op_index"]]] += 1
                elif "delegate_index" in args:
                    count[delegates[args["delegate_index"]]] += 1
        methods[plan["name"]] = dict(count.most_common())
    return methods


class Program:
    """A compiled denoiser, ready to call."""

    def __init__(self, path: Path, threads: int) -> None:
        from executorch.extension.pybindings import portable_lib
        from executorch.runtime import Runtime

        portable_lib._unsafe_reset_threadpool(threads)
        self.file_bytes = path.stat().st_size
        self._program = Runtime.get().load_program(path)
        self._forward = self._program.load_method("forward")

    def __call__(self, noisy: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> Any:
        step = torch.as_tensor(t, dtype=torch.float32).reshape(1)
        return self._forward.execute([noisy.contiguous(), step, context.contiguous()])[0]


_PREFIXES = {
    "convolution": ("Convolution",),
    "linear": ("Fully Connected",),
    "attention": ("Batch Matrix Multiply", "Softmax", "Scaled Dot"),
    "softmax guard": tuple(f"native_call_{op}." for op in GUARD),
    "normalisation": ("native_call_native_group_norm", "native_call_native_layer_norm"),
    "activation": ("Sigmoid", "GELU", "Gelu", "HardSwish"),
    "elementwise": ("Multiply", "Add", "Subtract", "Divide", "native_call_mul", "native_call_add"),
    "data movement": (
        "Transpose",
        "Static Reshape",
        "Copy",
        "Convert",
        "Concatenate",
        "Split",
        "native_call_expand_copy",
        "native_call_split",
        "native_call_unsqueeze",
        "native_call_cat",
        "native_call__to_dim_order",
        "native_call_upsample",
    ),
}


def category(event: str) -> str:
    """Group a profiler event by what it does."""
    for name, prefixes in _PREFIXES.items():
        if event.startswith(prefixes):
            return name
    return "other"


def summarise_events(events: dict[str, tuple[int, float]], repeats: int) -> dict[str, Any]:
    """Seconds per call, by category and by operator, from raw (count, milliseconds) totals."""
    # These enclose other events. Counting them as well would count time twice.
    enclosing = ("Method::", "Program::", "DELEGATE_CALL", "OPERATOR_CALL")
    total = events["Method::execute"][1] / 1000 / repeats
    groups: dict[str, float] = defaultdict(float)
    operators = {}
    for name, (count, milliseconds) in events.items():
        if name.startswith(enclosing):
            continue
        seconds = milliseconds / 1000 / repeats
        groups[category(name)] += seconds
        operators[name] = {"calls": count / repeats, "self_s": seconds}
    groups["framework"] = total - sum(groups.values())
    return {
        "repeats": repeats,
        "self_s": {"denoiser": dict(sorted(groups.items(), key=lambda kv: -kv[1]))},
        "operators": dict(sorted(operators.items(), key=lambda kv: -kv[1]["self_s"])),
    }


def profile_file(
    path: Path, method: str, inputs: tuple[torch.Tensor, ...], threads: int, repeats: int
) -> dict[str, Any]:
    """Time per operator, including those inside XNNPACK, after one unrecorded call."""
    from executorch.devtools import Inspector
    from executorch.extension.pybindings import portable_lib

    portable_lib._unsafe_reset_threadpool(threads)
    module = portable_lib._load_for_executorch(str(path), enable_etdump=True)
    with tempfile.TemporaryDirectory() as folder:
        log = f"{folder}/events.etdp"
        module.run_method(method, inputs)
        module.write_etdump_result_to_file(log)  # writing also clears what was recorded
        for _ in range(repeats):
            module.run_method(method, inputs)
        module.write_etdump_result_to_file(log)
        blocks = Inspector(etdump_path=log).event_blocks
    events: dict[str, tuple[int, float]] = defaultdict(lambda: (0, 0.0))
    for block in blocks:
        for event in block.events:
            if event.perf_data:
                count, milliseconds = events[event.name]
                raw = event.perf_data.raw
                events[event.name] = (count + len(raw), milliseconds + sum(raw))
    return summarise_events(events, repeats)


def profile(exp: Experiment) -> dict[str, Any]:
    context = architecture.build_on_meta(exp.workload).denoiser.config.cross_attention_dim
    inputs = _example(exp, context)
    path, threads = program_path(exp), exp.runtime.threads
    return profile_file(path, "forward", inputs, threads, exp.protocol.repeats)
