"""Count the arithmetic and data each operator needs, independently of any machine.

The model runs on PyTorch's "meta" device: shapes flow through, no numbers are computed.

- `flops` covers convolutions, matrix products and attention. One multiply-add is two FLOPs.
  Normalisation, activation and other elementwise work is NOT counted as FLOPs.
- `bytes` is every operand read once plus every result written once. It ignores caches, so it
  is neither a measurement nor a bound on DRAM traffic. Use it to compare operators.
- `attention_scores` is the size of every attention matrix: heads x queries x keys. It drives
  the cost of anything that handles the matrix one element at a time.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import flop_registry, sdpa_flop_count

from . import operators
from .config import ConfigError, Experiment
from .workloads.architecture import build_on_meta

Tally = dict[str, dict[str, int]]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def _tensor_bytes(tree: Any) -> int:
    seen: dict[int, int] = {}
    for leaf in tree_leaves(tree):
        if isinstance(leaf, torch.Tensor):
            seen[id(leaf)] = leaf.numel() * leaf.element_size()
    return sum(seen.values())


def _moves_no_data(func: Any) -> bool:
    """Views, in which the result aliases an input without writing to it."""
    if operators.base_name(str(func)) == "_unsafe_view":  # a view the schema does not declare
        return True
    returns = func._schema.returns
    return bool(returns) and all(
        r.alias_info is not None and not r.alias_info.is_write for r in returns
    )


class _Counter(TorchDispatchMode):  # type: ignore[no-untyped-call]
    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.tally: Tally = defaultdict(lambda: {"calls": 0, "flops": 0, "bytes": 0})
        self.attention_scores = 0
        self.paused = False

    def record(self, op: str, flops: int, data: int) -> None:
        entry = self.tally[op]
        entry["calls"] += 1
        entry["flops"] += int(flops)
        entry["bytes"] += data

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if not self.paused and not _moves_no_data(func):
            count = flop_registry.get(func._overloadpacket)
            flops = count(*args, **kwargs, out_val=out) if count else 0
            name = operators.base_name(str(func))
            data = _tensor_bytes((args, kwargs)) + _tensor_bytes(out)
            if name == "embedding":  # reads the chosen rows, not the whole table
                data = 2 * _tensor_bytes(out)
            self.record(name, flops, data)
        return out


class _WholeAttention(TorchFunctionMode):
    """Count attention as one operator.

    On the meta device PyTorch splits attention into steps that store the full attention
    matrix. Real CPU kernels work in blocks and never store it, so counting the steps would
    invent hundreds of megabytes of traffic.
    """

    def __init__(self, counter: _Counter) -> None:
        super().__init__()
        self.counter = counter

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if func is not torch.nn.functional.scaled_dot_product_attention:
            return func(*args, **kwargs)
        named = dict(zip(("query", "key", "value"), args[:3], strict=False)) | kwargs
        q, k, v = (named[n] for n in ("query", "key", "value"))
        self.counter.paused = True
        try:
            out = func(*args, **kwargs)
        finally:
            self.counter.paused = False
        flops = sdpa_flop_count(q.shape, k.shape, v.shape)  # type: ignore[no-untyped-call]
        name = "scaled_dot_product_attention"
        self.counter.record(name, flops, _tensor_bytes((q, k, v)) + _tensor_bytes(out))
        self.counter.attention_scores += q.shape[:-1].numel() * k.shape[-2]
        return out


def _count(call: Callable[[], Any]) -> _Counter:
    counter = _Counter()
    # Not inference_mode: there, composite operators reach the counter whole, so a linear layer
    # would show no arithmetic and switched-off dropout would look like work.
    with torch.no_grad(), counter, _WholeAttention(counter):
        call()
    return counter


def by_category(tally: Tally) -> Tally:
    out: Tally = {c: {"calls": 0, "flops": 0, "bytes": 0} for c in operators.CATEGORIES}
    for op, entry in tally.items():
        for key, value in entry.items():
            out[operators.category(op)][key] += value
    return {c: e for c, e in out.items() if e["calls"]}


def count(exp: Experiment) -> dict[str, Any]:
    """Operator counts for one call of each component, and how often each is called."""
    if exp.runtime.dtype not in DTYPES:
        raise ConfigError(f"count: {exp.runtime.dtype} is not supported; count the FP32 model")
    spec, dtype = exp.workload, DTYPES[exp.runtime.dtype]
    parts = build_on_meta(spec)
    for module in parts:
        module.to(dtype=dtype)
    batch = spec.batch_size * (2 if spec.guidance_scale > 1.0 else 1)
    latent = (spec.height // 8, spec.width // 8)

    def meta(*shape: int, kind: torch.dtype = dtype) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=kind)

    unet, vae = parts.denoiser, parts.vae
    ids = meta(batch, 77, kind=torch.long)
    context = meta(batch, 77, unet.config.cross_attention_dim)
    noisy = meta(batch, unet.config.in_channels, *latent)
    step = torch.empty((), device="meta", dtype=torch.long)
    decoded = meta(spec.batch_size, vae.config.latent_channels, *latent)

    calls: dict[str, tuple[Callable[[], Any], int]] = {
        "text_encoder": (lambda: parts.text_encoder(ids), 1),
        "denoiser": (lambda: unet(noisy, step, encoder_hidden_states=context), spec.steps),
        "vae_decoder": (lambda: vae.decode(decoded), 1),
    }
    components = {}
    for name, (call, times) in calls.items():
        counter = _count(call)
        tally = dict(counter.tally)
        components[name] = {
            "calls_per_image_batch": times,
            "flops": sum(e["flops"] for e in tally.values()),
            "bytes": sum(e["bytes"] for e in tally.values()),
            "attention_scores": counter.attention_scores,
            "categories": by_category(tally),
            "operators": dict(sorted(tally.items(), key=lambda kv: -kv[1]["bytes"])),
        }
    return {
        "name": exp.name,
        "config_hash": exp.config_hash,
        "config": exp.to_dict(),
        "parameters": {
            "text_encoder": sum(p.numel() for p in parts.text_encoder.parameters()),
            "denoiser": sum(p.numel() for p in unet.parameters()),
            "vae": sum(p.numel() for p in vae.parameters()),
        },
        "components": components,
    }
