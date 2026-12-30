"""Group low-level operators into the categories the analysis reasons about."""

from __future__ import annotations

_GROUPS = {
    "convolution": (
        "convolution",
        "_convolution",
        "conv2d",
        "mkldnn_convolution",
        "thnn_conv2d",
        "_slow_conv2d_forward",
        "_nnpack_spatial_convolution",
        "_conv_depthwise2d",
    ),
    "linear": ("linear", "addmm", "mm", "mkldnn_linear", "_mkldnn_linear"),
    "attention": (
        "scaled_dot_product_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "bmm",
        "baddbmm",
        "softmax",
        "_softmax",
        "matmul",
    ),
    "normalisation": (
        "group_norm",
        "native_group_norm",
        "layer_norm",
        "native_layer_norm",
    ),
    "activation": ("silu", "silu_", "gelu", "sigmoid", "relu"),
    "elementwise": (
        "add",
        "add_",
        "sub",
        "mul",
        "mul_",
        "div",
        "div_",
        "pow",
        "exp",
        "sin",
        "cos",
        "neg",
        "clamp",
    ),
    "data movement": (
        "copy_",
        "_to_copy",
        "to",
        "clone",
        "contiguous",
        "cat",
        "stack",
        "index_select",
        "embedding",
        "upsample_nearest2d",
        "constant_pad_nd",
        "pad",
    ),
}
_CATEGORY = {op: group for group, ops in _GROUPS.items() for op in ops}
CATEGORIES = (*_GROUPS, "other")
# The categories INT8 kernels can speed up. Everything else stays in floating point.
MATRIX = ("convolution", "linear", "attention")


def base_name(op: str) -> str:
    """'aten::addmm' and 'aten.addmm.default' both become 'addmm'."""
    parts = op.replace("::", ".").split(".")
    return parts[1] if len(parts) > 1 else parts[0]


def category(op: str) -> str:
    return _CATEGORY.get(base_name(op), "other")
