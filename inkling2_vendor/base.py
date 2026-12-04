# Vendored from jundot/mlx-lm@e2b5bbd3 (the base of ml-explore/mlx-lm#2086), MIT, ml-explore/mlx-lm: the pieces of
# mlx_lm/layers/moe.py, layers/distributed.py, kernels/common.py, kernels/expert_routing.py and utils.py that the
# inkling2 package imports and mlx-lm 0.31.3 lacks, verbatim; load_model at the end is ours.
# Copyright © 2023-2026 Apple Inc.

import math
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


# mlx_lm/layers/moe.py


def _gather_sort(x, indices):
    *_, M = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // M], indices[order], inv_order


def _scatter_unsort(x, inv_order, shape=None):
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


def _quantize_experts(w, *, group_size, bits, mode):
    """Quantize each expert with its own nvfp4 tensor scale."""
    if mode != "nvfp4":
        raise ValueError(f"A global scale needs 'nvfp4' mode, got '{mode}'.")
    gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
    qs = [
        mx.quantize(w[e], group_size, bits, mode=mode, global_scale=gs[e])
        for e in range(w.shape[0])
    ]
    return mx.stack([q for q, _ in qs]), mx.stack([s for _, s in qs]), gs


class QuantizedSwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bias: bool = True,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ):
        super().__init__()

        self.group_size = group_size
        self.bits = bits
        self.mode = mode

        scale = math.sqrt(1 / input_dims)
        weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )
        self._quantize(weight, global_scale)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        # Freeze this model's parameters
        self.freeze()

    def _quantize(self, weight, global_scale=False):
        if global_scale:
            self.weight, self.scales, self.global_scale = _quantize_experts(
                weight, group_size=self.group_size, bits=self.bits, mode=self.mode
            )
            self.biases = None
        else:
            self.weight, self.scales, *biases = mx.quantize(
                weight, self.group_size, self.bits, mode=self.mode
            )
            self.biases = biases[0] if biases else None
            self.global_scale = None

    @property
    def input_dims(self):
        return self.scales.shape[2] * self.group_size

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            global_scale=self.global_scale,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x


class SwitchLinear(nn.Module):
    def __init__(
        self, input_dims: int, output_dims: int, num_experts: int, bias: bool = True
    ):
        super().__init__()
        scale = math.sqrt(1 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )

        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

    @property
    def input_dims(self):
        return self.weight.shape[2]

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_mm(
            x,
            self["weight"].swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x

    def to_quantized(
        self,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ):
        num_experts, output_dims, input_dims = self.weight.shape
        ql = QuantizedSwitchLinear(
            input_dims,
            output_dims,
            num_experts,
            False,
            group_size,
            bits,
            mode=mode,
        )
        ql._quantize(self.weight, global_scale)

        if "bias" in self:
            ql.bias = self.bias
        return ql


# mlx_lm/layers/distributed.py


def gather_last_axis(x: mx.array, group: mx.distributed.Group) -> mx.array:
    """Gather the last axis of ``x``, which is split across ``group``."""
    n, size = group.size(), x.shape[-1]
    parts = mx.distributed.all_gather(x.reshape(-1, size), group=group)
    # (ranks * rows, size) to (rows, ranks * size), in rank order.
    parts = parts.reshape(n, -1, size).transpose(1, 0, 2)
    return parts.reshape(*x.shape[:-1], n * size)


class PipelineMixin:
    def __init__(self):
        super().__init__()
        self.pipeline_rank = 0
        self.pipeline_size = 1
        self.start_idx = 0
        self.end_idx = None

    @property
    def pipeline_layers(self):
        return self.layers[self.start_idx : self.end_idx]

    def pipeline(self, group, split=None):
        # Split layers in reverse so rank=0 gets the last layers and
        # rank=pipeline_size-1 gets the first
        self.pipeline_rank = group.rank()
        self.pipeline_size = group.size()
        if split is None:
            # Even split; the low ranks get the extra layers.
            base, extra = divmod(len(self.layers), self.pipeline_size)
            split = [base + (1 if r < extra else 0) for r in range(self.pipeline_size)]
        if len(split) != self.pipeline_size:
            raise ValueError(
                f"split has {len(split)} entries for group size {self.pipeline_size}"
            )
        if any(s <= 0 for s in split) or sum(split) != len(self.layers):
            raise ValueError(
                f"split {split} must be positive and sum to {len(self.layers)} layers"
            )
        # Rank r runs the layers after the layers of ranks r+1 ... size-1.
        self.start_idx = sum(split[self.pipeline_rank + 1 :])
        self.end_idx = self.start_idx + split[self.pipeline_rank]
        self.layers = self.layers[: self.end_idx]
        # Keep the layer numbers the same for model loading
        self.layers[: self.start_idx] = [None] * self.start_idx


# mlx_lm/kernels/common.py


@lru_cache
def scalar(value: float, dtype: mx.Dtype = mx.float32) -> mx.array:
    """A cached 0-d array, which a kernel gets as a constant."""
    return mx.array(value, dtype=dtype)


def row_threads(dim: int) -> int:
    """Threads for a threadgroup that handles one row of dim values."""
    return min(1024, max(32, dim // 8 // 32 * 32))


# mlx_lm/kernels/expert_routing.py

_ROUTING_SOURCE = """
    constexpr int R = (E + 31) / 32;
    uint token = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    auto row = logits + size_t(token) * E;

    float score[R];
    float biased[R];
    for (int i = 0; i < R; i++) {
        int e = lane + 32 * i;
        score[i] = 0.0f;
        biased[i] = -INFINITY;
        if (e < E) {
            float x = row[e] * multiplier;
            float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            score[i] = x < 0 ? y : 1.0f - y;
            biased[i] = score[i] + bias[e];
        }
    }

    float w[K];
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int best_e = E;
        for (int i = 0; i < R; i++) {
            int e = lane + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = simd_max(best);
        int winner = simd_min(best == top ? best_e : E);
        float s = 0.0f;
        for (int i = 0; i < R; i++) {
            if (lane + 32 * i == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        w[k] = simd_sum(s);
        if (lane == 0) {
            inds[size_t(token) * K + k] = winner;
        }
    }

    float total = 0.0f;
    for (int k = 0; k < K; k++) {
        total = w[k] + total;
    }
    if (lane == 0) {
        for (int k = 0; k < K; k++) {
            weights[size_t(token) * K + k] = w[k] / (total + eps) * scale;
        }
    }
"""

_routing_kernel = mx.fast.metal_kernel(
    name="expert_routing",
    input_names=["logits", "bias", "multiplier", "eps", "scale"],
    output_names=["inds", "weights"],
    source=_ROUTING_SOURCE,
)


def expert_routing(
    logits: mx.array,
    expert_bias: mx.array,
    *,
    top_k: int,
    multiplier: float,
    score_eps: float,
    route_scale: float,
) -> list[mx.array]:
    """The experts and their weights from the router logits, in one kernel."""
    E = logits.shape[-1]
    return _routing_kernel(
        inputs=[
            logits,
            expert_bias,
            scalar(multiplier),
            scalar(score_eps),
            scalar(route_scale),
        ],
        template=[("E", E), ("K", top_k)],
        grid=(logits.size // E * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[logits.shape[:-1] + (top_k,)] * 2,
        output_dtypes=[mx.uint32, mx.float32],
    )


# mlx_lm/utils.py


def infer_quant_config(path: str, module: nn.Module, weights: dict) -> dict:
    """Recover the group_size, bits and mode a saved weight was packed with.

    Use this for paths the per-tensor quantization map does not name, where the
    top-level default can be wrong. ``module`` must still be unquantized.
    """
    scales = weights[f"{path}.scales"]
    in_dims = module.weight.shape[-1]
    group_size = in_dims // scales.shape[-1]
    bits = (weights[f"{path}.weight"].shape[-1] * 32) // in_dims
    # Only affine keeps the scales in the weight dtype. Each of the other modes
    # allows exactly one (bits, group_size) pair.
    if scales.dtype != mx.uint8:
        return {"group_size": group_size, "bits": bits, "mode": "affine"}
    if (bits, group_size) == (4, 16):
        return {"group_size": group_size, "bits": bits, "mode": "nvfp4"}
    if (bits, group_size) == (4, 32):
        return {"group_size": group_size, "bits": bits, "mode": "mxfp4"}
    if (bits, group_size) == (8, 32):
        return {"group_size": group_size, "bits": bits, "mode": "mxfp8"}

    raise ValueError(
        f"Cannot infer the quantization mode of {path}: "
        f"{bits} bits with group size {group_size}."
    )


def load_model(model_path, lazy=False, strict=True):
    """mlx-lm 0.31.3's load_model with the PR base's per-tensor inference (infer_quant_config, nvfp4 global scales)
    for the modules config.json does not name, which 0.31.3 would build at the default and fail to load."""
    import glob
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _get_classes, load_config
    from mlx_lm.utils import load_model as _load_model

    model_path = Path(model_path)
    config = load_config(model_path)
    model_class, args_class = _get_classes(config)
    weights = {}
    for wf in glob.glob(str(model_path / "model*.safetensors")):
        weights.update(mx.load(wf))
    model = model_class(args_class.from_dict(config))
    weights = model.sanitize(weights)
    quant = dict(config.get("quantization") or {})
    for p, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if p in quant or not hasattr(m, "to_quantized") or f"{p}.scales" not in weights:
            continue
        params = infer_quant_config(p, m, weights)
        if f"{p}.global_scale" in weights:
            params["global_scale"] = True
        quant[p] = params
    return _load_model(model_path, lazy=lazy, strict=strict, model_config={"quantization": quant})
