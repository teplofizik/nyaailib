"""Compiles a ModelSpec into a validated, quantized, bit-exact plan.

The CompiledModel carries everything needed both for the integer simulator
(bit-exact with the C reference kernels) and for C export.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .errors import ModelError, NyaError
from .luts import build_activation_lut
from .quant import (
    INT32_MAX,
    INT32_MIN,
    AffineQuant,
    compute_requant_multiplier_shift,
    dtype_range,
    requantize,
    requantize_array,
    round_half_away,
)
from .spec import ACTIVATIONS, ActivationLayer, DenseLayer, ModelSpec

ARENA_ALIGNMENT = 16

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _fits_float32(value: float) -> bool:
    return bool(np.isfinite(np.float32(value)))


@dataclass
class CompiledNode:
    kind: str  # "dense" | "activation"
    input_tensor: int
    output_tensor: int
    input_count: int
    output_count: int
    input_q: AffineQuant
    output_q: AffineQuant
    # dense
    weights_tensor: int | None = None
    bias_tensor: int | None = None
    weights: np.ndarray | None = None
    weight_scales: np.ndarray | None = None
    weight_zero_points: np.ndarray | None = None
    bias: np.ndarray | None = None
    multipliers: np.ndarray | None = None
    shifts: np.ndarray | None = None
    # activation
    activation: str | None = None
    lut: np.ndarray | None = None
    clamp_min: int = 0
    clamp_max: int = 0
    # graph ops (conv / depthwise / pool / reshape / concat)
    input_shape: tuple[int, ...] | None = None
    output_shape: tuple[int, ...] | None = None
    kernel: tuple[int, int] | None = None
    stride: tuple[int, int] | None = None
    padding: str | None = None
    input2_tensor: int | None = None


@dataclass
class CompiledTensor:
    index: int
    role: str  # "input" | "activation" | "output" | "weights" | "bias"
    dtype: str
    rank: int
    shape: tuple[int, ...]
    quant: AffineQuant
    data: np.ndarray | None = None
    arena_offset: int | None = None
    channel_scales: np.ndarray | None = None
    channel_zero_points: np.ndarray | None = None


def _validate_io_q(q: object, what: str) -> AffineQuant:
    if not isinstance(q, AffineQuant):
        raise ModelError(f"{what}: expected AffineQuant")
    if q.dtype not in ("u8", "s8"):
        raise ModelError(f"{what}: only u8/s8 quantization is supported, got {q.dtype!r}")
    if not _fits_float32(q.scale):
        raise ModelError(f"{what}: scale {q.scale!r} does not fit float32")
    return q


def _compile_dense(
    layer: DenseLayer, idx: int, cur_q: AffineQuant, cur_count: int | None
) -> CompiledNode:
    w = np.asarray(layer.weights)
    if w.ndim != 2:
        raise ModelError(f"layer {idx}: Dense weights must have shape [out, in]")
    out_features, in_features = int(w.shape[0]), int(w.shape[1])
    if out_features <= 0 or in_features <= 0:
        raise ModelError(f"layer {idx}: empty Dense layer")
    if w.dtype != np.int8:
        if not np.issubdtype(w.dtype, np.integer):
            raise ModelError(f"layer {idx}: Dense weights must be int8")
        if int(w.min()) < -128 or int(w.max()) > 127:
            raise ModelError(f"layer {idx}: Dense weights do not fit int8")
        w = w.astype(np.int8)
    if cur_count is not None and in_features != cur_count:
        raise ModelError(
            f"layer {idx}: expected input size {cur_count}, got {in_features}"
        )

    scales = np.asarray(layer.weight_scales, dtype=np.float64)
    if scales.shape != (out_features,):
        raise ModelError(f"layer {idx}: weight_scales must have shape [{out_features}]")
    if not np.all(np.isfinite(scales)) or not np.all(scales > 0.0):
        raise ModelError(f"layer {idx}: weight_scales must be positive and finite")
    if not all(_fits_float32(float(s)) for s in scales):
        raise ModelError(f"layer {idx}: weight scale does not fit float32")

    wzp: np.ndarray | None = None
    if layer.weight_zero_points is not None:
        raw_wzp = np.asarray(layer.weight_zero_points)
        if raw_wzp.shape != (out_features,) or not np.issubdtype(raw_wzp.dtype, np.integer):
            raise ModelError(
                f"layer {idx}: weight_zero_points must be integers of shape [{out_features}]"
            )
        if int(raw_wzp.min()) < -128 or int(raw_wzp.max()) > 127:
            raise ModelError(f"layer {idx}: weight_zero_points do not fit int8")
        wzp = raw_wzp.astype(np.int32)
        if not np.any(wzp):
            wzp = None

    bias: np.ndarray | None = None
    if layer.bias is not None:
        raw_bias = np.asarray(layer.bias)
        if raw_bias.shape != (out_features,) or not np.issubdtype(raw_bias.dtype, np.integer):
            raise ModelError(f"layer {idx}: bias must be integers of shape [{out_features}]")
        b64 = raw_bias.astype(np.int64)
        if int(b64.min()) < INT32_MIN or int(b64.max()) > INT32_MAX:
            raise ModelError(f"layer {idx}: bias does not fit int32")
        bias = b64.astype(np.int32)

    out_q = _validate_io_q(layer.output_q, f"layer {idx} output")

    # Guarantee that the int32 accumulator can never overflow.
    in_lo, in_hi = dtype_range(cur_q.dtype)
    in_abs_max = max(abs(in_lo - cur_q.zero_point), abs(in_hi - cur_q.zero_point))
    w64 = w.astype(np.int64)
    if wzp is not None:
        w64 = w64 - wzp.astype(np.int64)[:, None]
    acc_bound = in_abs_max * np.abs(w64).sum(axis=1)
    if bias is not None:
        acc_bound = acc_bound + np.abs(bias.astype(np.int64))
    if np.any(acc_bound > INT32_MAX):
        raise ModelError(f"layer {idx}: int32 accumulator overflow is possible")

    multipliers = np.empty(out_features, dtype=np.int32)
    shifts = np.empty(out_features, dtype=np.int8)
    for k in range(out_features):
        try:
            mult, shift = compute_requant_multiplier_shift(
                cur_q.scale, float(scales[k]), out_q.scale
            )
        except ValueError as exc:
            raise ModelError(f"layer {idx} channel {k}: {exc}") from None
        multipliers[k] = mult
        shifts[k] = shift

    return CompiledNode(
        kind="dense",
        input_tensor=idx,
        output_tensor=idx + 1,
        input_count=in_features,
        output_count=out_features,
        input_q=cur_q,
        output_q=out_q,
        weights=w,
        weight_scales=scales,
        weight_zero_points=wzp,
        bias=bias,
        multipliers=multipliers,
        shifts=shifts,
    )


def _compile_activation(
    layer: ActivationLayer, idx: int, cur_q: AffineQuant, cur_count: int
) -> CompiledNode:
    kind = layer.kind
    if kind not in ACTIVATIONS:
        raise ModelError(f"layer {idx}: unknown activation {kind!r}")
    out_q = _validate_io_q(layer.output_q, f"layer {idx} output")
    in_lo, in_hi = dtype_range(cur_q.dtype)

    lut: np.ndarray | None = None
    clamp_min = 0
    clamp_max = 0
    if kind in ("relu", "relu6"):
        if out_q != cur_q:
            raise ModelError(
                f"layer {idx}: {kind} requires output quantization equal to input"
            )
        zp = cur_q.zero_point
        clamp_min = zp
        if kind == "relu":
            clamp_max = in_hi
        else:
            six_q = zp + round_half_away(6.0 / cur_q.scale)
            clamp_max = min(in_hi, max(in_lo, six_q))
        if clamp_min > clamp_max:
            raise ModelError(f"layer {idx}: invalid clamp range")
    else:
        lut = build_activation_lut(kind, cur_q, out_q)

    return CompiledNode(
        kind="activation",
        input_tensor=idx,
        output_tensor=idx + 1,
        input_count=cur_count,
        output_count=cur_count,
        input_q=cur_q,
        output_q=out_q,
        activation=kind,
        lut=lut,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
    )


def _dense_forward(node: CompiledNode, x: np.ndarray) -> np.ndarray:
    w = node.weights.astype(np.int64)
    if node.weight_zero_points is not None:
        w = w - node.weight_zero_points.astype(np.int64)[:, None]
    acc = w @ (x - node.input_q.zero_point)
    if node.bias is not None:
        acc = acc + node.bias.astype(np.int64)
    if acc.size and (int(acc.min()) < INT32_MIN or int(acc.max()) > INT32_MAX):
        raise NyaError("int32 accumulator overflow in simulation")

    out = np.empty(node.output_count, dtype=np.int64)
    out_zp = node.output_q.zero_point
    for k in range(node.output_count):
        out[k] = requantize(
            int(acc[k]),
            int(node.multipliers[k]),
            int(node.shifts[k]),
            out_zp,
            node.output_q.dtype,
        )
    return out


def _activation_forward(node: CompiledNode, x: np.ndarray) -> np.ndarray:
    if node.activation in ("relu", "relu6"):
        return np.clip(x, node.clamp_min, node.clamp_max)
    lo, _ = dtype_range(node.input_q.dtype)
    idx = x - lo
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) > 255):
        raise NyaError("activation input out of range in simulation")
    return node.lut[idx.astype(np.int64)].astype(np.int64)


def conv_output_hw(h: int, w: int, kh: int, kw: int, sh: int, sw: int, padding: str):
    if sh <= 0 or sw <= 0 or kh <= 0 or kw <= 0:
        raise ModelError("kernel and stride dimensions must be positive")
    if padding == "same":
        return (h + sh - 1) // sh, (w + sw - 1) // sw
    if padding == "valid":
        if h < kh or w < kw:
            raise ModelError("input is smaller than the kernel with valid padding")
        return (h - kh) // sh + 1, (w - kw) // sw + 1
    raise ModelError(f"unknown padding {padding!r}")


def conv_pads(in_h: int, in_w: int, kh: int, kw: int, sh: int, sw: int,
              out_h: int, out_w: int, padding: str):
    if padding == "valid":
        return 0, 0
    if padding != "same":
        raise ModelError(f"unknown padding {padding!r}")
    pad_h = max((out_h - 1) * sh + kh - in_h, 0)
    pad_w = max((out_w - 1) * sw + kw - in_w, 0)
    return pad_h // 2, pad_w // 2


def _conv_forward(node: CompiledNode, x_flat: np.ndarray) -> np.ndarray:
    H, W, C = node.input_shape
    OH, OW, O = node.output_shape
    kh, kw = node.kernel
    sh, sw = node.stride
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, node.padding)
    x = x_flat.reshape(H, W, C).astype(np.int64)
    w = node.weights.astype(np.int64)
    if node.weight_zero_points is not None:
        w = w - node.weight_zero_points.astype(np.int64).reshape(O, 1, 1, 1)
    wmat = w.reshape(O, kh * kw * C)
    bias = (
        node.bias.astype(np.int64)
        if node.bias is not None
        else np.zeros(O, dtype=np.int64)
    )
    in_zp = node.input_q.zero_point
    mult = node.multipliers.astype(np.int64)
    shifts = node.shifts.astype(np.int64)
    out = np.empty((OH, OW, O), dtype=np.int64)
    for oh in range(OH):
        for ow in range(OW):
            patch = np.zeros((kh, kw, C), dtype=np.int64)
            for ky in range(kh):
                ih = oh * sh + ky - pad_top
                if ih < 0 or ih >= H:
                    continue
                for kx in range(kw):
                    iw = ow * sw + kx - pad_left
                    if 0 <= iw < W:
                        patch[ky, kx, :] = x[ih, iw, :] - in_zp
            acc = wmat @ patch.reshape(-1) + bias
            if int(acc.min()) < INT32_MIN or int(acc.max()) > INT32_MAX:
                raise NyaError("int32 accumulator overflow in conv simulation")
            out[oh, ow, :] = requantize_array(
                acc, mult, shifts, node.output_q.zero_point, node.output_q.dtype
            )
    return out.reshape(-1)


def _dwconv_forward(node: CompiledNode, x_flat: np.ndarray) -> np.ndarray:
    H, W, C = node.input_shape
    OH, OW, _ = node.output_shape
    kh, kw = node.kernel
    sh, sw = node.stride
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, node.padding)
    x = x_flat.reshape(H, W, C).astype(np.int64)
    w = node.weights.astype(np.int64)
    if node.weight_zero_points is not None:
        w = w - node.weight_zero_points.astype(np.int64).reshape(C, 1, 1)
    bias = (
        node.bias.astype(np.int64)
        if node.bias is not None
        else np.zeros(C, dtype=np.int64)
    )
    in_zp = node.input_q.zero_point
    mult = node.multipliers.astype(np.int64)
    shifts = node.shifts.astype(np.int64)
    out = np.empty((OH, OW, C), dtype=np.int64)
    for oh in range(OH):
        for ow in range(OW):
            acc = bias.copy()
            for ky in range(kh):
                ih = oh * sh + ky - pad_top
                if ih < 0 or ih >= H:
                    continue
                for kx in range(kw):
                    iw = ow * sw + kx - pad_left
                    if 0 <= iw < W:
                        acc += (x[ih, iw, :] - in_zp) * w[:, ky, kx]
            if int(acc.min()) < INT32_MIN or int(acc.max()) > INT32_MAX:
                raise NyaError("int32 accumulator overflow in depthwise conv simulation")
            out[oh, ow, :] = requantize_array(
                acc, mult, shifts, node.output_q.zero_point, node.output_q.dtype
            )
    return out.reshape(-1)


def _avgpool_forward(node: CompiledNode, x_flat: np.ndarray) -> np.ndarray:
    H, W, C = node.input_shape
    OH, OW, _ = node.output_shape
    kh, kw = node.kernel
    sh, sw = node.stride
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, node.padding)
    x = x_flat.reshape(H, W, C).astype(np.int64)
    zp = node.input_q.zero_point
    total = np.zeros((OH, OW, C), dtype=np.int64)
    counts = np.zeros((OH, OW, 1), dtype=np.int64)
    c_idx = np.arange(C)
    c_idx1 = np.arange(1)
    for ky in range(kh):
        iy = np.arange(OH) * sh + ky - pad_top
        y_rows = np.where((iy >= 0) & (iy < H))[0]
        if y_rows.size == 0:
            continue
        for kx in range(kw):
            ix = np.arange(OW) * sw + kx - pad_left
            x_cols = np.where((ix >= 0) & (ix < W))[0]
            if x_cols.size == 0:
                continue
            vals = x[np.ix_(iy[y_rows], ix[x_cols], c_idx)] - zp
            idx = np.ix_(y_rows, x_cols, c_idx)
            total[idx] += vals
            counts[np.ix_(y_rows, x_cols, c_idx1)] += 1
    if np.any(counts == 0):
        raise NyaError("empty average pool window in simulation")
    mag = np.abs(total)
    rounded = (mag + (counts // 2)) // counts
    q = np.where(total >= 0, rounded, -rounded) + zp
    lo, hi = dtype_range(node.output_q.dtype)
    q = np.clip(q, lo, hi).astype(np.int64)
    return q.reshape(-1)


@dataclass
class CompiledModel:
    name: str
    input_q: AffineQuant
    output_q: AffineQuant
    input_count: int
    output_count: int
    tensors: list[CompiledTensor]
    nodes: list[CompiledNode]
    arena_bytes: int
    macs: int = 0
    input_tensor: int = 0
    output_tensor: int = 0
    input_shape: tuple[int, ...] | None = None
    output_shape: tuple[int, ...] | None = None

    @property
    def c_symbol(self) -> str:
        return f"nya_model_{self.name}"

    def simulate(self, x, *, return_all: bool = False):
        """Bit-exact integer inference on one input.

        Accepts the input in its declared shape or as a flat vector. Returns
        the quantized flat output (numpy array of the output dtype), or
        (output, buffers) when return_all is True.
        """
        arr = np.asarray(x)
        if arr.dtype.kind not in ("i", "u"):
            raise ModelError("input must be an integer array")
        in_shape = self.input_shape if self.input_shape is not None else (self.input_count,)
        if arr.shape == in_shape:
            flat = arr.reshape(-1)
        elif arr.ndim == 1 and arr.shape[0] == self.input_count:
            flat = arr
        else:
            raise ModelError(
                f"input must have shape {in_shape} or ({self.input_count},), got {arr.shape}"
            )
        lo, hi = dtype_range(self.input_q.dtype)
        if flat.size and (int(flat.min()) < lo or int(flat.max()) > hi):
            raise ModelError("input values are out of dtype range")

        buffers: dict[int, np.ndarray] = {self.input_tensor: flat.astype(np.int64)}
        for node in self.nodes:
            xin = buffers[node.input_tensor]
            kind = node.kind
            if kind == "dense":
                y = _dense_forward(node, xin)
            elif kind == "activation":
                y = _activation_forward(node, xin)
            elif kind == "conv2d":
                y = _conv_forward(node, xin)
            elif kind == "depthwise_conv2d":
                y = _dwconv_forward(node, xin)
            elif kind == "avg_pool2d":
                y = _avgpool_forward(node, xin)
            elif kind == "reshape":
                y = xin.reshape(node.output_shape)
            elif kind == "concat":
                y = np.concatenate([xin, buffers[node.input2_tensor]], axis=0)
            else:
                raise NyaError(f"unknown node kind {kind!r}")
            buffers[node.output_tensor] = np.asarray(y, dtype=np.int64).reshape(-1)

        out_info = _dtype_np(self.output_q.dtype)
        out = buffers[self.output_tensor].astype(out_info)
        if return_all:
            return out, buffers
        return out


def _dtype_np(name: str):
    from .quant import DTYPES

    return DTYPES[name].np_dtype


def compile_model(spec: ModelSpec) -> CompiledModel:
    if not isinstance(spec, ModelSpec):
        raise ModelError("expected ModelSpec")
    if not isinstance(spec.name, str) or not _NAME_RE.match(spec.name):
        raise ModelError("model name must be a valid C identifier")
    input_q = _validate_io_q(spec.input_q, "input")
    layers = list(spec.layers)
    if not layers:
        raise ModelError("model has no layers")

    cur_q = input_q
    cur_count: int | None = None
    nodes: list[CompiledNode] = []
    out_counts: list[int] = []

    for idx, layer in enumerate(layers):
        if isinstance(layer, DenseLayer):
            node = _compile_dense(layer, idx, cur_q, cur_count)
        elif isinstance(layer, ActivationLayer):
            if cur_count is None:
                raise ModelError("the first layer must be DenseLayer")
            node = _compile_activation(layer, idx, cur_q, cur_count)
        else:
            raise ModelError(f"layer {idx}: unknown layer type {type(layer).__name__}")
        nodes.append(node)
        out_counts.append(node.output_count)
        cur_q = node.output_q
        cur_count = node.output_count

    layer_count = len(nodes)
    input_count = nodes[0].input_count
    output_q = cur_q
    output_count = nodes[-1].output_count
    act_counts = [input_count] + out_counts  # tensors 0..layer_count

    # Arena plan: intermediate tensors are 1..layer_count-1. Tensor t is
    # produced by node t-1 and consumed by node t, so its buffer is free after
    # node t. First-fit reuse over 16-byte aligned buffers.
    offsets: dict[int, int] = {}
    free_regions: list[tuple[int, int]] = []
    active: dict[int, tuple[int, int]] = {}
    next_offset = 0

    for node_idx in range(layer_count):
        out_tensor = node_idx + 1
        if out_tensor < layer_count:
            size = _align_up(act_counts[out_tensor] * 1, ARENA_ALIGNMENT)
            placed = False
            for region_idx, (region_off, region_size) in enumerate(free_regions):
                if region_size >= size:
                    offsets[out_tensor] = region_off
                    active[out_tensor] = (region_off, size)
                    if region_size > size:
                        free_regions[region_idx] = (region_off + size, region_size - size)
                    else:
                        del free_regions[region_idx]
                    placed = True
                    break
            if not placed:
                offsets[out_tensor] = next_offset
                active[out_tensor] = (next_offset, size)
                next_offset += size

        in_tensor = node_idx
        if 1 <= in_tensor <= layer_count - 1:
            off, size = active.pop(in_tensor)
            free_regions.append((off, size))
            free_regions.sort()

    arena_bytes = next_offset

    # Full tensor table: activation tensors 0..L, then weights/bias tensors.
    tensors: list[CompiledTensor] = []
    for t in range(layer_count + 1):
        if t == 0:
            role, q = "input", input_q
        elif t == layer_count:
            role, q = "output", output_q
        else:
            role, q = "activation", nodes[t - 1].output_q
        tensors.append(
            CompiledTensor(
                index=len(tensors),
                role=role,
                dtype=q.dtype,
                rank=1,
                shape=(act_counts[t],),
                quant=q,
                data=None,
                arena_offset=offsets.get(t),
            )
        )

    for node in nodes:
        if node.kind != "dense":
            continue
        node.weights_tensor = len(tensors)
        tensors.append(
            CompiledTensor(
                index=len(tensors),
                role="weights",
                dtype="s8",
                rank=2,
                shape=(node.output_count, node.input_count),
                quant=AffineQuant("s8", 1.0, 0),
                data=node.weights,
                arena_offset=0,
                channel_scales=node.weight_scales,
                channel_zero_points=node.weight_zero_points,
            )
        )
        if node.bias is not None:
            node.bias_tensor = len(tensors)
            bias_scales = (
                np.float32(node.input_q.scale) * node.weight_scales.astype(np.float32)
            ).astype(np.float64)
            tensors.append(
                CompiledTensor(
                    index=len(tensors),
                    role="bias",
                    dtype="s32",
                    rank=1,
                    shape=(node.output_count,),
                    quant=AffineQuant("s32", 1.0, 0),
                    data=node.bias,
                    arena_offset=0,
                    channel_scales=bias_scales,
                    channel_zero_points=None,
                )
            )

    if len(tensors) > 0xFFFF or len(nodes) > 0xFFFF:
        raise ModelError("model is too large for 16-bit tensor/node indices")

    macs = sum(
        node.output_count * node.input_count for node in nodes if node.kind == "dense"
    )

    return CompiledModel(
        name=spec.name,
        input_q=input_q,
        output_q=output_q,
        input_count=input_count,
        output_count=output_count,
        tensors=tensors,
        nodes=nodes,
        arena_bytes=arena_bytes,
        macs=macs,
        input_tensor=0,
        output_tensor=layer_count,
        input_shape=(input_count,),
        output_shape=(output_count,),
    )
