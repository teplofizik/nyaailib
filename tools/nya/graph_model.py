"""DAG model builder for convolutional / multi-head models.

Ops: conv2d, depthwise_conv2d, dense, activation, avg_pool2d, reshape, concat.
Tensors are named; shapes and quantization grids are inferred at add time.
compile_graph() produces a CompiledModel (bit-exact integer simulator + C
export via emit_c_model/write_c_model).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compiler import (
    ARENA_ALIGNMENT,
    CompiledModel,
    CompiledNode,
    CompiledTensor,
    _align_up,
    _fits_float32,
    _validate_io_q,
    conv_output_hw,
)
from .errors import ModelError, NyaError
from .luts import build_activation_lut
from .quant import (
    INT32_MAX,
    INT32_MIN,
    AffineQuant,
    compute_requant_multiplier_shift,
    dtype_range,
    round_half_away,
)
from .spec import ACTIVATIONS

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PADDINGS = ("valid", "same")
_GRAPH_FORMAT = "nya-graph-model-v1"


def _q_to_json(q: AffineQuant) -> list:
    return [q.dtype, float(q.scale), int(q.zero_point)]


def _q_from_json(obj) -> AffineQuant:
    if not isinstance(obj, list) or len(obj) != 3:
        raise ModelError("bad quant params in graph artifact")
    return AffineQuant(str(obj[0]), float(obj[1]), int(obj[2]))


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _pair(value, what: str) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        a = b = int(value)
    else:
        try:
            vals = list(value)
        except TypeError:
            raise ModelError(f"{what} must be an int or a pair of ints") from None
        if len(vals) != 2:
            raise ModelError(f"{what} must be an int or a pair of ints")
        a, b = int(vals[0]), int(vals[1])
    if a <= 0 or b <= 0:
        raise ModelError(f"{what} must be positive, got ({a}, {b})")
    if a > 255 or b > 255:
        raise ModelError(f"{what} is too large for the C node descriptor: ({a}, {b})")
    return a, b


def _in_abs_max(q: AffineQuant) -> int:
    lo, hi = dtype_range(q.dtype)
    return max(abs(lo - q.zero_point), abs(hi - q.zero_point))


def _normalize_dense_weights(weights, weight_scales, weight_zero_points, bias,
                             out_channels: int, what: str):
    w = np.asarray(weights)
    if w.dtype != np.int8:
        if not np.issubdtype(w.dtype, np.integer):
            raise ModelError(f"{what}: weights must be int8")
        if w.size and (int(w.min()) < -128 or int(w.max()) > 127):
            raise ModelError(f"{what}: weights do not fit int8")
        w = w.astype(np.int8)
    scales = np.asarray(weight_scales, dtype=np.float64)
    if scales.shape != (out_channels,):
        raise ModelError(f"{what}: weight_scales must have shape [{out_channels}]")
    if not np.all(np.isfinite(scales)) or not np.all(scales > 0.0):
        raise ModelError(f"{what}: weight_scales must be positive and finite")
    if not all(_fits_float32(float(s)) for s in scales):
        raise ModelError(f"{what}: weight scale does not fit float32")
    wzp = None
    if weight_zero_points is not None:
        raw = np.asarray(weight_zero_points)
        if raw.shape != (out_channels,) or not np.issubdtype(raw.dtype, np.integer):
            raise ModelError(
                f"{what}: weight_zero_points must be integers of shape [{out_channels}]"
            )
        if int(raw.min()) < -128 or int(raw.max()) > 127:
            raise ModelError(f"{what}: weight_zero_points do not fit int8")
        wzp = raw.astype(np.int32)
        if not np.any(wzp):
            wzp = None
    bias_arr = None
    if bias is not None:
        raw_b = np.asarray(bias)
        if raw_b.shape != (out_channels,) or not np.issubdtype(raw_b.dtype, np.integer):
            raise ModelError(f"{what}: bias must be integers of shape [{out_channels}]")
        b64 = raw_b.astype(np.int64)
        if int(b64.min()) < INT32_MIN or int(b64.max()) > INT32_MAX:
            raise ModelError(f"{what}: bias does not fit int32")
        bias_arr = b64.astype(np.int32)
    return w, scales, wzp, bias_arr


def _make_requant(in_scale: float, weight_scales: np.ndarray, out_scale: float,
                  what: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(weight_scales)
    mult = np.empty(n, dtype=np.int32)
    shifts = np.empty(n, dtype=np.int8)
    for k in range(n):
        try:
            m, s = compute_requant_multiplier_shift(
                in_scale, float(weight_scales[k]), out_scale
            )
        except ValueError as exc:
            raise ModelError(f"{what} channel {k}: {exc}") from None
        mult[k] = m
        shifts[k] = s
    return mult, shifts


def _check_acc_bound(in_abs: int, weight_abs_sum: np.ndarray, bias, what: str) -> None:
    bound = in_abs * weight_abs_sum
    if bias is not None:
        bound = bound + np.abs(bias.astype(np.int64))
    if np.any(bound > INT32_MAX):
        raise ModelError(f"{what}: int32 accumulator overflow is possible")


@dataclass
class _TensorMeta:
    shape: tuple[int, ...]
    quant: AffineQuant


@dataclass
class GraphOp:
    kind: str
    inputs: tuple[str, ...]
    output: str
    output_q: AffineQuant
    weights: np.ndarray | None = None
    weight_scales: np.ndarray | None = None
    weight_zero_points: np.ndarray | None = None
    bias: np.ndarray | None = None
    multipliers: np.ndarray | None = None
    shifts: np.ndarray | None = None
    activation: str | None = None
    lut: np.ndarray | None = None
    clamp_min: int = 0
    clamp_max: int = 0
    kernel: tuple[int, int] | None = None
    stride: tuple[int, int] | None = None
    padding: str | None = None
    shape: tuple[int, ...] | None = None


class GraphModelBuilder:
    """Builds a DAG model over named tensors."""

    def __init__(
        self,
        name: str,
        input_shape,
        input_q: AffineQuant,
        input_name: str = "input",
    ) -> None:
        if not isinstance(name, str) or not _IDENT_RE.match(name):
            raise ModelError("model name must be a valid C identifier")
        if not isinstance(input_name, str) or not _IDENT_RE.match(input_name):
            raise ModelError("input tensor name must be a valid identifier")
        try:
            shape = tuple(int(v) for v in input_shape)
        except TypeError:
            raise ModelError("input_shape must be a sequence of positive ints") from None
        if not (1 <= len(shape) <= 4) or any(d <= 0 for d in shape):
            raise ModelError("input_shape must have 1..4 positive dimensions")
        self.name = name
        self.input_name = input_name
        self.input_shape = shape
        self.input_q = _validate_io_q(input_q, "input")
        self._tensors: dict[str, _TensorMeta] = {
            input_name: _TensorMeta(shape, self.input_q)
        }
        self._ops: list[GraphOp] = []
        self._last_output: str | None = None

    # -- helpers ------------------------------------------------------------
    def _require(self, name: str) -> _TensorMeta:
        if not isinstance(name, str) or name not in self._tensors:
            raise ModelError(f"unknown tensor {name!r}")
        return self._tensors[name]

    def _new_output(self, name: str, shape, q: AffineQuant) -> str:
        if not isinstance(name, str) or not _IDENT_RE.match(name):
            raise ModelError(f"invalid tensor name {name!r}")
        if name in self._tensors:
            raise ModelError(f"tensor {name!r} already exists")
        self._tensors[name] = _TensorMeta(tuple(int(v) for v in shape), q)
        return name

    def _push(self, op: GraphOp) -> str:
        self._ops.append(op)
        self._last_output = op.output
        return op.output

    # -- ops ----------------------------------------------------------------
    def conv2d(self, x: str, out: str, weights, weight_scales, output_q: AffineQuant,
               stride=1, padding: str = "valid", bias=None, weight_zero_points=None) -> str:
        info = self._require(x)
        if len(info.shape) != 3:
            raise ModelError("conv2d: input must be rank-3 [H, W, C]")
        H, W, C = info.shape
        w = np.asarray(weights)
        if w.ndim != 4:
            raise ModelError("conv2d: weights must have shape [out, kh, kw, in]")
        O, kh, kw, I = (int(v) for v in w.shape)
        if O <= 0 or kh <= 0 or kw <= 0 or I <= 0 or I != C:
            raise ModelError(f"conv2d: weights shape {w.shape} incompatible with input C={C}")
        sh, sw = _pair(stride, "conv2d stride")
        if kh > 255 or kw > 255:
            raise ModelError("conv2d: kernel is too large")
        if padding not in _PADDINGS:
            raise ModelError(f"conv2d: unknown padding {padding!r}")
        out_q = _validate_io_q(output_q, "conv2d output")
        OH, OW = conv_output_hw(H, W, kh, kw, sh, sw, padding)
        what = f"conv2d {out!r}"
        w, scales, wzp, bias_arr = _normalize_dense_weights(
            w, weight_scales, weight_zero_points, bias, O, what
        )
        w64 = w.astype(np.int64)
        if wzp is not None:
            w64 = w64 - wzp.astype(np.int64).reshape(O, 1, 1, 1)
        _check_acc_bound(_in_abs_max(info.quant), np.abs(w64).reshape(O, -1).sum(axis=1),
                         bias_arr, what)
        mult, shifts = _make_requant(info.quant.scale, scales, out_q.scale, what)
        self._new_output(out, (OH, OW, O), out_q)
        return self._push(
            GraphOp(
                kind="conv2d", inputs=(x,), output=out, output_q=out_q,
                weights=w, weight_scales=scales, weight_zero_points=wzp,
                bias=bias_arr, multipliers=mult, shifts=shifts,
                kernel=(kh, kw), stride=(sh, sw), padding=padding,
            )
        )

    def depthwise_conv2d(self, x: str, out: str, weights, weight_scales,
                         output_q: AffineQuant, stride=1, padding: str = "valid",
                         bias=None, weight_zero_points=None) -> str:
        info = self._require(x)
        if len(info.shape) != 3:
            raise ModelError("depthwise_conv2d: input must be rank-3 [H, W, C]")
        H, W, C = info.shape
        w = np.asarray(weights)
        if w.ndim != 3:
            raise ModelError("depthwise_conv2d: weights must have shape [C, kh, kw]")
        Cw, kh, kw = (int(v) for v in w.shape)
        if Cw != C or kh <= 0 or kw <= 0:
            raise ModelError(
                f"depthwise_conv2d: weights shape {w.shape} incompatible with input C={C}"
            )
        sh, sw = _pair(stride, "depthwise_conv2d stride")
        if kh > 255 or kw > 255:
            raise ModelError("depthwise_conv2d: kernel is too large")
        if padding not in _PADDINGS:
            raise ModelError(f"depthwise_conv2d: unknown padding {padding!r}")
        out_q = _validate_io_q(output_q, "depthwise_conv2d output")
        OH, OW = conv_output_hw(H, W, kh, kw, sh, sw, padding)
        what = f"depthwise_conv2d {out!r}"
        w, scales, wzp, bias_arr = _normalize_dense_weights(
            w, weight_scales, weight_zero_points, bias, C, what
        )
        w64 = w.astype(np.int64)
        if wzp is not None:
            w64 = w64 - wzp.astype(np.int64).reshape(C, 1, 1)
        _check_acc_bound(_in_abs_max(info.quant), np.abs(w64).reshape(C, -1).sum(axis=1),
                         bias_arr, what)
        mult, shifts = _make_requant(info.quant.scale, scales, out_q.scale, what)
        self._new_output(out, (OH, OW, C), out_q)
        return self._push(
            GraphOp(
                kind="depthwise_conv2d", inputs=(x,), output=out, output_q=out_q,
                weights=w, weight_scales=scales, weight_zero_points=wzp,
                bias=bias_arr, multipliers=mult, shifts=shifts,
                kernel=(kh, kw), stride=(sh, sw), padding=padding,
            )
        )

    def dense(self, x: str, out: str, weights, weight_scales, output_q: AffineQuant,
              bias=None, weight_zero_points=None) -> str:
        info = self._require(x)
        if len(info.shape) != 1:
            raise ModelError("dense: input must be rank-1 (use reshape first)")
        in_features = info.shape[0]
        w = np.asarray(weights)
        if w.ndim != 2:
            raise ModelError("dense: weights must have shape [out, in]")
        O, I = (int(v) for v in w.shape)
        if O <= 0 or I <= 0 or I != in_features:
            raise ModelError(f"dense: weights shape {w.shape} incompatible with input size {in_features}")
        out_q = _validate_io_q(output_q, "dense output")
        what = f"dense {out!r}"
        w, scales, wzp, bias_arr = _normalize_dense_weights(
            w, weight_scales, weight_zero_points, bias, O, what
        )
        w64 = w.astype(np.int64)
        if wzp is not None:
            w64 = w64 - wzp.astype(np.int64)[:, None]
        _check_acc_bound(_in_abs_max(info.quant), np.abs(w64).sum(axis=1), bias_arr, what)
        mult, shifts = _make_requant(info.quant.scale, scales, out_q.scale, what)
        self._new_output(out, (O,), out_q)
        return self._push(
            GraphOp(
                kind="dense", inputs=(x,), output=out, output_q=out_q,
                weights=w, weight_scales=scales, weight_zero_points=wzp,
                bias=bias_arr, multipliers=mult, shifts=shifts,
            )
        )

    def activation(self, x: str, out: str, kind: str, output_q: AffineQuant | None = None) -> str:
        info = self._require(x)
        if kind not in ACTIVATIONS:
            raise ModelError(f"activation: unknown kind {kind!r}")
        out_q = info.quant if output_q is None else _validate_io_q(output_q, "activation output")
        in_lo, in_hi = dtype_range(info.quant.dtype)
        lut = None
        clamp_min = 0
        clamp_max = 0
        if kind in ("relu", "relu6"):
            if out_q != info.quant:
                raise ModelError(f"activation {kind}: output quantization must equal input")
            zp = info.quant.zero_point
            clamp_min = zp
            if kind == "relu":
                clamp_max = in_hi
            else:
                six_q = zp + round_half_away(6.0 / info.quant.scale)
                clamp_max = min(in_hi, max(in_lo, six_q))
            if clamp_min > clamp_max:
                raise ModelError(f"activation {kind}: invalid clamp range")
        else:
            lut = build_activation_lut(kind, info.quant, out_q)
        self._new_output(out, info.shape, out_q)
        return self._push(
            GraphOp(
                kind="activation", inputs=(x,), output=out, output_q=out_q,
                activation=kind, lut=lut, clamp_min=clamp_min, clamp_max=clamp_max,
            )
        )

    def avg_pool2d(self, x: str, out: str, kernel=2, stride=2, padding: str = "valid") -> str:
        info = self._require(x)
        if len(info.shape) != 3:
            raise ModelError("avg_pool2d: input must be rank-3 [H, W, C]")
        H, W, C = info.shape
        kh, kw = _pair(kernel, "avg_pool2d kernel")
        sh, sw = _pair(stride, "avg_pool2d stride")
        if padding not in _PADDINGS:
            raise ModelError(f"avg_pool2d: unknown padding {padding!r}")
        OH, OW = conv_output_hw(H, W, kh, kw, sh, sw, padding)
        self._new_output(out, (OH, OW, C), info.quant)
        return self._push(
            GraphOp(
                kind="avg_pool2d", inputs=(x,), output=out, output_q=info.quant,
                kernel=(kh, kw), stride=(sh, sw), padding=padding,
            )
        )

    def reshape(self, x: str, out: str, shape) -> str:
        info = self._require(x)
        try:
            new_shape = tuple(int(v) for v in shape)
        except TypeError:
            raise ModelError("reshape: shape must be a sequence of positive ints") from None
        if not (1 <= len(new_shape) <= 4) or any(d <= 0 for d in new_shape):
            raise ModelError("reshape: shape must have 1..4 positive dimensions")
        if _numel(new_shape) != _numel(info.shape):
            raise ModelError(
                f"reshape: cannot reshape {info.shape} ({_numel(info.shape)} elements) "
                f"into {new_shape}"
            )
        self._new_output(out, new_shape, info.quant)
        return self._push(
            GraphOp(
                kind="reshape", inputs=(x,), output=out, output_q=info.quant,
                shape=new_shape,
            )
        )

    def concat(self, inputs, out: str) -> str:
        if isinstance(inputs, str):
            raise ModelError("concat: inputs must be a sequence of tensor names")
        names = list(inputs)
        if len(names) != 2:
            raise ModelError("concat: exactly 2 inputs are supported")
        metas = [self._require(n) for n in names]
        for m in metas:
            if len(m.shape) != 1:
                raise ModelError("concat: inputs must be rank-1 tensors")
        q0 = metas[0].quant
        if metas[1].quant != q0:
            raise ModelError("concat: inputs must have the same dtype and quantization grid")
        count = metas[0].shape[0] + metas[1].shape[0]
        self._new_output(out, (count,), q0)
        return self._push(
            GraphOp(kind="concat", inputs=tuple(names), output=out, output_q=q0)
        )


def compile_graph(builder: GraphModelBuilder, output: str | None = None) -> CompiledModel:
    if not isinstance(builder, GraphModelBuilder):
        raise ModelError("expected GraphModelBuilder")
    if not builder._ops:
        raise ModelError("model has no ops")
    out_name = builder._last_output if output is None else output
    if out_name is None or out_name not in builder._tensors:
        raise ModelError(f"unknown model output tensor {out_name!r}")
    if out_name == builder.input_name:
        raise ModelError("model output must be produced by an op")

    names = list(builder._tensors.keys())
    act_id: dict[str, int] = {name: i for i, name in enumerate(names)}
    input_id = act_id[builder.input_name]
    output_id = act_id[out_name]
    if input_id != 0:
        raise ModelError("input tensor must be first")

    # Liveness of activation tensors over ops.
    last_use: dict[int, int] = {}
    for step, op in enumerate(builder._ops):
        for name in op.inputs:
            if name not in act_id:
                raise ModelError(f"op {step}: unknown input tensor {name!r}")
            cid = act_id[name]
            last_use[cid] = max(last_use.get(cid, -1), step)
        if op.output not in act_id:
            raise ModelError(f"op {step}: unknown output tensor {op.output!r}")

    offsets: dict[int, int] = {}
    active: dict[int, tuple[int, int]] = {}
    free_regions: list[tuple[int, int]] = []
    next_offset = 0
    for step, op in enumerate(builder._ops):
        # free buffers whose last consumer already ran
        for tid in sorted(list(active.keys())):
            if last_use.get(tid, -1) < step:
                off, size = active.pop(tid)
                free_regions.append((off, size))
        if free_regions:
            free_regions.sort()
        out_tid = act_id[op.output]
        if out_tid not in (input_id, output_id):
            meta = builder._tensors[op.output]
            size = _align_up(_numel(meta.shape) * 1, ARENA_ALIGNMENT)
            placed = False
            for ri, (roff, rsize) in enumerate(free_regions):
                if rsize >= size:
                    offsets[out_tid] = roff
                    active[out_tid] = (roff, size)
                    if rsize > size:
                        free_regions[ri] = (roff + size, rsize - size)
                    else:
                        del free_regions[ri]
                    placed = True
                    break
            if not placed:
                offsets[out_tid] = next_offset
                active[out_tid] = (next_offset, size)
                next_offset += size
    arena_bytes = next_offset

    # Activation tensors first, then weights/bias tensors.
    tensors: list[CompiledTensor] = []
    for name in names:
        meta = builder._tensors[name]
        tid = act_id[name]
        if tid == input_id:
            role = "input"
        elif tid == output_id:
            role = "output"
        else:
            role = "activation"
        tensors.append(
            CompiledTensor(
                index=len(tensors),
                role=role,
                dtype=meta.quant.dtype,
                rank=len(meta.shape),
                shape=meta.shape,
                quant=meta.quant,
                data=None,
                arena_offset=offsets.get(tid),
            )
        )

    nodes: list[CompiledNode] = []
    macs = 0
    for op in builder._ops:
        in_meta = builder._tensors[op.inputs[0]]
        out_meta = builder._tensors[op.output]
        weights_tensor = None
        bias_tensor = None
        if op.weights is not None:
            if op.weight_scales is None:
                raise ModelError(f"op {op.output!r}: weights without scales")
            weights_tensor = len(tensors)
            tensors.append(
                CompiledTensor(
                    index=len(tensors),
                    role="weights",
                    dtype="s8",
                    rank=len(op.weights.shape),
                    shape=tuple(int(d) for d in op.weights.shape),
                    quant=AffineQuant("s8", 1.0, 0),
                    data=op.weights,
                    arena_offset=0,
                    channel_scales=op.weight_scales,
                    channel_zero_points=op.weight_zero_points,
                )
            )
            if op.bias is not None:
                bias_tensor = len(tensors)
                bias_scales = (
                    np.float32(in_meta.quant.scale)
                    * op.weight_scales.astype(np.float32)
                ).astype(np.float64)
                tensors.append(
                    CompiledTensor(
                        index=len(tensors),
                        role="bias",
                        dtype="s32",
                        rank=1,
                        shape=(int(op.weights.shape[0]),),
                        quant=AffineQuant("s32", 1.0, 0),
                        data=op.bias,
                        arena_offset=0,
                        channel_scales=bias_scales,
                        channel_zero_points=None,
                    )
                )
        input2 = act_id[op.inputs[1]] if len(op.inputs) > 1 else None
        node = CompiledNode(
            kind=op.kind,
            input_tensor=act_id[op.inputs[0]],
            output_tensor=act_id[op.output],
            input_count=_numel(in_meta.shape),
            output_count=_numel(out_meta.shape),
            input_q=in_meta.quant,
            output_q=out_meta.quant,
            weights_tensor=weights_tensor,
            bias_tensor=bias_tensor,
            weights=op.weights,
            weight_scales=op.weight_scales,
            weight_zero_points=op.weight_zero_points,
            bias=op.bias,
            multipliers=op.multipliers,
            shifts=op.shifts,
            activation=op.activation,
            lut=op.lut,
            clamp_min=op.clamp_min,
            clamp_max=op.clamp_max,
            input_shape=in_meta.shape,
            output_shape=out_meta.shape,
            kernel=op.kernel,
            stride=op.stride,
            padding=op.padding,
            input2_tensor=input2,
        )
        nodes.append(node)
        if op.kind == "dense":
            macs += _numel(in_meta.shape) * _numel(out_meta.shape)
        elif op.kind == "conv2d":
            oh, ow, oc = out_meta.shape
            kh, kw = op.kernel
            macs += oh * ow * oc * kh * kw * in_meta.shape[2]
        elif op.kind == "depthwise_conv2d":
            oh, ow, oc = out_meta.shape
            kh, kw = op.kernel
            macs += oh * ow * oc * kh * kw

    if len(tensors) > 0xFFFF or len(nodes) > 0xFFFF:
        raise ModelError("model is too large for 16-bit tensor/node indices")

    return CompiledModel(
        name=builder.name,
        input_q=builder.input_q,
        output_q=builder._tensors[out_name].quant,
        input_count=_numel(builder.input_shape),
        output_count=_numel(builder._tensors[out_name].shape),
        tensors=tensors,
        nodes=nodes,
        arena_bytes=arena_bytes,
        macs=macs,
        input_tensor=input_id,
        output_tensor=output_id,
        input_shape=builder.input_shape,
        output_shape=builder._tensors[out_name].shape,
    )


_ARRAY_FIELDS = (
    "weights",
    "weight_scales",
    "weight_zero_points",
    "bias",
    "multipliers",
    "shifts",
    "lut",
)


def save_graph_model(builder: GraphModelBuilder, path: str | Path) -> Path:
    if not isinstance(builder, GraphModelBuilder):
        raise ModelError("expected GraphModelBuilder")
    meta = {
        "format": _GRAPH_FORMAT,
        "name": builder.name,
        "input_name": builder.input_name,
        "input_shape": list(builder.input_shape),
        "input_q": _q_to_json(builder.input_q),
        "tensors": [
            {"name": name, "shape": list(meta_t.shape), "q": _q_to_json(meta_t.quant)}
            for name, meta_t in builder._tensors.items()
        ],
        "ops": [],
    }
    arrays: dict[str, np.ndarray] = {}
    for i, op in enumerate(builder._ops):
        entry = {
            "kind": op.kind,
            "inputs": list(op.inputs),
            "output": op.output,
            "output_q": _q_to_json(op.output_q),
            "activation": op.activation,
            "clamp_min": int(op.clamp_min),
            "clamp_max": int(op.clamp_max),
            "kernel": list(op.kernel) if op.kernel is not None else None,
            "stride": list(op.stride) if op.stride is not None else None,
            "padding": op.padding,
            "shape": list(op.shape) if op.shape is not None else None,
        }
        for field in _ARRAY_FIELDS:
            val = getattr(op, field)
            if val is not None:
                key = f"op{i}_{field}"
                arrays[key] = np.asarray(val)
                entry[field] = key
        meta["ops"].append(entry)
    arrays["__meta__"] = np.array(json.dumps(meta))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    return out


def load_graph_model(path: str | Path) -> GraphModelBuilder:
    src = Path(path)
    with np.load(src, allow_pickle=False) as z:
        if "__meta__" not in z.files:
            raise ModelError("graph artifact has no __meta__")
        meta = json.loads(str(z["__meta__"]))
        if meta.get("format") != _GRAPH_FORMAT:
            raise ModelError("unsupported graph artifact format")
        builder = GraphModelBuilder.__new__(GraphModelBuilder)
        builder.name = str(meta["name"])
        builder.input_name = str(meta["input_name"])
        builder.input_shape = tuple(int(v) for v in meta["input_shape"])
        builder.input_q = _q_from_json(meta["input_q"])
        builder._tensors = {
            t["name"]: _TensorMeta(tuple(int(v) for v in t["shape"]), _q_from_json(t["q"]))
            for t in meta["tensors"]
        }
        ops: list[GraphOp] = []
        for i, entry in enumerate(meta["ops"]):
            kwargs = {}
            for field in _ARRAY_FIELDS:
                key = entry.get(field)
                if key:
                    kwargs[field] = np.array(z[key], copy=True)
            kernel = entry.get("kernel")
            stride = entry.get("stride")
            shape = entry.get("shape")
            op = GraphOp(
                kind=str(entry["kind"]),
                inputs=tuple(str(n) for n in entry["inputs"]),
                output=str(entry["output"]),
                output_q=_q_from_json(entry["output_q"]),
                activation=entry.get("activation"),
                clamp_min=int(entry.get("clamp_min", 0)),
                clamp_max=int(entry.get("clamp_max", 0)),
                kernel=tuple(int(v) for v in kernel) if kernel is not None else None,
                stride=tuple(int(v) for v in stride) if stride is not None else None,
                padding=entry.get("padding"),
                shape=tuple(int(v) for v in shape) if shape is not None else None,
                **kwargs,
            )
            ops.append(op)
        builder._ops = ops
        builder._last_output = ops[-1].output if ops else None
    return builder
