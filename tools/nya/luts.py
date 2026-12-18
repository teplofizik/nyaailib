"""Lookup table builders for quantized sigmoid/tanh activations.

A LUT maps every possible quantized input value (indexed by q - dtype_min)
to the quantized output value on the output tensor's grid.
"""

from __future__ import annotations

import math

import numpy as np

from .quant import AffineQuant, dtype_info, dtype_range, round_half_away


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def build_activation_lut(kind: str, in_q: AffineQuant, out_q: AffineQuant) -> np.ndarray:
    if kind == "sigmoid":
        fn = _sigmoid
    elif kind == "tanh":
        fn = math.tanh
    else:
        raise ValueError(f"no LUT for activation {kind!r}")

    in_info = dtype_info(in_q.dtype)
    out_info = dtype_info(out_q.dtype)
    in_lo, in_hi = dtype_range(in_q.dtype)
    out_lo, out_hi = dtype_range(out_q.dtype)

    values = []
    for q in range(in_lo, in_hi + 1):
        x = in_q.scale * (q - in_q.zero_point)
        y = fn(x)
        qy = round_half_away(y / out_q.scale) + out_q.zero_point
        qy = min(max(qy, out_lo), out_hi)
        values.append(qy)
    assert len(values) == 256
    return np.asarray(values, dtype=out_info.np_dtype)
