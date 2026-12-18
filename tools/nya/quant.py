"""Quantization primitives shared by the compiler, simulator and tools.

The integer formulas here must stay bit-exact with the C reference kernels
(src/core/dense_ref.c):
    acc  = bias + sum_i (x[i] - in_zp) * (w[i] - w_zp)
    prod = acc * multiplier
    q    = round_half_away(prod / 2^(31 - shift)) + out_zp, saturated to dtype
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
QUANT_MAX_SHIFT = 30


@dataclass(frozen=True)
class DtypeInfo:
    name: str
    c_name: str
    np_dtype: type
    minimum: int | None
    maximum: int | None
    size: int
    is_float: bool = False


DTYPES: dict[str, DtypeInfo] = {
    "u8": DtypeInfo("u8", "NYA_DTYPE_U8", np.uint8, 0, 255, 1),
    "s8": DtypeInfo("s8", "NYA_DTYPE_S8", np.int8, -128, 127, 1),
    "u16": DtypeInfo("u16", "NYA_DTYPE_U16", np.uint16, 0, 65535, 2),
    "s16": DtypeInfo("s16", "NYA_DTYPE_S16", np.int16, -32768, 32767, 2),
    "u32": DtypeInfo("u32", "NYA_DTYPE_U32", np.uint32, 0, 4294967295, 4),
    "s32": DtypeInfo("s32", "NYA_DTYPE_S32", np.int32, INT32_MIN, INT32_MAX, 4),
    "f32": DtypeInfo("f32", "NYA_DTYPE_F32", np.float32, None, None, 4, is_float=True),
}

QUANTIZED_DTYPES = ("u8", "s8")


def dtype_info(name: str) -> DtypeInfo:
    try:
        return DTYPES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}") from None


def dtype_range(name: str) -> tuple[int, int]:
    info = dtype_info(name)
    if info.minimum is None or info.maximum is None:
        raise ValueError(f"dtype {name!r} is not an integer dtype")
    return info.minimum, info.maximum


def round_half_away(x: float) -> int:
    """Rounds to nearest integer, ties away from zero."""
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


@dataclass(frozen=True)
class AffineQuant:
    """Affine quantization: real = scale * (q - zero_point)."""

    dtype: str
    scale: float
    zero_point: int

    def __post_init__(self) -> None:
        info = dtype_info(self.dtype)
        if info.is_float:
            raise ValueError(f"dtype {self.dtype!r} cannot be quantized")
        if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)):
            raise ValueError("scale must be a number")
        scale = float(self.scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be positive and finite, got {self.scale!r}")
        object.__setattr__(self, "scale", scale)
        if isinstance(self.zero_point, bool) or not isinstance(self.zero_point, (int, np.integer)):
            raise ValueError("zero_point must be an integer")
        zp = int(self.zero_point)
        if not (info.minimum <= zp <= info.maximum):
            raise ValueError(
                f"zero_point {zp} is out of range for {self.dtype} "
                f"[{info.minimum}, {info.maximum}]"
            )
        object.__setattr__(self, "zero_point", zp)


def quantize(values, q: AffineQuant) -> np.ndarray:
    """Quantizes float values with round-half-away-from-zero and saturation."""
    arr = np.asarray(values, dtype=np.float64)
    scaled = arr / q.scale
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), -np.floor(-scaled + 0.5))
    qi = rounded.astype(np.int64) + q.zero_point
    lo, hi = dtype_range(q.dtype)
    qi = np.clip(qi, lo, hi)
    return qi.astype(dtype_info(q.dtype).np_dtype)


def quantize_float32(values, q: AffineQuant) -> np.ndarray:
    """Float32-faithful quantization matching the C psyche NN block.

    The C side computes `v / scale + zp` in float32, rounds half away from zero
    and saturates; using this helper for NN-block inputs keeps the Python
    simulator and the C engine consistent on grid boundaries (e.g. 0.1 with
    scale 1/255).
    """
    arr = np.asarray(values, dtype=np.float32)
    scale = np.float32(q.scale)
    zp = np.float32(q.zero_point)
    lo, hi = dtype_range(q.dtype)
    scaled = (arr / scale + zp).astype(np.float32)
    # Avoid invalid-cast warnings for NaN/inf; those entries map to `lo` below,
    # matching the C check `if (!(scaled >= lo)) qi = lo;`.
    safe = np.where(np.isfinite(scaled), scaled, np.float32(0.0))
    pos = (safe + np.float32(0.5)).astype(np.float32).astype(np.int64)
    neg = -((-safe) + np.float32(0.5)).astype(np.float32).astype(np.int64)
    qi = np.where(safe >= 0.0, pos, neg)
    qi = np.where(scaled > hi, hi, qi)
    qi = np.where(~(scaled >= lo), lo, qi)
    qi = np.clip(qi, lo, hi)
    return qi.astype(dtype_info(q.dtype).np_dtype)


def dequantize(q_values, q: AffineQuant) -> np.ndarray:
    """Per-tensor dequantization in float32, matching nya_dequantize()."""
    arr = np.asarray(q_values)
    q64 = arr.astype(np.int64) - q.zero_point
    return (q64.astype(np.float32) * np.float32(q.scale)).astype(np.float32)


def compute_requant_multiplier_shift(
    in_scale: float, weight_scale: float, out_scale: float
) -> tuple[int, int]:
    """Returns (multiplier, shift) for the reference requantization.

    The real multiplier M = in_scale * weight_scale / out_scale is represented
    as multiplier * 2^(shift - 31), with multiplier in [2^30, 2^31].
    """
    m_real = (float(in_scale) * float(weight_scale)) / float(out_scale)
    if not math.isfinite(m_real) or m_real <= 0.0:
        raise ValueError(f"invalid requantization scale {m_real!r}")
    fraction, shift = math.frexp(m_real)  # m_real = fraction * 2^shift, fraction in [0.5, 1)
    multiplier = round_half_away(fraction * float(1 << 31))
    if multiplier >= (1 << 31):
        multiplier >>= 1
        shift += 1
    if multiplier < 1 or multiplier > INT32_MAX:
        raise ValueError(f"requantization multiplier out of range: {multiplier}")
    if shift < -QUANT_MAX_SHIFT or shift > QUANT_MAX_SHIFT:
        raise ValueError(f"requantization shift out of range: {shift}")
    return multiplier, shift


def requantize_array(acc, multipliers, shifts, out_zp: int, out_dtype: str) -> np.ndarray:
    """Vectorized reference requantization, bit-exact with requantize()/C.

    acc: int array shaped [..., channels]; multipliers/shifts: arrays over the
    channel dimension (broadcastable); returns int64 array clamped to dtype.
    """
    a = np.asarray(acc, dtype=np.int64)
    mult = np.asarray(multipliers, dtype=np.int64)
    sh = np.asarray(shifts, dtype=np.int64)
    rshift = 31 - sh
    if np.any(rshift < 1) or np.any(rshift > 61):
        raise ValueError("requantization shift out of range")
    prod = a * mult
    mag = np.abs(prod)
    rounded = (mag + np.left_shift(np.int64(1), rshift - 1)) >> rshift
    q = np.where(prod >= 0, rounded, -rounded) + int(out_zp)
    lo, hi = dtype_range(out_dtype)
    return np.clip(q, lo, hi).astype(np.int64)


def requantize(
    acc: int, multiplier: int, shift: int, out_zp: int, out_dtype: str
) -> int:
    """Reference requantization, bit-exact with dense_ref.c."""
    rshift = 31 - int(shift)
    if rshift < 1 or rshift > 61:
        raise ValueError(f"requantization shift out of range: {shift}")
    prod = int(acc) * int(multiplier)
    mag = prod if prod >= 0 else -prod
    rounded = (mag + (1 << (rshift - 1))) >> rshift
    q = (rounded if prod >= 0 else -rounded) + int(out_zp)
    lo, hi = dtype_range(out_dtype)
    return min(max(q, lo), hi)
