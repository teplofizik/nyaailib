import math

import numpy as np
import pytest

from nya.luts import build_activation_lut
from nya.quant import AffineQuant, dequantize, dtype_range, round_half_away


def _sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@pytest.mark.parametrize(
    "kind,fn,in_dtype,out_dtype",
    [
        ("sigmoid", _sigmoid, "s8", "u8"),
        ("sigmoid", _sigmoid, "u8", "s8"),
        ("tanh", math.tanh, "s8", "s8"),
        ("tanh", math.tanh, "u8", "u8"),
    ],
)
def test_lut_matches_formula(kind, fn, in_dtype, out_dtype):
    in_q = AffineQuant(in_dtype, 0.05, 0 if in_dtype == "s8" else 128)
    out_q = AffineQuant(out_dtype, 1.0 / 255.0, 0 if out_dtype == "u8" else 0)
    lut = build_activation_lut(kind, in_q, out_q)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8 if out_dtype == "u8" else np.int8

    in_lo, _ = dtype_range(in_dtype)
    out_lo, out_hi = dtype_range(out_dtype)
    for idx in range(256):
        q = idx + in_lo
        x = in_q.scale * (q - in_q.zero_point)
        expected = round_half_away(fn(x) / out_q.scale) + out_q.zero_point
        expected = min(max(expected, out_lo), out_hi)
        assert int(lut[idx]) == expected


def test_sigmoid_lut_monotonic_and_midpoint():
    in_q = AffineQuant("s8", 0.05, 0)
    out_q = AffineQuant("u8", 1.0 / 255.0, 0)
    lut = build_activation_lut("sigmoid", in_q, out_q).astype(np.int64)
    assert np.all(np.diff(lut) >= 0)
    assert lut[0] == 0
    assert lut[255] == 255
    # idx 128 -> q=0 -> x=0 -> sigmoid(0)=0.5 -> 0.5*255 = 127.5 -> 128
    assert lut[128] == 128


def test_tanh_lut_monotonic_and_midpoint():
    in_q = AffineQuant("s8", 0.05, 0)
    out_q = AffineQuant("s8", 1.0 / 128.0, 0)
    lut = build_activation_lut("tanh", in_q, out_q).astype(np.int64)
    assert np.all(np.diff(lut) >= 0)
    assert lut[0] == -128  # tanh(-6.4) ~= -0.99999 -> -127.999 -> saturates to -128
    assert lut[255] == 127
    assert lut[128] == 0  # x = 0


def test_lut_dequantized_error_is_small():
    in_q = AffineQuant("s8", 0.05, 0)
    out_q = AffineQuant("u8", 1.0 / 255.0, 0)
    lut = build_activation_lut("sigmoid", in_q, out_q)
    xs = np.arange(-128, 128)
    real_in = in_q.scale * xs
    got = dequantize(lut, out_q).astype(np.float64)
    expected = np.array([_sigmoid(float(v)) for v in real_in])
    # quantized output error is at most half an output step (plus float32 slack)
    assert np.max(np.abs(got - expected)) <= 0.5 / 255.0 + 1e-5


def test_lut_rejects_unknown_activation():
    q = AffineQuant("s8", 0.05, 0)
    with pytest.raises(ValueError):
        build_activation_lut("relu", q, q)
