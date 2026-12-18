import numpy as np
import pytest

from nya.quant import (
    AffineQuant,
    compute_requant_multiplier_shift,
    dequantize,
    dtype_range,
    quantize,
    requantize,
    round_half_away,
)


@pytest.mark.parametrize(
    "x,expected",
    [
        (0.0, 0),
        (0.49, 0),
        (0.5, 1),
        (1.5, 2),
        (2.5, 3),
        (-0.49, 0),
        (-0.5, -1),
        (-1.5, -2),
        (-2.5, -3),
    ],
)
def test_round_half_away(x, expected):
    assert round_half_away(x) == expected


def test_affine_quant_validation():
    AffineQuant("u8", 1.0 / 255.0, 0)
    AffineQuant("s8", 0.5, -128)
    with pytest.raises(ValueError):
        AffineQuant("u8", 0.0, 0)
    with pytest.raises(ValueError):
        AffineQuant("u8", -1.0, 0)
    with pytest.raises(ValueError):
        AffineQuant("u8", float("nan"), 0)
    with pytest.raises(ValueError):
        AffineQuant("u8", 1.0, 256)
    with pytest.raises(ValueError):
        AffineQuant("s8", 1.0, 128)
    with pytest.raises(ValueError):
        AffineQuant("f32", 1.0, 0)
    with pytest.raises(ValueError):
        AffineQuant("u16", 1.0, -1)


def test_dtype_range():
    assert dtype_range("u8") == (0, 255)
    assert dtype_range("s8") == (-128, 127)
    with pytest.raises(ValueError):
        dtype_range("f32")


def test_quantize_dequantize_u8():
    q = AffineQuant("u8", 1.0 / 255.0, 0)
    x = np.array([0.0, 0.5, 1.0, 2.0, -1.0])
    qi = quantize(x, q)
    assert qi.dtype == np.uint8
    assert qi.tolist() == [0, 128, 255, 255, 0]
    deq = dequantize(qi, q)
    assert deq.dtype == np.float32
    assert np.allclose(deq, [0.0, 128.0 / 255.0, 1.0, 1.0, 0.0], atol=1e-7)


def test_quantize_dequantize_s8_with_zero_point():
    q = AffineQuant("s8", 1.0 / 64.0, 0)
    x = np.array([-1.0, 0.0, 1.0])
    qi = quantize(x, q)
    assert qi.dtype == np.int8
    assert qi.tolist() == [-64, 0, 64]
    deq = dequantize(qi, q)
    assert np.allclose(deq, [-1.0, 0.0, 1.0], atol=1e-7)


def test_requant_multiplier_exact_simple():
    # M = 1.0 -> multiplier = 2^30, shift = 1
    assert compute_requant_multiplier_shift(1.0, 1.0, 1.0) == (1 << 30, 1)
    mult, shift = compute_requant_multiplier_shift(1.0, 1.0, 1.0)
    assert requantize(5, mult, shift, 0, "s32") == 5
    assert requantize(-5, mult, shift, 0, "s32") == -5
    assert requantize(0, mult, shift, 128, "u8") == 128
    assert requantize(1000, mult, shift, 128, "u8") == 255
    assert requantize(-1000, mult, shift, 128, "u8") == 0


def test_requant_rounding_half_away():
    # M = 0.5
    assert compute_requant_multiplier_shift(0.5, 1.0, 1.0) == (1 << 30, 0)
    mult, shift = compute_requant_multiplier_shift(0.5, 1.0, 1.0)
    cases = [(1, 1), (-1, -1), (3, 2), (-3, -2), (2, 1), (-2, -1), (0, 0)]
    for acc, expected in cases:
        assert requantize(acc, mult, shift, 0, "s32") == expected


def test_requant_multiplier_accuracy():
    rng = np.random.default_rng(1)
    for _ in range(200):
        in_scale = 10.0 ** rng.uniform(-4, -1)
        w_scale = 10.0 ** rng.uniform(-3, -1)
        out_scale = 10.0 ** rng.uniform(-3, -1)
        mult, shift = compute_requant_multiplier_shift(in_scale, w_scale, out_scale)
        assert (1 << 30) <= mult <= (1 << 31) - 1
        assert -30 <= shift <= 30
        m_approx = mult * (2.0 ** (shift - 31))
        m_real = in_scale * w_scale / out_scale
        assert abs(m_approx - m_real) <= m_real * (2.0 ** -30)
        for acc in (0, 1, -1, 12345, -12345, 10**7, -(10**7)):
            got = requantize(acc, mult, shift, 0, "s32")
            expected = round_half_away(acc * m_real)
            assert abs(got - expected) <= 1


def test_requant_rejects_bad_shift():
    with pytest.raises(ValueError):
        requantize(1, 1 << 30, 31, 0, "s32")
    with pytest.raises(ValueError):
        requantize(1, 1 << 30, -31, 0, "s32")
