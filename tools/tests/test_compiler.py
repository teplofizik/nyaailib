import numpy as np
import pytest

from nya import (
    ActivationLayer,
    AffineQuant,
    DenseLayer,
    ModelError,
    ModelSpec,
    compile_model,
)
from nya.quant import dtype_range


def _q(scale=0.05, dtype="s8", zp=0):
    return AffineQuant(dtype, scale, zp)


def _dense(in_dim, out_dim, *, seed=0, output_q=None, bias=True, scales=None, wzp=None, w=None):
    rng = np.random.default_rng(seed)
    if w is None:
        w = rng.integers(-30, 31, size=(out_dim, in_dim), dtype=np.int16).astype(np.int8)
    if scales is None:
        scales = np.full(out_dim, 0.01, dtype=np.float64)
    if output_q is None:
        output_q = _q()
    b = rng.integers(-50, 51, size=out_dim).astype(np.int32) if bias else None
    return DenseLayer(weights=w, weight_scales=scales, output_q=output_q, bias=b, weight_zero_points=wzp)


def test_single_dense_has_no_arena():
    spec = ModelSpec("single", AffineQuant("u8", 1.0 / 255.0, 0), [_dense(4, 3)])
    m = compile_model(spec)
    assert m.arena_bytes == 0
    # tensors: input, output, weights, bias
    assert [t.role for t in m.tensors] == ["input", "output", "weights", "bias"]
    node = m.nodes[0]
    assert node.kind == "dense"
    assert node.weights_tensor == 2
    assert node.bias_tensor == 3
    assert m.tensors[node.weights_tensor].shape == (3, 4)
    assert m.tensors[node.weights_tensor].dtype == "s8"
    assert m.tensors[node.bias_tensor].dtype == "s32"
    assert m.output_q == _q()
    assert m.output_count == 3
    assert m.input_count == 4


def test_dense_without_bias_has_no_bias_tensor():
    spec = ModelSpec("nobias", AffineQuant("u8", 1.0 / 255.0, 0), [_dense(4, 3, bias=False)])
    m = compile_model(spec)
    assert [t.role for t in m.tensors] == ["input", "output", "weights"]
    assert m.nodes[0].bias_tensor is None


def test_arena_plan_reuse_and_alignment():
    # Intermediate sizes (bytes): 20 -> aligned 32, 4 -> 16, 8 -> 16.
    layers = [
        _dense(4, 20, seed=1),
        _dense(20, 4, seed=2),
        _dense(4, 8, seed=3),
        _dense(8, 2, seed=4),
    ]
    spec = ModelSpec("plan", AffineQuant("u8", 1.0 / 255.0, 0), layers)
    m = compile_model(spec)
    by_index = {t.index: t for t in m.tensors}
    # activation tensors: 0 input, 1..3 intermediates, 4 output
    assert [by_index[i].role for i in range(5)] == [
        "input",
        "activation",
        "activation",
        "activation",
        "output",
    ]
    off1 = by_index[1].arena_offset
    off2 = by_index[2].arena_offset
    off3 = by_index[3].arena_offset
    assert (off1, off2, off3) == (0, 32, 0)  # tensor 3 reuses tensor 1's buffer
    assert m.arena_bytes == 48
    for t in m.tensors:
        if t.role == "activation":
            assert t.arena_offset % 16 == 0
            assert t.arena_offset + t.shape[0] <= m.arena_bytes
    assert by_index[0].arena_offset is None
    assert by_index[4].arena_offset is None


def test_simulate_known_values():
    w = np.array([[2, -1], [1, 1]], dtype=np.int8)
    scales = np.array([0.5, 0.25], dtype=np.float64)
    bias = np.array([10, -20], dtype=np.int32)
    layer = DenseLayer(
        weights=w,
        weight_scales=scales,
        output_q=_q(0.25),
        bias=bias,
    )
    spec = ModelSpec("known", AffineQuant("u8", 1.0, 0), [layer])
    m = compile_model(spec)
    out, buffers = m.simulate([10, 20], return_all=True)
    assert out.dtype == np.int8
    assert out.tolist() == [20, 10]
    assert set(buffers.keys()) == {0, 1}
    assert buffers[1].tolist() == [20, 10]


def test_simulate_per_channel_weight_zero_points():
    w = np.array([[10, 20]], dtype=np.int8)
    layer = DenseLayer(
        weights=w,
        weight_scales=np.array([0.01]),
        output_q=_q(0.01, dtype="u8", zp=100),
        bias=None,
        weight_zero_points=np.array([5], dtype=np.int32),
    )
    spec = ModelSpec("wzp", AffineQuant("s8", 0.01, 0), [layer])
    m = compile_model(spec)
    # acc = (3-0)*(10-5) + (4-0)*(20-5) = 15 + 60 = 75
    # M = 0.01*0.01/0.01 = 0.01 -> requant = round(0.75) = 1, + zp 100 = 101
    x = np.array([3, 4], dtype=np.int8)
    assert m.simulate(x).tolist() == [101]


def test_simulate_activation_relu_and_relu6():
    base = ModelSpec(
        "acts",
        AffineQuant("s8", 0.05, 0),
        [
            _dense(2, 3, output_q=_q(0.05)),
            ActivationLayer("relu", _q(0.05)),
            _dense(3, 3, output_q=_q(0.02)),
            ActivationLayer("relu6", _q(0.02)),
        ],
    )
    m = compile_model(base)
    # relu6 clamp: 6 / 0.02 = 300 -> clamped to dtype max 127
    relu6_node = m.nodes[3]
    assert relu6_node.clamp_min == 0
    assert relu6_node.clamp_max == 127
    assert m.nodes[1].clamp_min == 0 and m.nodes[1].clamp_max == 127

    # With scale 1.0 => relu6 clamps at q=6
    spec = ModelSpec(
        "relu6",
        AffineQuant("u8", 1.0, 0),
        [
            DenseLayer(
                weights=np.array([[1, 1]], dtype=np.int8),
                weight_scales=np.array([1.0]),
                output_q=AffineQuant("u8", 1.0, 0),
                bias=np.array([0], dtype=np.int32),
            ),
            ActivationLayer("relu", AffineQuant("u8", 1.0, 0)),
            ActivationLayer("relu6", AffineQuant("u8", 1.0, 0)),
        ],
    )
    m2 = compile_model(spec)
    assert m2.simulate([1, 2]).tolist() == [3]
    assert m2.simulate([10, 10]).tolist() == [6]
    assert m2.nodes[2].clamp_min == 0 and m2.nodes[2].clamp_max == 6


def test_simulate_chain_with_activations_matches_lengths():
    spec = ModelSpec(
        "mix",
        AffineQuant("u8", 1.0 / 255.0, 0),
        [
            _dense(8, 12, seed=1, output_q=_q(0.02)),
            ActivationLayer("relu", _q(0.02)),
            _dense(12, 10, seed=2, output_q=_q(0.05)),
            ActivationLayer("relu6", _q(0.05)),
            _dense(10, 6, seed=3, output_q=_q(0.05)),
            ActivationLayer("sigmoid", AffineQuant("u8", 1.0 / 255.0, 0)),
            _dense(6, 4, seed=4, output_q=_q(0.04)),
            ActivationLayer("tanh", AffineQuant("s8", 1.0 / 128.0, 0)),
        ],
    )
    m = compile_model(spec)
    assert len(m.nodes) == 8
    assert [n.output_count for n in m.nodes] == [12, 12, 10, 10, 6, 6, 4, 4]
    assert m.output_q == AffineQuant("s8", 1.0 / 128.0, 0)
    assert m.output_count == 4
    # LUTs exist only for sigmoid/tanh nodes
    assert [n.lut is not None for n in m.nodes] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    for n in m.nodes:
        if n.lut is not None:
            assert n.lut.shape == (256,)
    out = m.simulate(np.zeros(8, dtype=np.uint8))
    assert out.shape == (4,)
    assert out.dtype == np.int8
    lo, hi = dtype_range("s8")
    assert np.all((out >= lo) & (out <= hi))


def test_overflow_guard():
    w = np.full((1, 70000), 127, dtype=np.int8)
    layer = DenseLayer(
        weights=w,
        weight_scales=np.array([1.0]),
        output_q=_q(1.0),
        bias=None,
    )
    spec = ModelSpec("overflow", AffineQuant("u8", 1.0, 0), [layer])
    with pytest.raises(ModelError, match="overflow"):
        compile_model(spec)


def test_bad_name_and_empty_layers():
    with pytest.raises(ModelError):
        compile_model(ModelSpec("bad-name", AffineQuant("u8", 1.0, 0), [_dense(2, 2)]))
    with pytest.raises(ModelError):
        compile_model(ModelSpec("empty", AffineQuant("u8", 1.0, 0), []))
    with pytest.raises(ModelError):
        compile_model(ModelSpec("actonly", AffineQuant("u8", 1.0, 0), [ActivationLayer("relu", _q(1.0, "u8"))]))


def test_bad_io_quantization():
    with pytest.raises(ModelError):
        compile_model(ModelSpec("u16in", AffineQuant("u16", 1.0, 0), [_dense(2, 2)]))
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec("u16out", AffineQuant("u8", 1.0, 0), [_dense(2, 2, output_q=AffineQuant("u16", 1.0, 0))])
        )


def test_bad_dense_params():
    base_q = AffineQuant("u8", 1.0, 0)
    # mismatched input size between layers
    with pytest.raises(ModelError, match="expected input size"):
        compile_model(ModelSpec("chain", base_q, [_dense(4, 3), _dense(5, 2)]))
    # 1-D weights
    with pytest.raises(ModelError):
        compile_model(ModelSpec("w1d", base_q, [_dense(4, 3, w=np.zeros(4, dtype=np.int8))]))
    # float weights
    with pytest.raises(ModelError):
        compile_model(ModelSpec("wf", base_q, [_dense(4, 3, w=np.zeros((3, 4), dtype=np.float32))]))
    # weights out of int8 range
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec("wr", base_q, [_dense(4, 3, w=np.full((3, 4), 200, dtype=np.int16))])
        )
    # bad scales
    for bad in ([0.0, 0.0, 0.0], [-1.0, 0.1, 0.1], [1.0, 2.0]):
        with pytest.raises(ModelError):
            compile_model(ModelSpec("ws", base_q, [_dense(4, 3, scales=np.array(bad))]))
    with pytest.raises(ModelError):
        compile_model(ModelSpec("wnan", base_q, [_dense(4, 3, scales=np.array([np.nan, 0.1, 0.1]))]))
    # bad bias shape
    layer = _dense(4, 3)
    layer.bias = np.zeros(2, dtype=np.int32)
    with pytest.raises(ModelError):
        compile_model(ModelSpec("bs", base_q, [layer]))
    # bad weight zero points
    with pytest.raises(ModelError):
        compile_model(ModelSpec("wzp", base_q, [_dense(4, 3, wzp=np.zeros(2, dtype=np.int32))]))
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec("wzp2", base_q, [_dense(4, 3, wzp=np.full(3, 200, dtype=np.int32))])
        )


def test_bad_activation():
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec(
                "relu_mismatch",
                AffineQuant("s8", 0.05, 0),
                [_dense(2, 2, output_q=_q(0.05)), ActivationLayer("relu", _q(0.04))],
            )
        )
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec(
                "unknown",
                AffineQuant("s8", 0.05, 0),
                [_dense(2, 2, output_q=_q(0.05)), ActivationLayer("gelu", _q(0.05))],
            )
        )
    with pytest.raises(ModelError):
        compile_model(
            ModelSpec(
                "relu6_q",
                AffineQuant("s8", 0.05, 0),
                [_dense(2, 2, output_q=_q(0.05)), ActivationLayer("relu6", _q(0.05, zp=1))],
            )
        )


def test_simulate_input_validation():
    spec = ModelSpec("io", AffineQuant("u8", 1.0, 0), [_dense(2, 2)])
    m = compile_model(spec)
    with pytest.raises(ModelError):
        m.simulate([1, 2, 3])
    with pytest.raises(ModelError):
        m.simulate([1, 300])
    with pytest.raises(ModelError):
        m.simulate([1.0, 2.0])
    with pytest.raises(ModelError):
        m.simulate(np.array([[1, 2]]))
