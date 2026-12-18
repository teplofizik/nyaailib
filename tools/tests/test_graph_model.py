import numpy as np
import pytest

from nya import (
    AffineQuant,
    GraphModelBuilder,
    ModelError,
    compile_graph,
    emit_c_model,
    load_graph_model,
    save_graph_model,
)
from nya.compiler import conv_pads
from nya.luts import build_activation_lut
from nya.quant import (
    compute_requant_multiplier_shift,
    dequantize,
    dtype_range,
    quantize,
    requantize,
    round_half_away,
)


def _out_hw(h, w, kh, kw, sh, sw, padding):
    if padding == "same":
        return (h + sh - 1) // sh, (w + sw - 1) // sw
    return (h - kh) // sh + 1, (w - kw) // sw + 1


def naive_conv(x, x_q, w, scales, out_q, stride, padding, bias=None, wzp=None):
    H, W, C = x.shape
    O, kh, kw, I = w.shape
    assert I == C
    sh, sw = stride
    OH, OW = _out_hw(H, W, kh, kw, sh, sw, padding)
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, padding)
    mult_shifts = [compute_requant_multiplier_shift(x_q.scale, float(s), out_q.scale) for s in scales]
    out = np.empty((OH, OW, O), dtype=np.int64)
    for oh in range(OH):
        for ow in range(OW):
            for oc in range(O):
                acc = int(bias[oc]) if bias is not None else 0
                wzp_c = int(wzp[oc]) if wzp is not None else 0
                for ky in range(kh):
                    ih = oh * sh + ky - pad_top
                    if not (0 <= ih < H):
                        continue
                    for kx in range(kw):
                        iw = ow * sw + kx - pad_left
                        if not (0 <= iw < W):
                            continue
                        for ic in range(C):
                            acc += (int(x[ih, iw, ic]) - x_q.zero_point) * (
                                int(w[oc, ky, kx, ic]) - wzp_c
                            )
                m, s = mult_shifts[oc]
                out[oh, ow, oc] = requantize(acc, m, s, out_q.zero_point, out_q.dtype)
    return out


def naive_dwconv(x, x_q, w, scales, out_q, stride, padding, bias=None, wzp=None):
    H, W, C = x.shape
    Cw, kh, kw = w.shape
    assert Cw == C
    sh, sw = stride
    OH, OW = _out_hw(H, W, kh, kw, sh, sw, padding)
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, padding)
    mult_shifts = [compute_requant_multiplier_shift(x_q.scale, float(s), out_q.scale) for s in scales]
    out = np.empty((OH, OW, C), dtype=np.int64)
    for oh in range(OH):
        for ow in range(OW):
            for c in range(C):
                acc = int(bias[c]) if bias is not None else 0
                wzp_c = int(wzp[c]) if wzp is not None else 0
                for ky in range(kh):
                    ih = oh * sh + ky - pad_top
                    if not (0 <= ih < H):
                        continue
                    for kx in range(kw):
                        iw = ow * sw + kx - pad_left
                        if not (0 <= iw < W):
                            continue
                        acc += (int(x[ih, iw, c]) - x_q.zero_point) * (
                            int(w[c, ky, kx]) - wzp_c
                        )
                m, s = mult_shifts[c]
                out[oh, ow, c] = requantize(acc, m, s, out_q.zero_point, out_q.dtype)
    return out


def naive_avgpool(x, q, kernel, stride, padding):
    H, W, C = x.shape
    kh, kw = kernel
    sh, sw = stride
    OH, OW = _out_hw(H, W, kh, kw, sh, sw, padding)
    pad_top, pad_left = conv_pads(H, W, kh, kw, sh, sw, OH, OW, padding)
    out = np.empty((OH, OW, C), dtype=np.int64)
    for oh in range(OH):
        for ow in range(OW):
            for c in range(C):
                total = 0
                count = 0
                for ky in range(kh):
                    ih = oh * sh + ky - pad_top
                    if not (0 <= ih < H):
                        continue
                    for kx in range(kw):
                        iw = ow * sw + kx - pad_left
                        if not (0 <= iw < W):
                            continue
                        total += int(x[ih, iw, c]) - q.zero_point
                        count += 1
                avg = round_half_away(total / count)
                val = q.zero_point + avg
                lo, hi = dtype_range(q.dtype)
                out[oh, ow, c] = min(max(val, lo), hi)
    return out


def _rand_q(rng, out_dim, low=0.004, high=0.02):
    return rng.uniform(low, high, size=out_dim).astype(np.float32).astype(np.float64)


def test_conv2d_same_and_valid_matches_scalar_reference():
    rng = np.random.default_rng(11)
    for padding, stride, kshape in [
        ("same", 1, (3, 3)),
        ("same", 2, (3, 3)),
        ("valid", 1, (2, 3)),
    ]:
        x_q = AffineQuant("u8", 0.02, 0)
        out_q = AffineQuant("s8", 0.03, 0)
        kh, kw = kshape
        O, I = 3, 2
        w = rng.integers(-20, 21, size=(O, kh, kw, I), dtype=np.int16).astype(np.int8)
        scales = _rand_q(rng, O)
        bias = rng.integers(-30, 31, size=O, dtype=np.int32)
        x_shape = (4, 5, I)
        b = GraphModelBuilder("convtest", x_shape, x_q)
        b.conv2d("input", "out", w, scales, out_q, stride=stride, padding=padding, bias=bias)
        compiled = compile_graph(b)
        OH, OW = _out_hw(*x_shape[:2], kh, kw, stride, stride, padding)
        assert compiled.output_shape == (OH, OW, O)
        for _ in range(4):
            x = rng.integers(0, 256, size=x_shape, dtype=np.int64)
            got = compiled.simulate(x).reshape(OH, OW, O)
            exp = naive_conv(x, x_q, w, scales, out_q, (stride, stride), padding, bias=bias)
            assert got.tolist() == exp.tolist()
        assert compiled.macs == OH * OW * O * kh * kw * I
        assert compiled.arena_bytes == 0  # single op: output goes straight to caller buffer


def test_conv2d_per_channel_weight_zero_points():
    rng = np.random.default_rng(12)
    x_q = AffineQuant("u8", 0.015, 128)
    out_q = AffineQuant("u8", 0.02, 64)
    w = rng.integers(-10, 11, size=(2, 2, 2, 3), dtype=np.int16).astype(np.int8)
    scales = _rand_q(rng, 2)
    wzp = np.array([-2, 3], dtype=np.int32)
    bias = np.array([5, -7], dtype=np.int32)
    b = GraphModelBuilder("convwzp", (5, 6, 3), x_q)
    b.conv2d("input", "out", w, scales, out_q, stride=2, padding="same", bias=bias,
             weight_zero_points=wzp)
    compiled = compile_graph(b)
    x = rng.integers(0, 256, size=(5, 6, 3), dtype=np.int64)
    got = compiled.simulate(x).reshape(compiled.output_shape)
    exp = naive_conv(x, x_q, w, scales, out_q, (2, 2), "same", bias=bias, wzp=wzp)
    assert got.tolist() == exp.tolist()


def test_depthwise_conv2d_matches_scalar_reference():
    rng = np.random.default_rng(13)
    x_q = AffineQuant("s8", 0.03, 0)
    out_q = AffineQuant("u8", 0.02, 128)
    C = 4
    w = rng.integers(-30, 31, size=(C, 3, 3), dtype=np.int16).astype(np.int8)
    scales = _rand_q(rng, C)
    bias = rng.integers(-50, 51, size=C, dtype=np.int32)
    for stride, padding in [(1, "same"), (2, "same"), (2, "valid")]:
        b = GraphModelBuilder("dwtest", (6, 7, C), x_q)
        b.depthwise_conv2d("input", "out", w, scales, out_q, stride=stride, padding=padding, bias=bias)
        compiled = compile_graph(b)
        OH, OW = _out_hw(6, 7, 3, 3, stride, stride, padding)
        assert compiled.output_shape == (OH, OW, C)
        x = rng.integers(-128, 128, size=(6, 7, C), dtype=np.int64)
        got = compiled.simulate(x).reshape(OH, OW, C)
        exp = naive_dwconv(x, x_q, w, scales, out_q, (stride, stride), padding, bias=bias)
        assert got.tolist() == exp.tolist()
        assert compiled.macs == OH * OW * C * 9


def test_avg_pool_matches_scalar_reference():
    rng = np.random.default_rng(14)
    q = AffineQuant("u8", 0.02, 100)
    for kernel, stride, padding, shape in [
        ((2, 3), (2, 3), "valid", (6, 9, 2)),
        ((3, 3), (2, 2), "same", (5, 7, 3)),
        ((2, 2), (2, 2), "valid", (4, 4, 1)),
    ]:
        b = GraphModelBuilder("pooltest", shape, q)
        b.avg_pool2d("input", "out", kernel=kernel, stride=stride, padding=padding)
        compiled = compile_graph(b)
        OH, OW = _out_hw(*shape[:2], kernel[0], kernel[1], stride[0], stride[1], padding)
        assert compiled.output_shape == (OH, OW, shape[2])
        x = rng.integers(0, 256, size=shape, dtype=np.int64)
        got = compiled.simulate(x).reshape(OH, OW, shape[2])
        exp = naive_avgpool(x, q, kernel, stride, padding)
        assert got.tolist() == exp.tolist()
        assert compiled.macs == 0


def test_dag_reshape_concat_and_activations():
    rng = np.random.default_rng(15)
    in_q = AffineQuant("u8", 1.0 / 255.0, 0)
    # input [2, 4, 1] -> branch A: avgpool to [1, 2, 1] -> reshape [2]
    #                  -> branch B: reshape [8] -> dense 8->4 (s8 0.05) -> relu
    #                     -> dense 4->4 (s8 0.05) -> sigmoid (u8 1/255, 0)
    #                  -> concat([4],[2]) = [6]
    q_logit = AffineQuant("s8", 0.05, 0)
    q_out = AffineQuant("u8", 1.0 / 255.0, 0)

    def wdense(out_dim, in_dim):
        w = rng.integers(-20, 21, size=(out_dim, in_dim), dtype=np.int16).astype(np.int8)
        scales = _rand_q(rng, out_dim)
        bias = rng.integers(-20, 21, size=out_dim, dtype=np.int32)
        return w, scales, bias

    w1, s1, b1 = wdense(4, 8)
    w2, s2, b2 = wdense(4, 4)

    b = GraphModelBuilder("dagtest", (2, 4, 1), in_q)
    b.avg_pool2d("input", "pooled", kernel=(2, 2), stride=(2, 2), padding="valid")
    b.reshape("pooled", "branch_a", (2,))
    b.reshape("input", "flat", (8,))
    b.dense("flat", "h", w1, s1, q_logit, bias=b1)
    b.activation("h", "h_relu", "relu")
    b.dense("h_relu", "logits", w2, s2, q_logit, bias=b2)
    b.activation("logits", "branch_b", "sigmoid", q_out)
    b.concat(["branch_b", "branch_a"], "out")
    compiled = compile_graph(b)

    assert compiled.input_shape == (2, 4, 1)
    assert compiled.output_shape == (6,)
    assert compiled.input_count == 8 and compiled.output_count == 6
    assert compiled.output_tensor == compiled.tensors.index(
        next(t for t in compiled.tensors if t.role == "output")
    ) or compiled.tensors[compiled.output_tensor].role == "output"
    # arena must be aligned and reuse buffers between branches
    for t in compiled.tensors:
        if t.role == "activation":
            assert t.arena_offset % 16 == 0
            assert t.arena_offset + t.shape[0] <= compiled.arena_bytes

    x = rng.integers(0, 256, size=(2, 4, 1), dtype=np.int64)
    got = compiled.simulate(x)
    assert got.dtype == np.uint8
    assert got.tolist() == compiled.simulate(x.reshape(-1)).tolist()

    # Independent scalar expected values
    xa = x.reshape(-1)
    flat = xa - in_q.zero_point
    mult_shifts1 = [compute_requant_multiplier_shift(in_q.scale, float(s), q_logit.scale) for s in s1]
    h = []
    for k in range(4):
        acc = int(b1[k]) + sum(int(w1[k, i]) * int(flat[i]) for i in range(8))
        m, s = mult_shifts1[k]
        q = requantize(acc, m, s, q_logit.zero_point, q_logit.dtype)
        h.append(max(q, 0))  # relu same s8 grid, zero_point 0
    mult_shifts2 = [compute_requant_multiplier_shift(q_logit.scale, float(s), q_logit.scale) for s in s2]
    logits = []
    for k in range(4):
        acc = int(b2[k]) + sum(int(w2[k, i]) * int(h[i]) for i in range(4))
        m, s = mult_shifts2[k]
        logits.append(requantize(acc, m, s, q_logit.zero_point, q_logit.dtype))
    lut = build_activation_lut("sigmoid", q_logit, q_out)
    branch_b = [int(lut[q + 128]) for q in logits]
    pooled = naive_avgpool(x, in_q, (2, 2), (2, 2), "valid").reshape(-1)
    exp = branch_b + pooled.tolist()
    assert got.tolist() == exp


def test_graph_serialization_roundtrip(tmp_path):
    rng = np.random.default_rng(16)
    in_q = AffineQuant("u8", 0.02, 0)
    w = rng.integers(-20, 21, size=(2, 3, 3, 2), dtype=np.int16).astype(np.int8)
    s = _rand_q(rng, 2)
    b = GraphModelBuilder("savetest", (4, 4, 2), in_q)
    b.conv2d("input", "c", w, s, AffineQuant("s8", 0.03, 0), stride=2, padding="same",
             bias=np.array([3, -4], dtype=np.int32))
    b.avg_pool2d("c", "p", kernel=2, stride=1, padding="valid")
    b.activation("p", "a", "relu")
    b.reshape("a", "out", (2,))  # p: (1, 2, 1) -> 2 values
    compiled = compile_graph(b)

    path = tmp_path / "graph_spec.npz"
    save_graph_model(b, path)
    assert path.is_file()
    loaded = load_graph_model(path)
    compiled2 = compile_graph(loaded)
    assert compiled2.name == compiled.name
    assert compiled2.input_shape == compiled.input_shape
    assert compiled2.output_shape == compiled.output_shape
    assert compiled2.macs == compiled.macs
    assert compiled2.arena_bytes == compiled.arena_bytes
    x = rng.integers(0, 256, size=(4, 4, 2), dtype=np.int64)
    assert compiled.simulate(x).tolist() == compiled2.simulate(x).tolist()
    # header/source structure
    header, source = emit_c_model(compiled)
    assert "NYA_OP_CONV2D" in source
    assert ".kernel_h = 3u, .kernel_w = 3u" in source
    assert ".stride_h = 2u, .stride_w = 2u" in source
    assert ".padding = NYA_PADDING_SAME" in source
    assert "NYA_OP_AVG_POOL2D" in source
    assert "NYA_OP_ACTIVATION" in source
    assert "NYA_OP_RESHAPE" in source
    assert f".output = {compiled.output_tensor}u," in source
    assert f".input = {compiled.input_tensor}u," in source


def test_concat_export_structure():
    q = AffineQuant("u8", 1.0 / 255.0, 0)
    b = GraphModelBuilder("ctest", (2, 2, 1), q)
    b.reshape("input", "a", (4,))
    b.reshape("input", "b", (4,))
    b.concat(["a", "b"], "out")
    compiled = compile_graph(b)
    _, source = emit_c_model(compiled)
    assert "NYA_OP_CONCAT" in source
    assert ".input2 = " in source
    assert compiled.output_shape == (8,)
    x = np.arange(4, dtype=np.uint8).reshape(1, 2, 2).transpose(1, 2, 0)
    assert compiled.simulate(x).tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_graph_builder_validation():
    rng = np.random.default_rng(17)
    q = AffineQuant("u8", 1.0 / 255.0, 0)
    qs = AffineQuant("s8", 0.05, 0)
    with pytest.raises(ModelError):
        GraphModelBuilder("bad-name", (2, 2, 1), q)
    with pytest.raises(ModelError):
        GraphModelBuilder("ok", (0, 2), q)
    with pytest.raises(ModelError):
        GraphModelBuilder("ok", (2, 2), AffineQuant("u16", 1.0, 0))
    b = GraphModelBuilder("ok", (4, 4, 2), q)
    w4 = rng.integers(-5, 6, size=(3, 3, 3, 2), dtype=np.int16).astype(np.int8)
    s3 = _rand_q(rng, 3)
    with pytest.raises(ModelError):
        b.conv2d("nope", "x", w4, s3, qs)
    with pytest.raises(ModelError):
        b.conv2d("input", "x", w4, s3, qs, padding="full")
    with pytest.raises(ModelError):
        b.conv2d("input", "x", w4, s3, qs, stride=0)
    with pytest.raises(ModelError):
        b.conv2d("input", "x", w4[:, :, :, :1], s3, qs)  # wrong in channels
    with pytest.raises(ModelError):
        b.conv2d("input", "x", w4, s3[:2], qs)  # wrong scales length
    with pytest.raises(ModelError):
        b.conv2d("input", "x", w4, s3, AffineQuant("u16", 1.0, 0))  # unsupported output dtype
    with pytest.raises(ModelError):
        b.depthwise_conv2d("input", "x", w4[0], s3, qs)  # [3,3,2] != [C,kh,kw]
    with pytest.raises(ModelError):
        b.avg_pool2d("input", "x", kernel=(0, 2), stride=1)
    with pytest.raises(ModelError):
        b.avg_pool2d("input", "x", kernel=20, stride=1, padding="valid")  # smaller than kernel
    with pytest.raises(ModelError):
        b.reshape("input", "x", (5,))
    with pytest.raises(ModelError):
        b.dense("input", "x", np.zeros((2, 4), dtype=np.int8), np.ones(2), qs)  # rank-3 input
    with pytest.raises(ModelError):
        b.activation("input", "x", "gelu")
    b.reshape("input", "a", (32,))
    b.reshape("input", "b", (32,))
    with pytest.raises(ModelError):
        b.concat(["a", "a2"], "c")
    with pytest.raises(ModelError):
        b.concat(["a"], "c")
    with pytest.raises(ModelError):
        b.activation("input", "x", "relu", qs)  # relu grid must equal input
    # duplicate tensor and unknown names
    with pytest.raises(ModelError):
        b.reshape("input", "a", (32,))
    with pytest.raises(ModelError):
        b.reshape("missing", "z", (1,))
    with pytest.raises(ModelError):
        b.reshape("input", "new", (5, 8))
    with pytest.raises(ModelError):
        compile_graph(b, output="missing")


def test_conv_overflow_guard():
    q = AffineQuant("u8", 1.0, 0)
    w = np.full((1, 1, 1, 70000), 127, dtype=np.int8)
    b = GraphModelBuilder("ovf", (1, 1, 70000), q)
    with pytest.raises(ModelError, match="overflow"):
        b.conv2d("input", "out", w, np.array([1.0]), AffineQuant("s8", 1.0, 0))


def test_compile_graph_errors():
    with pytest.raises(ModelError):
        compile_graph("not a builder")
    b = GraphModelBuilder("empty", (2, 2, 1), AffineQuant("u8", 1.0 / 255.0, 0))
    with pytest.raises(ModelError):
        compile_graph(b)
