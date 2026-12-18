import numpy as np
import pytest

from nya import (
    ActivationLayer,
    AffineQuant,
    DenseLayer,
    DTYPES,
    ModelSpec,
    build_activation_lut,
    compile_model,
    emit_c_model,
    write_c_model,
)
from nya.quant import (
    compute_requant_multiplier_shift,
    dtype_range,
    requantize,
    round_half_away,
)


def _mixed_spec() -> ModelSpec:
    rng = np.random.default_rng(123)

    def dense(in_dim, out_dim, q):
        w = rng.integers(-25, 26, size=(out_dim, in_dim), dtype=np.int16).astype(np.int8)
        scales = rng.uniform(0.008, 0.02, size=out_dim).astype(np.float32).astype(np.float64)
        bias = rng.integers(-100, 101, size=out_dim).astype(np.int32)
        return DenseLayer(w, scales, q, bias=bias)

    q005 = AffineQuant("s8", 0.05, 0)
    q003 = AffineQuant("s8", 0.03, 0)
    layers = [
        dense(5, 7, q005),
        ActivationLayer("relu", q005),
        dense(7, 6, q003),
        ActivationLayer("relu6", q003),
        dense(6, 4, q005),
        ActivationLayer("sigmoid", AffineQuant("u8", 1.0 / 255.0, 0)),
        dense(4, 3, q005),
        ActivationLayer("tanh", AffineQuant("s8", 1.0 / 128.0, 0)),
    ]
    return ModelSpec("demo", AffineQuant("s8", 1.0 / 64.0, 0), layers)


def _naive_forward(spec: ModelSpec, x) -> np.ndarray:
    """Straightforward scalar reference using the shared quant primitives."""
    cur = [int(v) for v in np.asarray(x)]
    q = spec.input_q
    for layer in spec.layers:
        if isinstance(layer, DenseLayer):
            out_q = layer.output_q
            w = np.asarray(layer.weights).astype(np.int64)
            wzp = (
                np.zeros(w.shape[0], dtype=np.int64)
                if layer.weight_zero_points is None
                else np.asarray(layer.weight_zero_points, dtype=np.int64)
            )
            nxt = []
            for k in range(w.shape[0]):
                acc = int(layer.bias[k]) if layer.bias is not None else 0
                for i in range(w.shape[1]):
                    acc += (cur[i] - q.zero_point) * (int(w[k, i]) - int(wzp[k]))
                mult, shift = compute_requant_multiplier_shift(
                    q.scale, float(layer.weight_scales[k]), out_q.scale
                )
                nxt.append(requantize(acc, mult, shift, out_q.zero_point, out_q.dtype))
            cur = nxt
            q = out_q
        else:
            out_q = layer.output_q
            if layer.kind in ("relu", "relu6"):
                lo, hi = dtype_range(q.dtype)
                cmin = q.zero_point
                if layer.kind == "relu":
                    cmax = hi
                else:
                    cmax = min(hi, max(lo, q.zero_point + round_half_away(6.0 / q.scale)))
                cur = [min(max(v, cmin), cmax) for v in cur]
            else:
                lut = build_activation_lut(layer.kind, q, out_q)
                base = dtype_range(q.dtype)[0]
                cur = [int(lut[v - base]) for v in cur]
            q = out_q
    return np.asarray(cur, dtype=DTYPES[q.dtype].np_dtype)


def test_emit_c_structure():
    compiled = compile_model(_mixed_spec())
    header, source = emit_c_model(compiled)

    assert "#ifndef NYA_MODEL_DEMO_H" in header
    assert "#define NYA_MODEL_DEMO_H" in header
    assert "extern const nya_model_t nya_model_demo;" in header
    assert f"#define NYA_MODEL_DEMO_INPUT_COUNT {compiled.input_count}u" in header
    assert f"#define NYA_MODEL_DEMO_OUTPUT_COUNT {compiled.output_count}u" in header
    assert f"#define NYA_MODEL_DEMO_ARENA_BYTES {compiled.arena_bytes}u" in header
    assert f"#define NYA_MODEL_DEMO_MACS {compiled.macs}u" in header
    assert compiled.macs == 5 * 7 + 7 * 6 + 6 * 4 + 4 * 3

    assert '#include "nya/model.h"' in source
    assert '#include "demo.h"' in source
    assert f"static const nya_tensor_t demo_tensors[{len(compiled.tensors)}]" in source
    assert f"static const nya_node_t demo_nodes[{len(compiled.nodes)}]" in source
    assert "const nya_model_t nya_model_demo = {" in source
    assert '    .name = "demo",' in source
    assert f"    .arena_bytes = {compiled.arena_bytes}u," in source

    dense_count = sum(1 for n in compiled.nodes if n.kind == "dense")
    act_count = sum(1 for n in compiled.nodes if n.kind == "activation")
    assert source.count(".type = NYA_OP_DENSE") == dense_count
    assert source.count(".type = NYA_OP_ACTIVATION") == act_count
    assert source.count(".data = NULL, .arena_offset = NYA_ARENA_EXTERNAL") == 2  # input + output
    assert ".activation = NYA_ACT_RELU," in source
    assert ".activation = NYA_ACT_RELU6," in source
    assert ".activation = NYA_ACT_SIGMOID," in source
    assert ".activation = NYA_ACT_TANH," in source
    assert ".weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE" in source


def test_write_c_model(tmp_path):
    compiled = compile_model(_mixed_spec())
    header_path, source_path = write_c_model(compiled, tmp_path)
    assert header_path == tmp_path / "demo.h"
    assert source_path == tmp_path / "demo.c"
    header, source = emit_c_model(compiled)
    assert header_path.read_text(encoding="utf-8") == header
    assert source_path.read_text(encoding="utf-8") == source


def test_export_rejects_float_literal_overflow():
    from nya.export_c import c_float_literal

    with pytest.raises(ValueError):
        c_float_literal(float("nan"))
    with pytest.raises(ValueError):
        c_float_literal(float("inf"))


def test_compiled_sim_matches_naive_forward():
    spec = _mixed_spec()
    compiled = compile_model(spec)
    rng = np.random.default_rng(456)
    lo, hi = dtype_range(spec.input_q.dtype)
    inputs = [rng.integers(lo, hi + 1, size=compiled.input_count).astype(np.int8) for _ in range(60)]
    inputs.append(np.full(compiled.input_count, lo, dtype=np.int8))
    inputs.append(np.full(compiled.input_count, hi, dtype=np.int8))
    for x in inputs:
        got = compiled.simulate(x)
        expected = _naive_forward(spec, x)
        assert got.dtype == expected.dtype
        assert got.tolist() == expected.tolist()
