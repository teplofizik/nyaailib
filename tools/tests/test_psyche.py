import math

import numpy as np
import pytest

from nya import (
    ActivationLayer,
    AffineQuant,
    DenseLayer,
    ModelError,
    ModelSpec,
    PsycheBuilder,
    compile_model,
    compile_psyche,
    dequantize,
    emit_c_psyche,
    quantize_float32,
    write_c_psyche,
)
from nya.quant import quantize


def _tiny_model():
    spec = ModelSpec(
        "tiny_nn",
        AffineQuant("u8", 1.0 / 255.0, 0),
        [
            DenseLayer(
                weights=np.array([[20, -10], [15, 25]], dtype=np.int8),
                weight_scales=np.array([0.01, 0.012]),
                output_q=AffineQuant("s8", 0.05, 0),
                bias=np.array([5, -10], dtype=np.int32),
            ),
            ActivationLayer("relu", AffineQuant("s8", 0.05, 0)),
            DenseLayer(
                weights=np.array([[15, -20], [8, 12]], dtype=np.int8),
                weight_scales=np.array([0.01, 0.015]),
                output_q=AffineQuant("s8", 0.05, 0),
                bias=np.array([3, -4], dtype=np.int32),
            ),
        ],
    )
    return compile_model(spec)


def test_builder_validation():
    with pytest.raises(ModelError):
        PsycheBuilder("bad-name")
    with pytest.raises(ModelError):
        PsycheBuilder("ok", inputs=["bad name"])
    with pytest.raises(ModelError):
        PsycheBuilder("ok", inputs=["a", "a"])
    with pytest.raises(ModelError):
        PsycheBuilder("ok", traits={"bad-name": 0.5})
    with pytest.raises(ModelError):
        PsycheBuilder("ok", traits={"t": 1.5})
    with pytest.raises(ModelError):
        PsycheBuilder("ok", inputs=["trait.x"], traits={"x": 0.5})
    # channel macro collision (a.b vs a_b)
    with pytest.raises(ModelError):
        PsycheBuilder("ok", inputs=["a.b", "a_b"])

    b = PsycheBuilder("ok", inputs=["a", "b"])
    with pytest.raises(ModelError):
        b.linear("x", ["missing"])
    with pytest.raises(ModelError):
        b.linear("a", ["a"])  # output channel already exists
    with pytest.raises(ModelError):
        b.linear("x", "a")  # not a sequence of names
    with pytest.raises(ModelError):
        b.linear("x", ["a"], weights=[1.0, 2.0])
    with pytest.raises(ModelError):
        b.linear("x", ["a"], bias=float("nan"))
    with pytest.raises(ModelError):
        b.clamp("x", "a", lo=1.0, hi=0.0)
    with pytest.raises(ModelError):
        b.curve("x", "a", [(0.0, 0.0)])  # too few points
    with pytest.raises(ModelError):
        b.curve("x", "a", [(0.0, 0.0), (0.5, 1.0), (0.5, 0.2)])  # not strictly increasing
    with pytest.raises(ModelError):
        b.curve("x", "a", [(0.0, 0.0)] + [(i * 0.1, 0.0) for i in range(1, 9)])  # > 8 points
    with pytest.raises(ModelError):
        b.threshold("x", "a", center=0.5, width=0.0)
    with pytest.raises(ModelError):
        b.leaky("x", "a", tau_rise=0.0)
    with pytest.raises(ModelError):
        b.derivative("x", "a", tau=-1.0)
    with pytest.raises(ModelError):
        b.habituation("x", "a", tau_adapt=0.1, tau_recover=0.0)
    with pytest.raises(ModelError):
        b.max("x", [f"a{i}" for i in range(9)])  # > 8 inputs for a single block
    with pytest.raises(ModelError):
        b.custom("x", ["a"], c_fn="not a c identifier")
    with pytest.raises(ModelError):
        b.custom("x", ["a"], fn=123)
    with pytest.raises(ModelError):
        b.custom("x", ["a"], state_size=-1)
    # failed calls must not have created channels
    assert "x" not in b._channel_ids


def test_math_block_semantics():
    b = PsycheBuilder("math", inputs=["a", "b"])
    b.linear("lin", ["a", "b"], weights=[2.0, -1.0], bias=0.5)
    b.const("k", 0.25)
    b.clamp("clamped_hi", "k", lo=0.0, hi=1.0)  # const is fine via linear? use below
    b.linear("big", ["a"], weights=[1.0], bias=10.0)
    b.clamp01("clamped_big", "big")
    b.linear("neg", ["a"], weights=[1.0], bias=-1.0)
    b.abs("absneg", "neg")
    b.min("mn", ["lin", "neg"])
    b.max("mx", ["lin", "neg", "k"])
    b.product("prod", ["lin", "b"])
    b.curve(
        "cvr",
        "a",
        [(0.0, 0.0), (0.25, 0.5), (0.5, 0.2), (1.0, 1.0)],
    )
    b.threshold("thr", "b", center=0.4, width=0.2)
    c = compile_psyche(b)

    names = ["lin", "k", "clamped_hi", "clamped_big", "absneg", "mn", "mx", "prod", "cvr", "thr"]
    tr = c.simulate(np.array([[0.25, 0.75]], dtype=np.float32), 0.1, record=names)
    lin = 2 * 0.25 - 0.75 + 0.5  # 0.25
    neg = 0.25 - 1.0  # -0.75

    assert tr["lin"][0] == pytest.approx(lin, abs=1e-6)
    assert tr["k"][0] == pytest.approx(0.25, abs=1e-6)
    assert tr["clamped_hi"][0] == pytest.approx(0.25, abs=1e-6)
    assert tr["clamped_big"][0] == pytest.approx(1.0, abs=1e-6)
    assert tr["absneg"][0] == pytest.approx(0.75, abs=1e-6)
    assert tr["mn"][0] == pytest.approx(-0.75, abs=1e-6)
    assert tr["mx"][0] == pytest.approx(0.25, abs=1e-6)
    assert tr["prod"][0] == pytest.approx(lin * 0.75, abs=1e-6)
    # a=0.25 is exactly a knot -> y=0.5
    assert tr["cvr"][0] == pytest.approx(0.5, abs=1e-6)
    # b=0.75 -> (0.75-0.4)/0.2 + 0.5 = 2.25 -> clamp 1
    assert tr["thr"][0] == pytest.approx(1.0, abs=1e-6)

    # edge cases for curve/threshold
    tr2 = c.simulate(
        {"a": [-1.0, 0.125, 0.625, 2.0], "b": [0.4, 0.3, 0.5, 0.8]},
        0.1,
        record=["cvr", "thr"],
    )
    assert tr2["cvr"][0] == pytest.approx(0.0, abs=1e-6)  # below first knot
    assert tr2["cvr"][1] == pytest.approx(0.25, abs=1e-6)  # midpoint 0..0.25 -> 0.25
    assert tr2["cvr"][2] == pytest.approx(0.4, abs=1e-6)  # t=0.25 between (0.5,0.2) and (1,1)
    assert tr2["cvr"][3] == pytest.approx(1.0, abs=1e-6)  # above last knot
    assert tr2["thr"][0] == pytest.approx(0.5, abs=1e-6)  # center
    assert tr2["thr"][1] == pytest.approx(0.0, abs=1e-6)  # lower saturate
    assert tr2["thr"][2] == pytest.approx(1.0, abs=1e-6)  # upper saturate


def test_curve_interpolation_exact():
    b = PsycheBuilder("c", inputs=["x"])
    b.curve("y", "x", [(0.0, 1.0), (2.0, 0.0), (4.0, 4.0)])
    c = compile_psyche(b)
    tr = c.simulate({"x": [0.0, 1.0, 3.0, 4.0, 5.0]}, 0.1, record=["y"])
    assert tr["y"].tolist() == pytest.approx([1.0, 0.5, 2.0, 4.0, 4.0], abs=1e-6)


def test_stateful_blocks_dynamics():
    dt = 0.5
    b = PsycheBuilder("dyn", inputs=["x"])
    b.leaky("leak", "x", tau_rise=0.5, tau_fall=1.0)
    b.derivative("deriv", "x", tau=0.5)
    b.habituation("habit", "x", tau_adapt=1.0, tau_recover=1.0)
    c = compile_psyche(b)
    assert c.state_size == 1 + 2 + 1
    assert [blk.state_offset for blk in c.blocks] == [0, 1, 3]

    leak_in = {"x": [1.0, 1.0, 1.0, 0.0, 0.0]}
    tr = c.simulate(leak_in, dt, record=["leak", "habit"])
    # leaky: 0.5, 0.75, 0.875, then falling with tau=1.0 (k = 0.5/1.5 = 1/3)
    exp_leak = [0.5, 0.75, 0.875, 0.875 * 2.0 / 3.0, 0.875 * 2.0 / 3.0 * 2.0 / 3.0]
    assert tr["leak"].tolist() == pytest.approx(exp_leak, abs=1e-5)
    # habituation: x - h, h rises toward 1 with k=1/3, then decays when x=0
    h = [0.0]
    exp_habit = []
    for xv in leak_in["x"]:
        k = dt / (1.0 + dt)
        h_new = h[-1] + (xv - h[-1]) * k
        h.append(h_new)
        exp_habit.append(max(0.0, xv - h_new))
    assert tr["habit"].tolist() == pytest.approx(exp_habit, abs=1e-5)

    dtr = c.simulate({"x": [0.0, 1.0, 1.0, 0.0]}, dt, record=["deriv"])
    # raw derivatives: 0, 2, 0, -2 with low-pass k=0.5
    exp_d = [0.0, 1.0, 0.5, -0.75]
    assert dtr["deriv"].tolist() == pytest.approx(exp_d, abs=1e-5)


def test_nn_block_and_trait_modulation():
    model = _tiny_model()
    b = PsycheBuilder("nn_test", inputs=["x0", "x1"], traits={"g": 0.5})
    b.nn(["y0", "y1"], model, ["x0", "x1"])
    b.linear("scaled", ["y0", "trait.g"], weights=[1.0, -0.5], bias=0.0)
    c = compile_psyche(b, presets={"low": {"g": 0.2}, "high": {"g": 0.8}})
    assert c.nn_arena_bytes == model.arena_bytes
    assert c.state_size == 0

    x = np.array([0.25, 0.75], dtype=np.float32)
    q_in = quantize_float32(x, model.input_q)
    y = dequantize(model.simulate(q_in), model.output_q)
    tr_hi = c.simulate({"x0": [x[0]], "x1": [x[1]]}, 0.1, preset="high", record=["y0", "y1", "scaled"])
    tr_lo = c.simulate({"x0": [x[0]], "x1": [x[1]]}, 0.1, preset="low", record=["scaled"])
    tr_def = c.simulate({"x0": [x[0]], "x1": [x[1]]}, 0.1, record=["scaled"])

    assert tr_hi["y0"][0] == pytest.approx(float(y[0]), abs=1e-6)
    assert tr_hi["y1"][0] == pytest.approx(float(y[1]), abs=1e-6)
    assert tr_hi["scaled"][0] == pytest.approx(float(y[0]) - 0.5 * 0.8, abs=1e-6)
    assert tr_lo["scaled"][0] == pytest.approx(float(y[0]) - 0.5 * 0.2, abs=1e-6)
    assert tr_def["scaled"][0] == pytest.approx(float(y[0]) - 0.5 * 0.5, abs=1e-6)

    with pytest.raises(ModelError):
        b.nn(["only_one"], model, ["x0", "x1"])
    with pytest.raises(ModelError):
        b.nn(["a", "b"], model, ["x0"])
    with pytest.raises(ModelError):
        b.nn(["a", "b"], "not a model", ["x0", "x1"])


def test_quantize_float32_matches_c_like_scalar_loop():
    q = AffineQuant("u8", 1.0 / 255.0, 0)
    vals = np.linspace(-0.2, 1.2, 57, dtype=np.float32)
    vals = np.concatenate([vals, np.array([0.1, 0.3, 0.7, np.nan], dtype=np.float32)])
    got = quantize_float32(vals, q)
    lo, hi = 0, 255
    scale = np.float32(q.scale)
    zp = np.float32(q.zero_point)
    for v, g in zip(vals, got):
        s = np.float32(np.float32(v) / scale + zp)
        if not (s >= lo):
            exp = lo
        elif s > hi:
            exp = hi
        elif s >= 0:
            exp = int(np.float32(s + np.float32(0.5)))
        else:
            exp = -int(np.float32(-s + np.float32(0.5)))
        exp = min(max(exp, lo), hi)
        assert int(g) == exp

    s8 = AffineQuant("s8", 0.05, 0)
    arr = quantize_float32(np.array([-10.0, -0.5, 0.0, 0.5, 10.0], dtype=np.float32), s8)
    assert arr.dtype == np.int8
    assert arr.tolist() == [-128, -10, 0, 10, 127]


def test_custom_block():
    def fn(x, state, dt):
        state[0] = np.float32(float(state[0]) + x[0] * dt)
        return float(state[0]) + 2.0

    b = PsycheBuilder("cust", inputs=["a"])
    b.custom("out", ["a"], fn=fn, c_fn="my_fn", state_size=2)
    c = compile_psyche(b)
    assert c.state_size == 2
    tr = c.simulate(np.array([[1.0], [1.0], [0.0]], dtype=np.float32), 0.5, record=["out"])
    assert tr["out"].tolist() == pytest.approx([2.5, 3.0, 3.0], abs=1e-6)

    b2 = PsycheBuilder("cust2", inputs=["a"])
    b2.custom("out", ["a"])  # no Python callback, no C function
    c2 = compile_psyche(b2)
    with pytest.raises(ModelError):
        c2.simulate({"a": [1.0]}, 0.1)
    with pytest.raises(ModelError):
        emit_c_psyche(c2)  # c_fn required for C export

    b3 = PsycheBuilder("cust3", inputs=["a"])
    b3.custom("out", ["a"], c_fn="my_fn")
    c3 = compile_psyche(b3)
    header, source = emit_c_psyche(c3)
    assert "extern void my_fn(const nya_block_t *block" in source
    assert ".custom_fn = my_fn" in source
    assert "NYA_BLOCK_CUSTOM" in source


def test_reduce_max_over_limit():
    inputs = [f"x{i}" for i in range(10)]
    b = PsycheBuilder("rm", inputs=inputs)
    b.reduce_max("m", inputs)
    c = compile_psyche(b)
    row = np.zeros((1, 10), dtype=np.float32)
    row[0, 9] = 0.9
    row[0, 3] = 0.4
    tr = c.simulate(row, 0.1, record=["m"])
    assert tr["m"][0] == pytest.approx(0.9, abs=1e-6)
    assert len(c.blocks) == 3  # two chunk max blocks + final max
    assert "m.p0_0" in c.channels and "m.p0_8" in c.channels


def test_presets_validation_and_apply():
    b = PsycheBuilder("p", inputs=["a"], traits={"g": 0.5})
    b.linear("y", ["a", "trait.g"], weights=[1.0, 1.0], bias=0.0)
    c = compile_psyche(b, presets={"low": {"g": 0.1}, "empty": {}})
    assert c.presets["low"].tolist() == [0.1]
    assert c.presets["empty"].tolist() == [0.5]
    assert c.trait_index("g") == 0
    assert c.channel_id("trait.g") == 1
    assert c.channels[c.channel_id("trait.g")] == "trait.g"

    tr = c.simulate({"a": [1.0]}, 0.1, preset="low", record=["y", "trait.g"])
    assert tr["y"][0] == pytest.approx(1.1, abs=1e-6)
    assert tr["trait.g"][0] == pytest.approx(0.1, abs=1e-6)
    with pytest.raises(ModelError):
        c.simulate({"a": [1.0]}, 0.1, preset="unknown")

    state, ch = c.init_arrays()
    c.set_trait(ch, "g", 2.0)
    assert ch[1] == 1.0
    c.set_trait(ch, 0, -1.0)
    assert ch[1] == 0.0
    c.apply_preset(ch, "empty")
    assert ch[1] == pytest.approx(0.5)
    with pytest.raises(ModelError):
        c.set_trait(ch, 5, 0.5)

    with pytest.raises(ModelError):
        compile_psyche(b, presets={"bad-name": {"g": 0.1}})
    with pytest.raises(ModelError):
        compile_psyche(b, presets={"p": {"nope": 0.1}})
    with pytest.raises(ModelError):
        compile_psyche(b, presets={"p": {"g": 1.5}})
    b_no = PsycheBuilder("no_traits", inputs=["a"])
    b_no.const("k", 0.5)
    with pytest.raises(ModelError):
        compile_psyche(b_no, presets={"p": {}})
    with pytest.raises(ModelError):
        compile_psyche("not a builder")


def test_simulate_validation():
    b = PsycheBuilder("simv", inputs=["a", "b"])
    b.linear("y", ["a", "b"], weights=[1.0, 1.0], bias=0.0)
    c = compile_psyche(b)
    with pytest.raises(ModelError):
        c.simulate({"nope": [1.0]}, 0.1)
    with pytest.raises(ModelError):
        c.simulate({"a": [1.0, 2.0], "b": [1.0]}, 0.1)
    with pytest.raises(ModelError):
        c.simulate({}, 0.1)
    with pytest.raises(ModelError):
        c.simulate(np.zeros((2, 3), dtype=np.float32), 0.1)
    with pytest.raises(ModelError):
        c.simulate(np.zeros((0, 2), dtype=np.float32), 0.1)
    with pytest.raises(ModelError):
        c.simulate({"a": [1.0]}, 0.0)
    with pytest.raises(ModelError):
        c.simulate({"a": [1.0]}, float("nan"))
    with pytest.raises(ModelError):
        c.simulate({"a": [1.0]}, 0.1, record=["missing"])
    state, ch = c.init_arrays()
    with pytest.raises(ModelError):
        c.step(state, ch, -0.1)
    with pytest.raises(ModelError):
        c.step(np.zeros(5, dtype=np.float32), ch, 0.1)
    with pytest.raises(ModelError):
        c.channel_id("missing")
    with pytest.raises(ModelError):
        c.trait_index("missing")


def test_raw_channels_injection_and_mapping():
    b = PsycheBuilder("raw", inputs=["a"])
    b.linear("y", ["a"], weights=[1.0], bias=0.0)
    c = compile_psyche(b)
    tr = c.simulate({"a": [0.0, 0.0, 0.0]}, 0.1, record=["a"], raw_channels={"a": [0.1, 0.2, 0.3]})
    assert tr["a"].tolist() == pytest.approx([0.1, 0.2, 0.3], abs=1e-6)
    with pytest.raises(ModelError):
        c.simulate({"a": [0.0]}, 0.1, raw_channels={"a": [0.0, 1.0]})


def test_export_c_psyche(tmp_path):
    model = _tiny_model()
    b = PsycheBuilder("exp", inputs=["a", "b"], traits={"g": 0.5})
    b.curve("cv", "a", [(0.0, 0.0), (1.0, 1.0)])
    b.nn(["n0", "n1"], model, ["cv", "b"])
    b.custom("cu", ["n0"], fn=lambda x, s, dt: x[0], c_fn="my_cfn", state_size=1)
    b.linear("out", ["cu", "trait.g"], weights=[1.0, -0.5], bias=0.25)
    c = compile_psyche(b, presets={"p1": {"g": 0.25}, "p2": {"g": 0.75}})

    header, source = emit_c_psyche(c)
    assert "#ifndef NYA_PSYCHE_EXP_H" in header
    assert "extern const nya_psyche_t nya_psyche_exp;" in header
    assert "#define NYA_PSYCHE_EXP_CHANNEL_COUNT" in header
    assert "#define NYA_PSYCHE_EXP_STATE_COUNT 1u" in header
    assert "#define NYA_PSYCHE_EXP_PRESET_COUNT 2u" in header
    assert "#define NYA_PSYCHE_EXP_PRESET_P1 0u" in header
    assert "#define NYA_PSYCHE_EXP_TRAIT_G 0u" in header
    assert "extern const nya_preset_t nya_psyche_exp_presets[NYA_PSYCHE_EXP_PRESET_COUNT];" in header

    assert '#include "tiny_nn.h"' in source
    assert "extern void my_cfn(const nya_block_t *block" in source
    assert "NYA_BLOCK_CURVE" in source and ".curve_points = 2u" in source
    assert ".model = &nya_model_tiny_nn" in source
    assert ".custom_fn = my_cfn" in source
    assert "nya_psyche_exp_presets[NYA_PSYCHE_EXP_PRESET_COUNT]" in source
    assert '    .name = "exp",' in source
    assert f"    .state_size = {c.state_size}u," in source
    assert f"    .nn_arena_bytes = {c.nn_arena_bytes}u," in source

    hp, sp = write_c_psyche(c, tmp_path)
    assert hp == tmp_path / "exp.h" and sp == tmp_path / "exp.c"
    assert hp.read_text(encoding="utf-8") == header
    assert sp.read_text(encoding="utf-8") == source

    # No traits/presets: presets array is not emitted
    b2 = PsycheBuilder("minimal", inputs=["a"])
    b2.clamp01("y", "a")
    c2 = compile_psyche(b2)
    h2, s2 = emit_c_psyche(c2)
    assert "NYA_PSYCHE_MINIMAL_PRESET_COUNT 0u" in h2
    assert "nya_psyche_minimal_presets" not in h2
    assert "nya_psyche_minimal_presets" not in s2
    assert ".traits = NULL" in s2
