import json
from pathlib import Path

import numpy as np
import pytest

from nya import (
    AffineQuant,
    ModelSpec,
    compile_model,
    dequantize,
    emit_c_model,
    quantize,
)
from nya.model_io import load_model_spec, save_model_spec
from nya.sensor_teacher import (
    SENSOR_INPUT_COUNT,
    SENSOR_OUTPUTS,
    SENSOR_SLOT_COUNT,
    pack_inputs,
    teacher,
    teacher_from_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SENSOR_DIR = REPO_ROOT / "models" / "sensor"
SENSOR_SPEC = SENSOR_DIR / "sensor_affect_spec.npz"


@pytest.fixture(scope="module")
def sensor_model():
    spec = load_model_spec(SENSOR_SPEC)
    return spec, compile_model(spec)


def _sample(rng, n):
    values = rng.uniform(0.0, 1.0, size=(n, SENSOR_SLOT_COUNT))
    values[:, 3] = (rng.uniform(size=n) < 0.3).astype(np.float64)
    values[:, 6] = (rng.uniform(size=n) < 0.15).astype(np.float64)
    masks = rng.uniform(size=(n, SENSOR_SLOT_COUNT)) >= 0.2
    masks[0, :] = True
    masks[1, :] = False
    values[1, :] = 0.0
    return values, masks


def test_teacher_rules():
    # Comfortable: 22 C -> temp_norm = (22 + 20) / 80 = 0.525
    v = np.array([[1.0, (22.0 + 20.0) / 80.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    m = np.ones((1, SENSOR_SLOT_COUNT), dtype=bool)
    assert teacher(v, m)[0].tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0], abs=1e-9)

    # Freezing (-10 C -> 0.125) and empty battery (0.05)
    v = np.array([[0.05, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert teacher(v, m)[0].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0], abs=1e-9)

    # Hot (50 C -> 0.875)
    v = np.array([[0.85, 0.875, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert teacher(v, m)[0].tolist() == pytest.approx([0.0, 1.0, 1.0, 0.0, 0.0], abs=1e-9)

    # All sensors missing: cold/hot=0, energy=0.5 (neutral), pain/discomfort=0
    v = np.array([[0.0, 0.875, 0.9, 1.0, 0.9, 0.9, 1.0]])
    m0 = np.zeros((1, SENSOR_SLOT_COUNT), dtype=bool)
    assert teacher(v, m0)[0].tolist() == pytest.approx([0.0, 0.0, 0.5, 0.0, 0.0], abs=1e-9)

    # Partial masks: only impact present
    v = np.array([[0.0, 0.0, 0.9, 1.0, 0.9, 0.8, 1.0]])
    mp = np.zeros((1, SENSOR_SLOT_COUNT), dtype=bool)
    mp[0, 5] = True
    y = teacher(v, mp)[0]
    assert y.tolist() == pytest.approx([0.0, 0.0, 0.5, 0.8, 0.0], abs=1e-9)

    # Full threat vector saturates pain/discomfort
    m_full = np.ones((1, SENSOR_SLOT_COUNT), dtype=bool)
    v = np.array([[1.0, 0.525, 0.8, 1.0, 0.9, 0.8, 1.0]])
    y = teacher(v, m_full)[0]
    assert y[3] == pytest.approx(1.0)
    assert y[4] == pytest.approx(1.0)

    # 1-D input shape support
    y1 = teacher(v[0], m_full[0])
    assert y1.shape == (len(SENSOR_OUTPUTS),)
    assert y1.tolist() == pytest.approx(y.tolist())


def test_pack_inputs_and_teacher_from_inputs():
    values = np.array([[0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5]])
    mask = np.array([[True, False, True, True, False, True, False]])
    packed = pack_inputs(values, mask)
    assert packed.shape == (1, SENSOR_INPUT_COUNT)
    assert packed[0, : SENSOR_SLOT_COUNT].tolist() == [0.5, 0.0, 0.5, 1.0, 0.0, 0.5, 0.0]
    assert packed[0, SENSOR_SLOT_COUNT :].tolist() == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    assert teacher_from_inputs(packed)[0].tolist() == pytest.approx(
        teacher(values, mask)[0].tolist()
    )
    with pytest.raises(ValueError):
        pack_inputs(np.zeros(6), np.ones(6))
    with pytest.raises(ValueError):
        teacher_from_inputs(np.zeros(13))
    with pytest.raises(ValueError):
        teacher(np.zeros((2, 7)), np.ones((1, 7)))


def test_sensor_model_architecture(sensor_model):
    spec, compiled = sensor_model
    assert spec.name == "sensor_affect"
    assert compiled.name == "sensor_affect"
    assert compiled.input_count == SENSOR_INPUT_COUNT
    assert compiled.output_count == len(SENSOR_OUTPUTS)
    assert compiled.input_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert compiled.output_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert compiled.arena_bytes == 64
    assert compiled.macs == 24 * 14 + 16 * 24 + 5 * 16
    assert [n.kind for n in compiled.nodes] == [
        "dense",
        "activation",
        "dense",
        "activation",
        "dense",
    ]
    assert [n.activation for n in compiled.nodes if n.kind == "activation"] == ["relu", "relu"]
    assert compiled.tensors[compiled.nodes[0].weights_tensor].dtype == "s8"
    assert compiled.tensors[compiled.nodes[0].bias_tensor].dtype == "s32"


def test_quantized_model_matches_teacher(sensor_model):
    spec, compiled = sensor_model
    rng = np.random.default_rng(999)
    values, masks = _sample(rng, 1500)
    packed = pack_inputs(values, masks)
    targets = teacher(values, masks)
    xq = quantize(packed, spec.input_q)
    pred = np.stack(
        [dequantize(compiled.simulate(row), compiled.output_q) for row in xq]
    ).astype(np.float64)
    err = np.abs(pred - targets)

    per_mae = err.mean(axis=0)
    for i, name in enumerate(SENSOR_OUTPUTS):
        assert per_mae[i] < 0.03, f"{name}: MAE {per_mae[i]}"
    assert err.mean() < 0.02
    assert np.quantile(err, 0.99) < 0.08
    assert np.all(pred >= 0.0) and np.all(pred <= 1.0)


def test_missing_sensors_graceful_fallback(sensor_model):
    spec, compiled = sensor_model
    rng = np.random.default_rng(7)
    n = 5
    values = rng.uniform(0.0, 1.0, size=(n, SENSOR_SLOT_COUNT))
    values[:, 3] = 1.0
    values[:, 6] = 1.0
    masks = np.zeros((n, SENSOR_SLOT_COUNT), dtype=bool)
    out = np.stack(
        [
            dequantize(compiled.simulate(row), compiled.output_q)
            for row in quantize(pack_inputs(values, masks), spec.input_q)
        ]
    ).astype(np.float64)
    # energy -> 0.5, everything else -> 0 (within model approximation error)
    assert np.max(np.abs(out[:, 2] - 0.5)) < 0.08
    assert np.max(out[:, [0, 1, 3, 4]]) < 0.08

    # Temperature missing only: cold/hot must stay near zero, energy follows battery
    masks = np.ones((n, SENSOR_SLOT_COUNT), dtype=bool)
    masks[:, 1] = False
    values[:, 0] = 1.0
    values[:, 4:] = 0.0
    values[:, 1] = 0.0  # coldest possible if wrongly used
    out = np.stack(
        [
            dequantize(compiled.simulate(row), compiled.output_q)
            for row in quantize(pack_inputs(values, masks), spec.input_q)
        ]
    ).astype(np.float64)
    assert np.max(out[:, 0]) < 0.08  # cold
    assert np.max(out[:, 1]) < 0.08  # hot
    assert np.min(out[:, 2]) > 0.85  # energy high


def test_model_io_roundtrip(tmp_path, sensor_model):
    spec, compiled = sensor_model
    path = tmp_path / "copy.npz"
    save_model_spec(spec, path)
    loaded = load_model_spec(path)
    assert loaded.name == spec.name
    assert loaded.input_q == spec.input_q
    assert len(loaded.layers) == len(spec.layers)
    for a, b in zip(loaded.layers, spec.layers):
        assert type(a) is type(b)
        if hasattr(a, "weights"):
            assert np.array_equal(a.weights, b.weights)
            assert np.array_equal(a.weight_scales, b.weight_scales)
            assert np.array_equal(a.bias, b.bias)
            assert a.output_q == b.output_q
        else:
            assert a.kind == b.kind and a.output_q == b.output_q
    loaded_compiled = compile_model(loaded)
    assert loaded_compiled.macs == compiled.macs
    rng = np.random.default_rng(5)
    values, masks = _sample(rng, 20)
    xq = quantize(pack_inputs(values, masks), spec.input_q)
    for row in xq:
        assert np.array_equal(compiled.simulate(row), loaded_compiled.simulate(row))


def test_generated_c_and_metrics_are_fresh(sensor_model):
    spec, compiled = sensor_model
    header, source = emit_c_model(compiled)
    assert (SENSOR_DIR / "sensor_affect.h").read_text(encoding="utf-8") == header
    assert (SENSOR_DIR / "sensor_affect.c").read_text(encoding="utf-8") == source
    metrics = json.loads((SENSOR_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["macs"] == compiled.macs
    assert metrics["arena_bytes"] == compiled.arena_bytes
    assert metrics["quantized_vs_teacher"]["overall_mae"] < 0.02
    assert list(metrics["quantized_vs_teacher"]["mae"].keys()) == list(SENSOR_OUTPUTS)


def test_teacher_rejects_bad_shapes():
    with pytest.raises(ValueError):
        teacher(np.zeros((2, 7)), np.ones((1, 7)))
    with pytest.raises(ValueError):
        teacher(np.zeros(6), np.ones(6))
