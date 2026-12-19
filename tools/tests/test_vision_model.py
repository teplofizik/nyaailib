import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from default_psyche import compile_default_psyche
from nya import (
    AffineQuant,
    compile_graph,
    compile_model,
    emit_c_model,
    load_graph_model,
)
from nya.errors import ModelError
from nya.model_io import load_model_spec
from nya.pipeline import run_vision_sequence
from nya.scenes import SceneObject, random_background, render_scene, sample_random_scene
from nya.vision import (
    FRAME_CHANNELS,
    FRAME_H,
    FRAME_W,
    LINE_COLOR_COUNT,
    OUTPUT_LINE_COLOR_START,
    OUTPUT_LINE_OFFSET,
    OUTPUT_LINE_PRESENT,
    OUTPUT_ZONES_START,
    VISION_OUTPUT_COUNT,
    ZONE_COUNT,
    labels_to_targets,
    outputs_to_values,
)

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
VISION_DIR = REPO_ROOT / "models" / "vision"
VISION_SPEC = VISION_DIR / "vision_36x24_spec.npz"
VISION72_SPEC = VISION_DIR / "vision_72x48_spec.npz"
SENSOR_SPEC = REPO_ROOT / "models" / "sensor" / "sensor_affect_spec.npz"


@pytest.fixture(scope="module")
def vision_model():
    return compile_graph(load_graph_model(VISION_SPEC))


@pytest.fixture(scope="module")
def env(vision_model):
    sensor_model = compile_model(load_model_spec(SENSOR_SPEC))
    psyche = compile_default_psyche()
    return vision_model, sensor_model, psyche


def test_vision_model_metadata_and_generated_c(vision_model):
    m = vision_model
    assert m.name == "vision_36x24"
    assert m.input_shape == (FRAME_H, FRAME_W, FRAME_CHANNELS)
    assert m.output_shape == (VISION_OUTPUT_COUNT,)
    assert m.input_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert m.output_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert m.input_count == FRAME_H * FRAME_W * FRAME_CHANNELS
    assert m.output_count == VISION_OUTPUT_COUNT
    assert m.macs == 167272
    assert m.macs <= 200_000
    assert m.arena_bytes == 6048
    assert m.arena_bytes < 16 * 1024
    kinds = [n.kind for n in m.nodes]
    for k in ("conv2d", "depthwise_conv2d", "avg_pool2d", "dense", "activation", "reshape", "concat"):
        assert k in kinds
    assert kinds.count("depthwise_conv2d") == 2
    assert kinds.count("conv2d") == 7  # conv1, pw1, pw2, zone, line, ring col/row
    assert kinds.count("sigmoid") == 0
    assert sum(1 for n in m.nodes if n.activation == "sigmoid") == 3
    assert m.tensors[m.output_tensor].role == "output"
    assert m.tensors[m.input_tensor].role == "input"

    header, source = emit_c_model(m)
    assert (VISION_DIR / "vision_36x24.h").read_text(encoding="utf-8") == header
    assert (VISION_DIR / "vision_36x24.c").read_text(encoding="utf-8") == source
    assert "NYA_OP_CONV2D" in source and "NYA_OP_DEPTHWISE_CONV2D" in source
    assert "NYA_OP_AVG_POOL2D" in source and "NYA_OP_RESHAPE" in source
    assert "NYA_OP_CONCAT" in source
    assert ".padding = NYA_PADDING_SAME" in source

    metrics = json.loads((VISION_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["macs"] == m.macs
    assert metrics["arena_bytes"] == m.arena_bytes
    assert set(metrics["domains"]) == {"scenes", "pool"}
    mm = metrics["metrics"]
    assert mm["line_present_acc"] > 0.78
    assert mm["line_color_acc"] > 0.68
    assert mm["line_offset_mae"] < 0.28
    assert mm["zone_interest_acc"] > 0.90
    assert mm["zone_interest_precision"] > 0.70
    assert mm["zone_interest_recall"] > 0.74
    assert mm["zone_size_mae"] < 0.045
    assert mm["ring_present_acc"] > 0.85
    assert mm["ring_dx_mae"] < 0.42
    assert mm["ring_dy_mae"] < 0.32
    assert mm["ring_radius_mae"] < 0.16
    assert mm["overall_mae"] < 0.13
    # both training domains are evaluated and stay usable
    sc = metrics["domains"]["scenes"]
    assert sc["line_present_acc"] > 0.86
    assert sc["line_color_acc"] > 0.86
    assert sc["line_offset_mae"] < 0.20
    assert sc["zone_interest_acc"] > 0.94
    assert sc["zone_interest_precision"] > 0.80
    assert sc["zone_interest_recall"] > 0.86
    assert sc["zone_size_mae"] < 0.05
    assert sc["ring_present_acc"] > 0.97
    assert sc["overall_mae"] < 0.10
    pl = metrics["domains"]["pool"]
    assert pl["line_present_acc"] > 0.60
    assert pl["line_color_acc"] > 0.27
    assert pl["line_offset_mae"] < 0.46
    assert pl["zone_interest_acc"] > 0.86
    assert pl["zone_size_mae"] < 0.05
    assert pl["ring_present_acc"] > 0.65
    assert pl["ring_dx_mae"] < 0.45
    assert pl["ring_dy_mae"] < 0.35
    assert pl["ring_radius_mae"] < 0.17
    assert pl["overall_mae"] < 0.17
    assert metrics["samples"]["pool_fraction"] == pytest.approx(0.4)


@pytest.fixture(scope="module")
def vision72_model():
    return compile_graph(load_graph_model(VISION72_SPEC))


def test_vision72_model_metadata_metrics_and_generated_c(vision72_model):
    m = vision72_model
    assert m.name == "vision_72x48"
    assert m.input_shape == (48, 72, FRAME_CHANNELS)
    assert m.output_shape == (VISION_OUTPUT_COUNT,)
    assert m.input_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert m.output_q == AffineQuant("u8", 1.0 / 255.0, 0)
    assert m.input_count == 48 * 72 * FRAME_CHANNELS
    assert m.output_count == VISION_OUTPUT_COUNT
    assert m.macs == 653248
    assert m.arena_bytes == 24192
    assert m.arena_bytes < 32 * 1024
    kinds = [n.kind for n in m.nodes]
    for k in ("conv2d", "depthwise_conv2d", "avg_pool2d", "dense", "activation",
              "reshape", "concat"):
        assert k in kinds
    assert kinds.count("depthwise_conv2d") == 2
    assert kinds.count("conv2d") == 7
    assert sum(1 for n in m.nodes if n.activation == "sigmoid") == 3
    assert m.tensors[m.output_tensor].role == "output"
    assert m.tensors[m.input_tensor].role == "input"

    header, source = emit_c_model(m)
    assert (VISION_DIR / "vision_72x48.h").read_text(encoding="utf-8") == header
    assert (VISION_DIR / "vision_72x48.c").read_text(encoding="utf-8") == source
    assert "NYA_OP_CONV2D" in source and "NYA_OP_DEPTHWISE_CONV2D" in source
    assert "NYA_OP_AVG_POOL2D" in source and "NYA_OP_CONCAT" in source

    metrics = json.loads(
        (VISION_DIR / "vision_72x48_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["model"] == "vision_72x48"
    assert metrics["macs"] == m.macs
    assert metrics["arena_bytes"] == m.arena_bytes
    assert metrics["weight_params"] == 22002
    assert metrics["architecture"]["input"] == [48, 72, 3]
    assert set(metrics["domains"]) == {"scenes", "pool"}
    assert metrics["samples"]["pool_fraction"] == pytest.approx(0.4)
    mm = metrics["metrics"]
    assert mm["line_present_acc"] > 0.80
    assert mm["line_color_acc"] > 0.70
    assert mm["line_offset_mae"] < 0.30
    assert mm["zone_interest_acc"] > 0.90
    assert mm["zone_interest_precision"] > 0.68
    assert mm["zone_interest_recall"] > 0.74
    assert mm["zone_size_mae"] < 0.045
    assert mm["ring_present_acc"] > 0.88
    assert mm["ring_dx_mae"] < 0.42
    assert mm["ring_dy_mae"] < 0.30
    assert mm["ring_radius_mae"] < 0.17
    assert mm["overall_mae"] < 0.13
    sc = metrics["domains"]["scenes"]
    assert sc["line_present_acc"] > 0.88
    assert sc["line_color_acc"] > 0.88
    assert sc["line_offset_mae"] < 0.20
    assert sc["zone_interest_acc"] > 0.93
    assert sc["zone_interest_precision"] > 0.78
    assert sc["zone_interest_recall"] > 0.86
    assert sc["zone_size_mae"] < 0.05
    assert sc["ring_present_acc"] > 0.97
    assert sc["overall_mae"] < 0.10
    pl = metrics["domains"]["pool"]
    assert pl["line_present_acc"] > 0.60
    assert pl["line_color_acc"] > 0.35
    assert pl["line_offset_mae"] < 0.48
    assert pl["zone_interest_acc"] > 0.87
    assert pl["zone_size_mae"] < 0.05
    assert pl["ring_present_acc"] > 0.72
    assert pl["ring_dx_mae"] < 0.45
    assert pl["ring_dy_mae"] < 0.33
    assert pl["ring_radius_mae"] < 0.17
    assert pl["overall_mae"] < 0.16


def test_vision72_fresh_scenes_and_pool_quality(vision72_model):
    rng = np.random.default_rng(777)
    frames, targets = [], []
    for _ in range(30):
        frame, lab = sample_random_scene(rng, augment=True, height=48, width=72)
        frames.append(frame)
        targets.append(labels_to_targets(lab))
    frames_arr = np.stack(frames)
    tgt = np.stack(targets)
    pred_u8 = np.stack([vision72_model.simulate(f) for f in frames_arr])
    assert pred_u8.dtype == np.uint8 and pred_u8.shape == (30, VISION_OUTPUT_COUNT)
    pred = pred_u8.astype(np.float32) / 255.0
    present_true = tgt[:, OUTPUT_LINE_PRESENT] > 0.5
    assert float(np.mean((pred[:, OUTPUT_LINE_PRESENT] >= 0.5) == present_true)) > 0.80
    tcol = tgt[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    pcol = pred[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    assert float(np.mean(np.argmax(pcol[present_true], 1) == np.argmax(tcol[present_true], 1))) > 0.60
    tgt_off = 2.0 * tgt[:, OUTPUT_LINE_OFFSET] - 1.0
    pred_off = 2.0 * pred[:, OUTPUT_LINE_OFFSET] - 1.0
    assert float(np.mean(np.abs(pred_off[present_true] - tgt_off[present_true]))) < 0.30
    tz = tgt[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    pz = pred[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    assert float(np.mean((pz[:, :, 0] >= 0.5) == (tz[:, :, 0] >= 0.5))) > 0.88
    assert float(np.mean(np.abs(pz[:, :, 1] - tz[:, :, 1]))) < 0.09
    assert float(np.mean(np.abs(pred - tgt))) < 0.11

    from nya.pool_dataset import generate_pool_dataset

    frames_p, _, targets_p = generate_pool_dataset(
        30, 20261299, render_w=160, render_h=120, width=72, height=48
    )
    pred_p_u8 = np.stack([
        vision72_model.simulate(np.ascontiguousarray(f.transpose(1, 2, 0)))
        for f in frames_p
    ])
    pred_p = pred_p_u8.astype(np.float32) / 255.0
    present_true = targets_p[:, OUTPUT_LINE_PRESENT] > 0.5
    assert float(np.mean((pred_p[:, OUTPUT_LINE_PRESENT] >= 0.5) == present_true)) > 0.55
    tcol = targets_p[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    pcol = pred_p[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    assert float(np.mean(np.argmax(pcol[present_true], 1) == np.argmax(tcol[present_true], 1))) > 0.35
    tgt_off = 2.0 * targets_p[:, OUTPUT_LINE_OFFSET] - 1.0
    pred_off = 2.0 * pred_p[:, OUTPUT_LINE_OFFSET] - 1.0
    assert float(np.mean(np.abs(pred_off[present_true] - tgt_off[present_true]))) < 0.48
    tz = targets_p[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    pz = pred_p[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    ti, pi = tz[:, :, 0] >= 0.5, pz[:, :, 0] >= 0.5
    assert float(np.mean(pi == ti)) > 0.82
    assert float(np.mean(np.abs(pz[:, :, 1] - tz[:, :, 1]))) < 0.06
    assert float(np.mean(np.abs(pred_p - targets_p))) < 0.17
    ring_true = targets_p[:, 26] > 0.5
    ring_pred = pred_p[:, 26] >= 0.5
    assert int(ring_true.sum()) >= 3
    assert float(np.mean(ring_true == ring_pred)) > 0.60


def test_vision_model_fresh_scenes_quality(vision_model):
    rng = np.random.default_rng(777)
    frames = []
    targets = []
    for _ in range(50):
        frame, lab = sample_random_scene(rng, augment=True)
        frames.append(frame)
        targets.append(labels_to_targets(lab))
    frames_arr = np.stack(frames)
    tgt = np.stack(targets)
    pred_u8 = np.stack([vision_model.simulate(f) for f in frames_arr])
    assert pred_u8.dtype == np.uint8
    assert pred_u8.shape == (50, VISION_OUTPUT_COUNT)
    pred = pred_u8.astype(np.float32) / 255.0

    present_true = tgt[:, OUTPUT_LINE_PRESENT] > 0.5
    present_acc = float(np.mean((pred[:, OUTPUT_LINE_PRESENT] >= 0.5) == present_true))
    assert present_acc > 0.80

    tcol = tgt[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    pcol = pred[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    color_acc = float(
        np.mean(np.argmax(pcol[present_true], 1) == np.argmax(tcol[present_true], 1))
    )
    assert color_acc > 0.55

    tgt_off = 2.0 * tgt[:, OUTPUT_LINE_OFFSET] - 1.0
    pred_off = 2.0 * pred[:, OUTPUT_LINE_OFFSET] - 1.0
    offset_mae = float(np.mean(np.abs(pred_off[present_true] - tgt_off[present_true])))
    assert offset_mae < 0.32

    tz = tgt[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    pz = pred[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    ti = tz[:, :, 0] >= 0.5
    pi = pz[:, :, 0] >= 0.5
    assert float(np.mean(pi == ti)) > 0.88
    tp = float(np.sum(pi & ti))
    fn = float(np.sum(~pi & ti))
    assert tp / max(tp + fn, 1.0) > 0.70
    assert float(np.mean(np.abs(pz[:, :, 1] - tz[:, :, 1]))) < 0.09
    assert float(np.mean(np.abs(pred - tgt))) < 0.11


def test_vision_model_fresh_pool_quality(vision_model):
    from nya.pool_dataset import generate_pool_dataset

    frames, _, targets = generate_pool_dataset(60, 20261299)
    pred_u8 = np.stack([
        vision_model.simulate(np.ascontiguousarray(f.transpose(1, 2, 0))) for f in frames
    ])
    assert pred_u8.dtype == np.uint8
    pred = pred_u8.astype(np.float32) / 255.0

    present_true = targets[:, OUTPUT_LINE_PRESENT] > 0.5
    present_pred = pred[:, OUTPUT_LINE_PRESENT] >= 0.5
    assert float(np.mean(present_true == present_pred)) > 0.58

    tcol = targets[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    pcol = pred[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    color_acc = float(
        np.mean(np.argmax(pcol[present_true], 1) == np.argmax(tcol[present_true], 1))
    )
    assert color_acc > 0.45

    tgt_off = 2.0 * targets[:, OUTPUT_LINE_OFFSET] - 1.0
    pred_off = 2.0 * pred[:, OUTPUT_LINE_OFFSET] - 1.0
    offset_mae = float(np.mean(np.abs(pred_off[present_true] - tgt_off[present_true])))
    assert offset_mae < 0.50

    tz = targets[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    pz = pred[:, OUTPUT_ZONES_START:OUTPUT_ZONES_START + 2 * ZONE_COUNT].reshape(-1, ZONE_COUNT, 2)
    ti = tz[:, :, 0] >= 0.5
    pi = pz[:, :, 0] >= 0.5
    assert float(np.mean(pi == ti)) > 0.82
    # empty zones on pool texture (tiles, grout, water) must stay calm
    assert float(np.mean(pz[:, :, 0][~ti])) < 0.25
    assert float(np.mean(np.abs(pz[:, :, 1] - tz[:, :, 1]))) < 0.06
    assert float(np.mean(np.abs(pred - targets))) < 0.16
    # ring/gate head: frames with a visible ring are recognised
    ring_true = targets[:, 26] > 0.5
    ring_pred = pred[:, 26] >= 0.5
    assert int(ring_true.sum()) >= 5
    assert float(np.mean(ring_true == ring_pred)) > 0.60


def _looming_sequence(steps: int = 30):
    bg = random_background(np.random.default_rng(202))
    dt = 0.05
    frames = []
    radii = []
    for i in range(steps):
        t = i * dt
        r = 1.5 + 5.5 * min(1.0, t / 1.0)
        radii.append(r)
        obj = SceneObject("circle", 4, 18.0, 12.0, float(r), (215.0, 50.0, 55.0))
        frame, _ = render_scene([obj], None, rng=None, background=bg)
        frames.append(frame)
    return np.stack(frames), np.asarray(radii)


def test_vision_to_psyche_looming_and_presets(env, vision_model):
    vision_model, sensor_model, psyche = env
    frames, radii = _looming_sequence(30)
    record = ["fear", "comfort", "interest", "interest.zone4"]
    vision_out = np.stack([vision_model.simulate(f) for f in frames])
    res = {}
    for preset in ("neutral", "brave", "coward"):
        res[preset] = run_vision_sequence(
            frames,
            vision_model,
            sensor_model,
            psyche,
            dt=0.05,
            preset=preset,
            record=record,
            vision_outputs_q=vision_out,
        )
    v = vision_out.astype(np.float32) / 255.0
    interest4 = v[:, OUTPUT_ZONES_START + 2 * 4]
    size4 = v[:, OUTPUT_ZONES_START + 2 * 4 + 1]
    assert float(radii[-1]) > 6.0
    assert float(interest4[-5:].mean()) > 0.5
    assert float(size4[-5:].mean()) > float(size4[:5].mean()) + 0.2

    fear_neutral = res["neutral"].channels["fear"]
    fear_brave = res["brave"].channels["fear"]
    fear_coward = res["coward"].channels["fear"]
    assert float(fear_neutral.max()) > 0.15
    assert float(fear_brave.max()) < float(fear_neutral.max()) - 0.03
    assert float(fear_coward.max()) > float(fear_neutral.max()) + 0.03
    assert float(res["neutral"].channels["comfort"].min()) < 0.99
    assert res["neutral"].vision_outputs_q.shape == (30, VISION_OUTPUT_COUNT)
    assert res["neutral"].sensor_inputs_q.shape == (30, 14)
    assert res["neutral"].sensor_outputs.shape == (30, 5)

    # precomputed outputs path equals the direct model run
    res_direct = run_vision_sequence(
        frames[:3],
        vision_model,
        sensor_model,
        psyche,
        dt=0.05,
        preset="neutral",
        record=record,
    )
    res_pre = run_vision_sequence(
        frames[:3],
        vision_model,
        sensor_model,
        psyche,
        dt=0.05,
        preset="neutral",
        record=record,
        vision_outputs_q=vision_out[:3],
    )
    for name in record:
        assert np.allclose(res_direct.channels[name], res_pre.channels[name], atol=1e-6)


def test_vision_pipeline_validation(env):
    vision_model, sensor_model, psyche = env
    good = np.zeros((2, FRAME_H, FRAME_W, FRAME_CHANNELS), dtype=np.uint8)
    with pytest.raises(ModelError):
        run_vision_sequence(good[:, :10], vision_model, sensor_model, psyche)
    with pytest.raises(ModelError):
        run_vision_sequence(good.astype(np.float32), vision_model, sensor_model, psyche)
    with pytest.raises(ModelError):
        run_vision_sequence(np.full(good.shape, 300, dtype=np.int64), vision_model, sensor_model, psyche)
    with pytest.raises(ModelError):
        run_vision_sequence(good[:0], vision_model, sensor_model, psyche)
    with pytest.raises(ModelError):
        run_vision_sequence(good, vision_model, sensor_model, psyche,
                            sensor_values=np.zeros((5, 7)))
    with pytest.raises(ModelError):
        run_vision_sequence(good, vision_model, sensor_model, psyche,
                            vision_outputs_q=np.zeros((2, 10), dtype=np.uint8))
    with pytest.raises(ModelError):
        run_vision_sequence(good, vision_model, sensor_model, psyche,
                            vision_outputs_q=np.full((2, 26), 1.5))


def test_simulate_vision_cli(tmp_path):
    out_dir = tmp_path / "vision_out"
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "simulate_vision.py"),
        "--out-dir",
        str(out_dir),
        "--vision-spec",
        str(VISION_SPEC),
        "--sensor-spec",
        str(SENSOR_SPEC),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stderr
    assert "line examples" in proc.stdout and "looming demo" in proc.stdout
    for fname in ("line_examples.png", "looming_demo.png", "looming_frames.png"):
        p = out_dir / fname
        assert p.is_file() and p.stat().st_size > 2000
