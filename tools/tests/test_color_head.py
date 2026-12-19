import json
from pathlib import Path

import numpy as np
import pytest

from nya.bench import rgb_to_yuv
from nya.color_head import ColorHead, ColorHeadOutput, ColorHeadWeights
from nya.line_follow import LineFollowerConfig, run_line_follow
from nya.pool_sim import PoolConfig, PoolSim
from nya.vision import LINE_COLORS

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAD_PATH = REPO_ROOT / "models" / "vision" / "color_head_36x24.npz"
METRICS_PATH = REPO_ROOT / "models" / "vision" / "color_head_36x24_metrics.json"


def test_color_head_metadata_and_metrics():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["name"] == "color_head_36x24"
    assert metrics["input"] == [24, 36, 3]
    assert metrics["rows"] == [20, 23]
    assert metrics["hidden"] == 32
    assert metrics["params"] == 524
    assert metrics["macs"] == 24384
    mm = metrics["metrics"]
    assert mm["offset_mae"] < 0.05
    assert mm["presence_acc"] > 0.95
    assert mm["presence_precision"] > 0.92
    assert mm["presence_recall"] > 0.92
    single = mm["single_line"]
    assert single["offset_mae"] < 0.03
    assert single["presence_recall"] > 0.94
    assert single["color_acc_single"] > 0.97
    multi = mm["multi_line"]
    assert multi["offset_mae"] < 0.055
    assert multi["presence_recall"] > 0.92

    head = ColorHead(path=HEAD_PATH)
    w = head.weights
    assert w.frame_h == 24 and w.frame_w == 36
    assert w.rows_start == 20 and w.rows_end == 23
    assert w.hidden == 32
    assert w.params == 524
    assert w.macs == 24384
    assert w.colors == LINE_COLORS


def test_color_head_forward_ranges_and_single_line_colors():
    head = ColorHead(path=HEAD_PATH)
    neutral = np.full((24, 36, 3), 128, dtype=np.uint8)
    out = head(neutral)
    assert isinstance(out, ColorHeadOutput)
    assert out.offsets.shape == (6,)
    assert out.probabilities.shape == (6,)
    assert np.all(out.offsets >= -1.0) and np.all(out.offsets <= 1.0)
    assert np.all(out.probabilities >= 0.0) and np.all(out.probabilities <= 1.0)
    with pytest.raises(ValueError):
        head(np.zeros((23, 36, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        head(np.zeros((24, 36, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        out.for_color("purple")

    # one frame per colour: the head should name the line colour and locate it
    for color in LINE_COLORS:
        cfg = PoolConfig(
            line_color_name=color,
            background_style="tiles",
            markers=(),
        )
        sim = PoolSim(cfg, seed=1)
        sim.place_on_line(0.15)
        yuv = np.ascontiguousarray(rgb_to_yuv(sim.step(0.0), 36, 24))
        res = head(yuv)
        best_color, prob, offset = res.best()
        assert prob > 0.4, (color, prob)
        assert best_color == color, (color, best_color, res.probabilities)
        assert abs(offset) < 0.2, (color, offset)


def test_run_line_follow_custom_perception_integration():
    head = ColorHead(path=HEAD_PATH)

    def perceive(yuv, _cfg):
        color, prob, offset = head(yuv).best()
        return prob, offset, color if prob >= 0.5 else "none"

    cfg = PoolConfig(line_color_name="yellow", background_style="tiles", markers=())
    res = run_line_follow(
        cfg, LineFollowerConfig(), max_time=1.5, seed=1, perception=perceive,
    )
    assert res.rows
    assert res.summary["perception"] == "custom"
    # the single yellow line should be recognized from the start
    assert res.rows[0].line_color == "yellow"
    assert res.rows[0].line_present > 0.5
