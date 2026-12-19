import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nya.bench import ModelSession, rgb_to_yuv
from nya.line_follow import LineFollowerConfig, run_line_follow
from nya.multiline import (
    detect_color_line_offset,
    multiline_config,
    multiline_paths,
)
from nya.pool_sim import PoolConfig, PoolLine, PoolSim, pool_lines, target_pool_line

TOOLS_DIR = Path(__file__).resolve().parents[1]


def test_multiline_scenario_rendering_and_labels():
    lines2 = multiline_paths(count=2)
    lines3 = multiline_paths(count=3)
    assert len(lines2) == 2 and len(lines3) == 3
    assert {ln.color_name for ln in lines3} == {"yellow", "red", "blue"}

    cfg = multiline_config("red", count=3, background_style="tiles")
    sim = PoolSim(cfg, seed=1)
    sim.place_on_line(0.15)
    assert sim.yaw_deg == pytest.approx(30.0, abs=6.0)
    # all three coloured lines are present and projected near the centre
    cands = {ln.color_name: sim._line_candidate(ln) for ln in pool_lines(cfg)}
    assert set(cands) == {"yellow", "red", "blue"}
    assert cands["red"][0] == 1.0
    assert abs(cands["red"][1]) < 0.12
    assert cands["red"][2] == 2  # red index in LINE_COLORS

    # ground-truth target selection: target colour vs closest-to-centre rule
    cfg_target = multiline_config("yellow", count=3)
    cfg_center = PoolConfig(
        width=cfg_target.width, length=cfg_target.length, depth=cfg_target.depth,
        markers=(), lines=cfg_target.lines, line_label_rule="center",
        line_color_name="yellow",
    )
    sim_t = PoolSim(cfg_target, seed=1)
    sim_t.place_on_line(0.15)
    assert sim_t.line_ground_truth()[2] == 5  # yellow
    sim_c = PoolSim(cfg_center, seed=1)
    sim_c.place_on_line(0.15)
    gt_c = sim_c.line_ground_truth()
    assert gt_c[0] == 1.0 and gt_c[2] in (2, 4, 5)

    with pytest.raises(ValueError):
        multiline_config("green", count=3)
    with pytest.raises(ValueError):
        detect_color_line_offset(np.zeros((24, 36, 3), dtype=np.uint8), "purple")


def test_color_selector_offsets_for_each_line():
    for bg in ("tiles", "plain"):
        for target in ("yellow", "red", "blue"):
            cfg = multiline_config(target, count=3, background_style=bg)
            sim = PoolSim(cfg, seed=1)
            sim.place_on_line(0.15)
            img = sim.step(0.0)
            yuv = np.ascontiguousarray(rgb_to_yuv(img, 36, 24))
            present, offset = detect_color_line_offset(yuv, target)
            assert present > 0.7, (bg, target, present)
            assert abs(offset) < 0.12, (bg, target, offset)
            # a lateral perturbation is tracked in the right direction
            sim.x = sim.x - 0.18
            img2 = sim.step(0.0)
            yuv2 = np.ascontiguousarray(rgb_to_yuv(img2, 36, 24))
            p2, off2 = detect_color_line_offset(yuv2, target)
            assert p2 > 0.5 and abs(off2) > 0.03


def test_multiline_follower_passes_each_line_separately():
    session = ModelSession()
    results = {}
    for target in ("yellow", "red", "blue"):
        cfg = multiline_config(target, count=3, background_style="tiles")
        res = run_line_follow(
            cfg,
            LineFollowerConfig(
                target_color=target, use_color_selector=True, lost_grace=0.7
            ),
            max_time=20.0, seed=1, session=session,
        )
        results[target] = res
        s = res.summary
        path_len = float(s["path_length_m"])
        coverage = float(s["distance_m"]) / max(path_len, 1e-6)
        assert coverage >= 0.82, (target, s["reason"], s["distance_m"], path_len)
        assert s["lateral_max_cm"] < 15.0, (target, s["lateral_max_cm"])
        assert s["offset_mae"] < 0.05, (target, s["offset_mae"])
        assert s["detect_rate"] > 0.85, (target, s["detect_rate"])
        assert s["color_acc"] > 0.85, (target, s["color_acc"])
        assert s["perception"] == "color_selector"
    # the neural model's single line head is compared in the summary
    assert results["yellow"].summary["model_offset_mae"] > 0.05
    assert results["yellow"].summary["model_color_acc"] < 0.5


def test_multiline_cli_smoke(tmp_path):
    proc = subprocess.run(
        [
            sys.executable, str(TOOLS_DIR / "simulate_pool_multiline.py"),
            "--lines", "2", "--background", "plain", "--max-time", "2",
            "--no-plot",
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "итог:" in proc.stdout and "линий" in proc.stdout
