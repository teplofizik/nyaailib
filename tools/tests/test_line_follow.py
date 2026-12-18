import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from nya.line_follow import (
    LineFollowResult,
    LineFollower,
    LineFollowerConfig,
    run_line_follow,
)
from nya.pool_sim import PoolConfig, PoolSim, s_curve_path

TOOLS_DIR = Path(__file__).resolve().parents[1]


def test_line_follower_control_law():
    f = LineFollower(LineFollowerConfig(ema=1.0))
    fwd, turn = f.update(0.9, 0.0, 0.1)
    assert f.mode == "track"
    assert fwd > 0.3 and abs(turn) < 1e-6

    # positive offset = line on the right -> turn right (positive turn)
    _, turn_r = f.update(0.9, 0.3, 0.1)
    _, turn_l = f.update(0.9, -0.3, 0.1)
    assert turn_r > 0.3 and turn_l < -0.3
    assert turn_r == pytest.approx(-turn_l, abs=1e-9)

    # dead zone suppresses the model's small centre bias
    f2 = LineFollower(LineFollowerConfig(ema=1.0))
    fwd_dz, turn_dz = f2.update(0.9, 0.04, 0.1)
    assert turn_dz == 0.0 and fwd_dz > 0.3

    # marginal confidence -> slow crawl, still steering
    fwd_s, turn_s = f2.update(0.4, 0.1, 0.1)
    assert f2.mode == "slow" and 0.0 < fwd_s < 0.2 and turn_s > 0.0

    # steering saturates
    f3 = LineFollower(LineFollowerConfig(ema=1.0))
    _, turn_sat = f3.update(0.95, 0.9, 0.1)
    assert turn_sat == 1.0

    # speed decreases as the line moves towards the image edge
    f4 = LineFollower(LineFollowerConfig(ema=1.0))
    fwd_center, _ = f4.update(0.9, 0.0, 0.1)
    fwd_edge, _ = f4.update(0.9, 0.6, 0.1)
    assert fwd_edge < fwd_center


def test_line_follower_loss_and_recovery():
    f = LineFollower(LineFollowerConfig(lost_stop_time=0.8))
    fwd, turn = f.update(0.1, 0.0, 0.5)
    assert fwd == 0.0 and turn == 0.0
    assert f.mode == "lost" and not f.is_lost
    f.update(0.1, 0.0, 0.5)
    assert f.is_lost
    f.update(0.9, 0.0, 0.1)
    assert not f.is_lost and f.lost_time == 0.0 and f.mode == "track"

    f.update(0.9, 0.4, 0.1)
    f.reset()
    assert f.filtered_offset == 0.0 and f.lost_time == 0.0 and not f.is_lost


def test_run_line_follow_tracks_line_headless():
    cfg = PoolConfig(markers=(), render_w=120, render_h=90, line_color_name="yellow")
    res = run_line_follow(cfg, LineFollowerConfig(), max_time=4.0, seed=1,
                          collect_frames=True)
    assert isinstance(res, LineFollowResult)
    assert len(res.rows) > 20 and len(res.frames) == len(res.rows)
    assert res.frames[0].shape == (90, 120, 3)
    assert res.color == "yellow" and res.markers is False

    s = res.summary
    assert s["reason"] == "timeout"
    assert s["distance_m"] > 0.8
    assert s["lateral_max_cm"] < 15.0
    assert s["detect_rate"] > 0.8
    assert s["mean_present"] > 0.6
    assert s["offset_mae"] < 0.2
    assert s["color_acc"] > 0.6
    assert res.buckets and res.buckets[0]["frames"] > 0
    assert res.buckets[0]["detect_rate"] > 0.8

    # deterministic for the same seed: the first second matches a shorter run
    res_short = run_line_follow(cfg, LineFollowerConfig(), max_time=1.0, seed=1)
    assert res_short.rows[0].y == pytest.approx(res.rows[0].y)
    assert res_short.rows[-1].y == pytest.approx(res.rows[9].y)


def test_s_curve_path_and_place_on_line():
    import numpy as np

    path = s_curve_path(5.0, 7.0)
    assert len(path) >= 16
    xs = np.array([p[0] for p in path])
    ys = np.array([p[1] for p in path])
    assert np.all(np.diff(ys) > 0.0)
    # bends to both sides of the pool centre
    assert xs.max() > 0.4 and xs.min() < -0.4
    assert np.abs(xs).max() <= 5.0 / 2.0 - 0.29
    headings = np.degrees(np.arctan2(np.diff(xs), np.diff(ys)))
    assert headings.max() > 20.0 and headings.min() < -20.0
    assert abs(headings[0]) < 5.0

    sim = PoolSim(PoolConfig(line_path=path, markers=(), render_w=120, render_h=90), seed=1)
    sim.place_on_line(0.0)
    assert sim.x == pytest.approx(path[0][0], abs=1e-6)
    assert sim.y == pytest.approx(path[0][1], abs=1e-6)
    assert sim.yaw_deg == pytest.approx(float(headings[0]), abs=1e-3)
    sim.place_on_line(0.15)
    assert sim.y == pytest.approx(path[0][1] + 0.15, abs=0.08)
    assert sim.x > path[0][0]  # moved along the first bend
    assert sim.yaw_deg > 3.0
    assert sim.z == pytest.approx(0.58 * 2.2)


def test_run_line_follow_curve_forces_turning():
    path = s_curve_path(5.0, 7.0)
    cfg = PoolConfig(line_path=path, markers=(), render_w=120, render_h=90,
                     line_color_name="yellow")
    res = run_line_follow(cfg, LineFollowerConfig(), max_time=6.0, seed=1)
    s = res.summary
    assert s["reason"] == "timeout"
    assert s["distance_m"] > 1.2
    xs = [r.x for r in res.rows]
    yaws = [r.yaw_deg for r in res.rows]
    turns = [r.turn for r in res.rows]
    # the robot actually turns right along the first bend and moves sideways
    assert max(xs) - min(xs) > 0.5
    assert max(yaws) - min(yaws) > 25.0
    assert max(turns) > 0.2 and min(turns) > -0.25
    assert sum(1 for t in turns if t > 0.15) >= 10
    assert s["detect_rate"] > 0.8 and s["mean_present"] > 0.7
    assert s["lateral_max_cm"] < 55.0
    assert s["path_length_m"] > 7.0


def test_gui_smoke_pool_auto_line():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--pool",
            "--auto-line",
            "--no-markers",
            "--preset",
            "neutral",
            "--smoke-test",
            "8",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    m = re.search(
        r"SMOKE_OK .*pool_x=([-0-9.]+) pool_y=([-0-9.]+)", proc.stdout
    )
    assert m, proc.stdout + proc.stderr
    x, y = float(m.group(1)), float(m.group(2))
    # started at landing pose y=-2.10 and moved forward under model control
    assert y > -2.08
    assert abs(x) < 0.3


def test_gui_smoke_pool_auto_line_curve():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--pool",
            "--auto-line",
            "--no-markers",
            "--curve",
            "--preset",
            "neutral",
            "--smoke-test",
            "10",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    m = re.search(
        r"SMOKE_OK .*pool_x=([-0-9.]+) pool_y=([-0-9.]+)", proc.stdout
    )
    assert m, proc.stdout + proc.stderr
    x, y = float(m.group(1)), float(m.group(2))
    # starts aligned on the S-curve near (-0.886, -3.05) and drives forward
    # while turning right along the first bend
    assert y > -3.0
    assert x > -0.87
