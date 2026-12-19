import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nya.marker_approach import (
    MarkerApproacher,
    MarkerApproachConfig,
    run_marker_approach,
)
from nya.pool_sim import PoolConfig

TOOLS_DIR = Path(__file__).resolve().parents[1]


def _zones(col=None, row=1, interest=0.9, size=0.3):
    zi = np.zeros((3, 3), dtype=np.float32)
    zs = np.zeros((3, 3), dtype=np.float32)
    if col is not None:
        zi[row, col] = interest
        zs[row, col] = size
    return zi.ravel(), zs.ravel()


def test_marker_approacher_steering_and_search():
    a = MarkerApproacher(MarkerApproachConfig(steer_ema=1.0))
    zi, zs = _zones(1, 1)
    fwd, turn = a.update(zi, zs, 0.1, 0.1)
    assert a.phase == "approach"
    assert fwd > 0.4 and abs(turn) < 1e-6

    zi, zs = _zones(2, 1)
    fwd_r, turn_r = a.update(zi, zs, 0.1, 0.1)
    zi, zs = _zones(0, 1)
    fwd_l, turn_l = a.update(zi, zs, 0.1, 0.1)
    assert fwd_r > 0.0 and fwd_l > 0.0
    assert turn_r > 0.2 and turn_l < -0.2

    # marker lost -> stop moving forward, turn towards the last seen side
    zi, zs = _zones(None)
    fwd_lost, turn_lost = a.update(zi, zs, 0.1, 0.1)
    assert fwd_lost == 0.0 and turn_lost < 0.0
    assert a.phase == "search"

    # marginal confidence -> slow crawl, still steers
    b = MarkerApproacher(MarkerApproachConfig(steer_ema=1.0))
    zi, zs = _zones(2, 1, interest=0.4, size=0.2)
    fwd_slow, turn_slow = b.update(zi, zs, 0.1, 0.1)
    assert 0.0 < fwd_slow < 0.4 and turn_slow > 0.0


def test_marker_approacher_stop_when_big_and_scary():
    a = MarkerApproacher(MarkerApproachConfig(steer_ema=1.0))
    # high fear, but the marker is still small -> keeps approaching
    zi, zs = _zones(1, 1, size=0.3)
    fwd, _ = a.update(zi, zs, 0.9, 0.1)
    assert not a.stopped and fwd > 0.0

    # marker is big enough (coverage = 0.9/9 = 10% >= 9%) and fear above
    # threshold -> latched stop
    zi, zs = _zones(1, 1, size=0.9)
    fwd, turn = a.update(zi, zs, 0.3, 0.1)
    assert fwd == 0.0 and turn == 0.0
    assert a.stopped and a.stop_reason == "fear"
    # stays stopped even after fear decays
    fwd, turn = a.update(zi, zs, 0.0, 0.1)
    assert fwd == 0.0 and turn == 0.0 and a.stopped
    a.reset()
    assert not a.stopped and a.stop_reason is None and a.phase == "search"

    # fearless but the marker is huge -> size limit stop
    b = MarkerApproacher(MarkerApproachConfig(steer_ema=1.0))
    zi = np.zeros((3, 3), dtype=np.float32)
    zs = np.zeros((3, 3), dtype=np.float32)
    zi[1, 1] = 0.9
    zs[1, 1] = 1.0
    zs[0, 1] = 0.6
    zs[2, 1] = 0.6  # coverage = 2.2/9 = 24.4% >= 24%
    fwd, turn = b.update(zi.ravel(), zs.ravel(), 0.0, 0.1)
    assert fwd == 0.0 and turn == 0.0
    assert b.stopped and b.stop_reason == "size"


def test_marker_approach_closed_loop_notice_approach_stop():
    cfg = PoolConfig(background_style="tiles", render_w=120, render_h=90)
    res = run_marker_approach(
        cfg, preset="neutral", max_time=12.0, hold_time=1.0, seed=1,
        collect_frames=True,
    )
    s = res.summary
    assert s["detected"] and s["detect_time_s"] == 0.0
    assert s["detected_frac"] > 0.95
    assert s["mean_interest_seen"] > 0.7
    assert s["stopped"] and s["reason"] in ("fear", "size")
    assert s["stop_clearance_m"] > 0.4
    assert s["stop_coverage"] >= 0.09
    assert s["peak_fear"] >= 0.2

    rows = res.rows
    assert rows[-1].y > rows[0].y + 1.0  # swam forward to the wall marker
    stop_idx = next(i for i, r in enumerate(rows) if r.phase == "stopped")
    assert stop_idx > 20
    assert any(r.phase == "stopped" for r in rows[stop_idx + 3:])  # holds still
    assert len(res.frames) == len(rows)
    assert res.frames[0].shape == (90, 120, 3)

    # character matters: a coward stops farther from the scary marker
    # than a brave robot (which is stopped by the huge-size safety limit)
    brave = run_marker_approach(
        cfg, preset="brave", max_time=12.0, hold_time=0.4, seed=1
    )
    coward = run_marker_approach(
        cfg, preset="coward", max_time=12.0, hold_time=0.4, seed=1
    )
    assert brave.summary["stopped"] and coward.summary["stopped"]
    assert (
        coward.summary["stop_clearance_m"]
        > brave.summary["stop_clearance_m"] + 0.2
    )


def test_gui_smoke_pool_auto_marker():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--pool",
            "--auto-marker",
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
    assert "SMOKE_OK" in proc.stdout
    m = re.search(r"SMOKE_OK .*pool_x=([-0-9.]+) pool_y=([-0-9.]+)", proc.stdout)
    assert m, proc.stdout + proc.stderr
    x, y = float(m.group(1)), float(m.group(2))
    # start pose is (-0.4, -0.21); the robot swims forward and slightly right
    # towards the target marker on the far wall (x=+0.5)
    assert y > -0.08
    assert x > -0.40
