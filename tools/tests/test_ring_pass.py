import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nya.pool_sim import PoolConfig
from nya.ring_pass import (
    RingPassConfig,
    RingPasser,
    default_ring,
    run_ring_pass,
    slalom_rings,
)

TOOLS_DIR = Path(__file__).resolve().parents[1]


def _zones(col_weights, size_weights):
    zi = np.zeros(9, dtype=np.float32)
    zs = np.zeros(9, dtype=np.float32)
    for idx, (i, s) in enumerate(zip(col_weights, size_weights)):
        zi[idx] = i
        zs[idx] = s
    return zi, zs


def test_ring_passer_track_steer_and_search():
    c = RingPassConfig(steer_ema=1.0)
    p = RingPasser(c)
    zi = np.full(9, 0.05, dtype=np.float32)
    zs = np.full(9, 0.02, dtype=np.float32)
    zi[4] = 0.9
    zs[4] = 0.10
    fwd, turn, vert = p.update(0.9, 0.0, -0.3, 0.3, zi, zs, 0.1)
    assert p.phase == "track"
    assert fwd > 0.2 and vert == 0.0 and abs(turn) < 1e-6

    # ring to the right (ring.dx + zones on the right) -> turn right
    zi_r = np.zeros(9, dtype=np.float32)
    zs_r = np.zeros(9, dtype=np.float32)
    zi_r[5] = 0.9
    zs_r[5] = 0.10
    _, turn_r, _ = p.update(0.9, 0.3, -0.3, 0.3, zi_r, zs_r, 0.1)
    assert turn_r > 0.1
    # ring on the left -> turn left
    p.reset()
    zi_l = np.zeros(9, dtype=np.float32)
    zs_l = np.zeros(9, dtype=np.float32)
    zi_l[3] = 0.9
    zs_l[3] = 0.10
    _, turn_l, _ = p.update(0.9, -0.3, -0.3, 0.3, zi_l, zs_l, 0.1)
    assert turn_l < -0.1

    # lost before being tracked -> search: no forward, turn towards side
    p.reset()
    fwd_lost, turn_lost, _ = p.update(0.05, 0.0, 0.0, 0.0, zi_l, zs_l, 0.1)
    assert fwd_lost == 0.0 and turn_lost > 0.0 and p.phase == "search"


def test_ring_passer_big_then_surrounds_commit():
    c = RingPassConfig()
    p = RingPasser(c)
    zi = np.zeros(9, dtype=np.float32)
    zs = np.zeros(9, dtype=np.float32)
    zi[4] = 0.95
    zs[4] = 0.55  # coverage 0.55/9 = 0.061 >= need_seen_cov
    # track for > 0.8 s with growing (still visible) ring coverage
    for k in range(10):
        fwd, turn, _ = p.update(0.95, 0.0, -0.35, 0.3, zi, zs, 0.1)
        assert p.phase == "track" and fwd > 0.0
    # now the ring surrounds the view: zone coverage collapses -> commit
    zi_small = np.zeros(9, dtype=np.float32)
    zs_small = np.zeros(9, dtype=np.float32)
    zi_small[4] = 0.9
    zs_small[4] = 0.05  # coverage 0.0056 < close_cov_drop
    fwd, turn, vert = p.update(0.85, 0.0, -0.5, 0.6, zi_small, zs_small, 0.1)
    assert p.phase == "commit" and fwd == pytest.approx(c.commit_speed) and turn == 0.0
    # stays committed straight for commit_time regardless of noisy vision
    for k in range(int(round(c.commit_time / 0.1)) - 1):
        fwd, turn, vert = p.update(0.1, 0.5, 0.2, 0.2, zi_small, zs_small, 0.1)
        assert p.phase == "commit" and fwd == pytest.approx(c.commit_speed)
        assert turn == 0.0 and vert == 0.0
    fwd, turn, _ = p.update(0.0, 0.0, 0.0, 0.0, zi_small, zs_small, 0.1)
    assert p.passed_count == 1 and p.phase == "search"
    assert len(p.pass_events) == 1


def test_ring_pass_closed_loop_single_ring_and_backgrounds():
    cfg = PoolConfig(cam_pitch_deg=12.0, markers=(), line_width=0.0)
    ring = default_ring(cfg)
    for bg in ("tiles", "plain"):
        cfg_bg = PoolConfig(
            cam_pitch_deg=12.0, markers=(), line_width=0.0, background_style=bg
        )
        res = run_ring_pass(cfg_bg, rings=(ring,), max_time=20.0, seed=1,
                            collect_frames=(bg == "tiles"))
        s = res.summary
        assert s["detected"] and s["detected_frac"] > 0.8
        assert s["rings_passed"] == 1 and s["reason"] == "passed_all"
        assert s["first_radial_error_m"] < 0.45
        assert s["first_clearance_m"] > 0.15
        assert len(res.crossings) == 1 and res.crossings[0].passed
        if bg == "tiles":
            assert len(res.frames) == len(res.rows)
            assert res.frames[0].shape == (120, 160, 3)

    # a ring shifted to the side is still threaded
    shifted = type(ring)(-0.55, ring.y, ring.z, ring.radius, ring.thickness, ring.color)
    res2 = run_ring_pass(cfg, rings=(shifted,), max_time=20.0, seed=1)
    assert res2.summary["rings_passed"] == 1
    assert res2.summary["first_radial_error_m"] < shifted.radius


def test_ring_pass_sparse_slalom_two_rings():
    cfg = PoolConfig(length=10.0, cam_pitch_deg=12.0, markers=(), line_width=0.0)
    rings = slalom_rings(cfg, count=2, spacing=2.5)
    assert len(rings) == 2
    assert rings[1].y - rings[0].y == pytest.approx(2.5, abs=0.01)
    res = run_ring_pass(cfg, rings=rings, max_time=35.0, seed=1)
    s = res.summary
    assert s["rings_passed"] == 2 and s["reason"] == "passed_all"
    assert len(s["crossings"]) == 2
    assert all(c["passed"] for c in s["crossings"])
    assert s["crossings"][0]["clearance"] > 0.03
    assert s["crossings"][1]["clearance"] > 0.15
    assert s["detected_frac"] > 0.85


def test_gui_smoke_pool_auto_ring():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--pool",
            "--auto-ring",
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
    # start pose is (0, -2.10); the robot swims forward towards the ring
    assert y > -2.02
    assert abs(x) < 0.3
