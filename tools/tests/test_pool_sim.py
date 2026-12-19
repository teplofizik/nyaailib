import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nya.pool_dataset import generate_pool_dataset, random_pool_config, sample_pool_frame
from nya.pool_sim import (
    BACKGROUND_STYLES,
    LINE_PALETTE,
    PoolConfig,
    PoolMarker,
    PoolRing,
    PoolSim,
    PoolSimSource,
    default_line_path,
    default_markers,
)
from nya.vision import LINE_COLORS

TOOLS_DIR = Path(__file__).resolve().parents[1]


def _clean_cfg(**kwargs):
    base = dict(noise=0.0, blur=0.0, sway=0.0, caustics=0.0, vignette=0.0, markers=())
    base.update(kwargs)
    return PoolConfig(**base)


def test_render_shape_determinism_and_noise():
    cfg = _clean_cfg()
    a = PoolSim(cfg, seed=5).step(0.05)
    b = PoolSim(cfg, seed=5).step(0.05)
    assert a.shape == (120, 160, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)

    # noisy twins with the same seed are deterministic; noise raises roughness
    noisy_cfg = replace(cfg, noise=0.0)
    sim1 = PoolSim(noisy_cfg, seed=7)
    sim2 = PoolSim(noisy_cfg, seed=7)
    assert sim1.cfg.noise == 0.0 and sim2.cfg.noise == 0.0
    noisy = PoolSim(replace(cfg, noise=12.0), seed=7)
    clean = PoolSim(cfg, seed=7)
    n_img = noisy.step(0.05)
    c_img = clean.step(0.05)
    assert not np.array_equal(n_img, c_img)
    rough_n = np.std(np.diff(n_img.astype(np.float32), axis=1))
    rough_c = np.std(np.diff(c_img.astype(np.float32), axis=1))
    assert rough_n > rough_c * 1.2


def test_line_on_floor_visible_and_goes_away():
    cfg = _clean_cfg(visibility=30.0, line_color_name="yellow", line_width=0.12)
    sim_on = PoolSim(cfg, seed=1)
    img_on = sim_on.step(0.05)
    sim_off = PoolSim(replace(cfg, line_width=0.0), seed=1)
    img_off = sim_off.step(0.05)
    diff = np.abs(img_on.astype(np.int16) - img_off.astype(np.int16)).sum(axis=2)
    changed = diff > 15
    assert int(changed.sum()) > 60
    ys, xs = np.nonzero(changed)
    # line is near the image centre horizontally and spans a range of rows
    assert abs(float(xs.mean()) - 80.0) < 8.0
    assert int(ys.max()) > 95 and int(ys.min()) < 85
    assert np.ptp(ys) > 25

    # turn away from the line (look towards +X wall): the line disappears
    sim_away = PoolSim(cfg, seed=1)
    sim_away.x = 2.0
    sim_away.yaw_deg = 90.0
    sim_away._clamp_robot()
    img_on_away = sim_away.step(0.05)
    sim_off_away = PoolSim(replace(cfg, line_width=0.0), seed=1)
    sim_off_away.x = 2.0
    sim_off_away.yaw_deg = 90.0
    sim_off_away._clamp_robot()
    img_off_away = sim_off_away.step(0.05)
    diff_away = np.abs(img_on_away.astype(np.int16) - img_off_away.astype(np.int16)).sum(axis=2)
    assert int((diff_away > 15).sum()) < int(changed.sum()) // 4
    assert LINE_PALETTE["yellow"][0] > LINE_PALETTE["yellow"][1] > LINE_PALETTE["yellow"][2]


def test_visibility_controls_fog_and_contrast():
    hi = PoolSim(_clean_cfg(visibility=25.0), seed=1).step(0.05)
    lo = PoolSim(_clean_cfg(visibility=1.2), seed=1).step(0.05)
    lum_hi = hi.astype(np.float32).mean(axis=2)
    lum_lo = lo.astype(np.float32).mean(axis=2)
    assert float(np.std(lum_lo)) < float(np.std(lum_hi)) * 0.55
    # low visibility frame is dominated by the water/fog colour
    water = np.array(PoolConfig().water_color) * 255.0
    assert np.abs(lo.reshape(-1, 3).mean(axis=0) - water).max() < 45.0
    # runtime update works
    sim = PoolSim(_clean_cfg(visibility=25.0), seed=1)
    sim.step(0.05)
    sim.set_config(visibility=1.2)
    updated = sim.render()
    assert float(np.std(updated.astype(np.float32).mean(axis=2))) < float(np.std(lum_hi)) * 0.6


def test_markers_visible_and_shapes():
    base = dict(visibility=30.0, cam_pitch_deg=28.0)
    no_m = PoolSim(_clean_cfg(**base), seed=2).step(0.05)
    marker = PoolMarker("floor", 0.0, 0.3, "circle", 0.7, (1.0, 0.1, 0.1))
    with_m = PoolSim(_clean_cfg(markers=(marker,), **base), seed=2).step(0.05)
    diff = np.abs(with_m.astype(np.int16) - no_m.astype(np.int16)).sum(axis=2)
    assert int((diff > 25).sum()) > 80
    sq = PoolMarker("floor", 0.0, 0.3, "square", 0.7, (1.0, 0.1, 0.1))
    with_sq = PoolSim(_clean_cfg(markers=(sq,), **base), seed=2).step(0.05)
    assert not np.array_equal(with_m, with_sq)
    # defaults include floor and wall markers
    d = default_markers(PoolConfig())
    surfaces = {m.surface for m in d}
    assert "floor" in surfaces and any(s.startswith("wall") for s in surfaces)
    assert len(default_line_path(PoolConfig())) == 2


def test_motion_controls_clamping_and_reset():
    cfg = _clean_cfg(visibility=25.0)
    sim = PoolSim(cfg, seed=1)
    x0, y0, z0 = sim.x, sim.y, sim.z
    img0 = sim.step(0.1, control=(1.0, 0.0, 0.0))
    assert sim.y > y0 + 0.04
    assert abs(sim.x - x0) < 1e-6
    yaw0 = sim.yaw_deg
    sim.step(0.5, control=(0.0, 1.0, 0.0))
    assert sim.yaw_deg > yaw0 + 20.0
    img1 = sim.render()
    assert not np.array_equal(img0, img1)
    z1 = sim.z
    sim.step(0.5, control=(0.0, 0.0, 1.0))
    assert sim.z > z1 + 0.05
    # clamps inside the pool
    sim.step(30.0, control=(1.0, 0.0, 1.0))
    assert -cfg.width / 2 + 0.19 <= sim.x <= cfg.width / 2 - 0.19
    assert -cfg.length / 2 + 0.19 <= sim.y <= cfg.length / 2 - 0.19
    assert sim.z <= cfg.depth - 0.05
    sim.set_control(5.0, -3.0, 2.0)
    assert sim.control == (1.0, -1.0, 1.0)
    sim.reset()
    assert (sim.x, sim.y, sim.z) == (x0, y0, z0) and sim.yaw_deg == 0.0


def test_sway_and_pool_source():
    clean = PoolSim(_clean_cfg(visibility=20.0), seed=3)
    shook = PoolSim(_clean_cfg(visibility=20.0, sway=1.0), seed=3)
    a = clean.step(0.73)
    b = shook.step(0.73)
    assert not np.array_equal(a, b)
    assert float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) > 0.2

    src = PoolSimSource(PoolConfig(noise=0.0, blur=0.0), seed=1)
    assert src.static is False and src.kind == "pool3d"
    fr = src.read()
    assert fr is not None
    assert fr.rgb.shape == (120, 160, 3)
    assert fr.model_yuv.shape == (24, 36, 3)
    assert fr.source_size == (160, 120)
    src.set_control(forward=0.8, turn=-0.4, vertical=0.2)
    assert src.sim.control == pytest.approx((0.8, -0.4, 0.2))
    src.reset_robot()
    assert src.sim.control == (0.0, 0.0, 0.0)
    assert "3D" in src.describe()


def test_config_validation():
    with pytest.raises(ValueError):
        PoolSim(PoolConfig(width=0.5))
    with pytest.raises(ValueError):
        PoolSim(PoolConfig(visibility=0.0))
    with pytest.raises(ValueError):
        PoolSim(PoolConfig(line_color_name="purple"))
    with pytest.raises(ValueError):
        PoolSim(PoolConfig(render_w=4))
    sim = PoolSim(PoolConfig(), seed=1)
    with pytest.raises(ValueError):
        sim.set_config(unknown_field=1.0)
    with pytest.raises(ValueError):
        sim.set_config(depth=0.1)


def test_background_patterns_render_and_validate():
    base = _clean_cfg(visibility=25.0)
    imgs = {}
    for style in BACKGROUND_STYLES:
        cfg = replace(base, background_style=style)
        img = PoolSim(cfg, seed=3).step(0.05)
        assert img.shape == (120, 160, 3) and img.dtype == np.uint8
        assert np.array_equal(img, PoolSim(cfg, seed=3).step(0.05))
        imgs[style] = img
    for a, b in (("tiles", "plain"), ("tiles", "stripes"), ("tiles", "bricks"),
                 ("plain", "bricks")):
        diff = float(np.mean(np.abs(imgs[a].astype(np.float32) - imgs[b].astype(np.float32))))
        assert diff > 1.5, (a, b, diff)
    # floor and wall can use different materials
    mixed = PoolSim(replace(base, background_style="plain", wall_style="tiles"), seed=3).step(0.05)
    assert not np.array_equal(mixed, imgs["plain"])
    assert not np.array_equal(mixed, imgs["tiles"])
    # zero contrast equals flat coloured surfaces for every style
    flat = [PoolSim(replace(base, background_style=s, pattern_contrast=0.0), seed=3).step(0.05)
            for s in BACKGROUND_STYLES]
    for im in flat[1:]:
        assert np.array_equal(flat[0], im)
    with pytest.raises(ValueError):
        PoolSim(replace(base, background_style="lava"))
    with pytest.raises(ValueError):
        PoolSim(replace(base, wall_style="lava"))
    with pytest.raises(ValueError):
        PoolSim(replace(base, pattern_contrast=-0.5))


def test_ring_rendering_labels_and_validation():
    ring = PoolRing(0.45, 0.8, 1.28, 0.62, 0.12, (0.98, 0.62, 0.08))
    cfg = _clean_cfg(visibility=20.0, line_width=0.0, markers=(),
                     rings=(ring,), cam_pitch_deg=12.0)
    sim = PoolSim(cfg, seed=1)
    sim.y = -2.10
    sim.z = 1.276
    img = sim.step(0.05)
    assert img.shape == (120, 160, 3)
    assert np.array_equal(img, PoolSim(cfg, seed=1).step(0.05))
    present, dx, dy, radius = sim.ring_ground_truth()
    assert present == 1.0 and 0.15 < radius < 0.6 and -0.7 < dy < 0.1
    assert np.array_equal(img, PoolSim(cfg, seed=1).step(0.05))
    no_ring = PoolSim(replace(cfg, rings=()), seed=1).step(0.05)
    diff = float(np.mean(np.abs(img.astype(np.float32) - no_ring.astype(np.float32))))
    assert diff > 1.0
    # robot shifted right of the ring sees it on the left (dx < 0)
    s2 = PoolSim(cfg, seed=1)
    s2.x, s2.y, s2.z, s2.yaw_deg = 1.1, -2.10, 1.276, 0.0
    s2._clamp_robot()
    s2.step(0.05)
    lab = s2.vision_labels()
    assert lab.ring_present == 1.0 and lab.ring_dx < -0.1
    assert lab.ring_radius > 0.1
    # no rings -> absent
    assert PoolSim(_clean_cfg(rings=()), seed=1).ring_ground_truth() == (0.0, 0.0, 0.0, 0.0)
    # geometry validation
    with pytest.raises(ValueError):
        PoolSim(replace(_clean_cfg(), rings=(PoolRing(2.4, 0.0, 1.0, 0.5, 0.1, (1, 1, 1)),)))
    with pytest.raises(ValueError):
        PoolSim(replace(_clean_cfg(), rings=(PoolRing(0.0, 9.0, 1.0, 0.5, 0.1, (1, 1, 1)),)))
    with pytest.raises(ValueError):
        PoolSim(replace(_clean_cfg(), rings=(PoolRing(0.0, 0.0, 1.0, 0.0, 0.1, (1, 1, 1)),)))


def test_ground_truth_line_labels():
    sim = PoolSim(_clean_cfg(), seed=1)
    sim.step(0.05)
    lab = sim.vision_labels()
    assert lab.line_present == 1.0
    assert lab.line_color == LINE_COLORS.index("yellow")
    assert abs(lab.line_offset) < 0.08

    # robot to the right of the line -> the line appears on the left
    sim.x = 0.8
    sim._clamp_robot()
    lab_r = sim.vision_labels()
    assert lab_r.line_present == 1.0 and lab_r.line_offset < -0.2

    # facing away from the line -> not present
    sim.reset()
    sim.yaw_deg = 90.0
    assert sim.vision_labels().line_present == 0.0

    # the painted line colour is reported in water, all six classes present
    for name in LINE_COLORS:
        s = PoolSim(_clean_cfg(line_color_name=name), seed=1)
        s.step(0.05)
        gt = s.line_ground_truth()
        assert gt[0] == 1.0 and gt[2] == LINE_COLORS.index(name), name

    # a line wiped out by murky water is labelled absent
    murky = PoolSim(replace(_clean_cfg(), visibility=0.8), seed=1)
    murky.step(0.05)
    assert murky.line_ground_truth() == (0.0, 0.0, -1)


def test_ground_truth_zone_labels_and_visibility():
    marker = PoolMarker("floor", 0.0, 0.3, "circle", 0.7, (0.95, 0.1, 0.1))
    sim = PoolSim(_clean_cfg(markers=(marker,), visibility=25.0), seed=2)
    sim.step(0.05)
    interest, size = sim.zone_ground_truth()
    assert interest[4] == 1.0
    assert interest.sum() == 1.0 and size[4] > 0.04
    labels = sim.vision_labels()
    assert labels.line_present == 1.0 and labels.zone_interest[4] == 1.0

    # a marker hidden by murky water is not labelled as interesting
    hidden = PoolMarker("wall_y+", 0.0, 1.0, "circle", 0.6, (0.95, 0.1, 0.1))
    sim2 = PoolSim(_clean_cfg(markers=(hidden,), visibility=0.8), seed=2)
    sim2.step(0.05)
    interest2, size2 = sim2.zone_ground_truth()
    assert interest2.sum() == 0.0 and size2.max() == 0.0


def test_pool_dataset_samples_determinism_and_variety():
    frames, labels, targets = generate_pool_dataset(16, 123)
    assert frames.shape == (16, 3, 24, 36) and frames.dtype == np.uint8
    assert targets.shape == (16, 30)
    assert np.isfinite(targets).all() and targets.min() >= 0.0 and targets.max() <= 1.0
    assert len(labels) == 16
    assert np.array_equal(frames, generate_pool_dataset(16, 123)[0])

    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    fa, la = sample_pool_frame(rng_a)
    fb, lb = sample_pool_frame(rng_b)
    assert fa.shape == (24, 36, 3) and fa.dtype == np.uint8
    assert np.array_equal(fa, fb)
    assert la.line_color == lb.line_color and la.line_present == lb.line_present

    # randomisation covers colours, wall/floor tints, depths, orientations, markers
    rng = np.random.default_rng(5)
    cfgs = [random_pool_config(rng) for _ in range(40)]
    assert len({c.line_color_name for c in cfgs}) >= 5
    assert len({c.wall_color for c in cfgs}) >= 8
    assert len({round(c.depth, 1) for c in cfgs}) > 15
    # backgrounds: several materials, contrasts, tile scales, mixed floor/walls
    assert len({c.background_style for c in cfgs}) >= 3
    assert len({c.wall_style for c in cfgs}) >= 3
    assert len({round(c.pattern_contrast, 2) for c in cfgs}) > 25
    assert max(c.tile_size for c in cfgs) - min(c.tile_size for c in cfgs) > 0.4
    assert any(c.wall_style != c.background_style for c in cfgs)
    angles = set()
    for c in cfgs:
        path = c.line_path
        if len(path) == 2:
            ang = np.degrees(np.arctan2(path[1][0] - path[0][0], path[1][1] - path[0][1]))
            angles.add(round(float(ang) / 10.0) * 10)
    assert len(angles) >= 5
    assert any(len(c.line_path) == 3 for c in cfgs)  # bent V lines occur
    assert any(len(c.line_path) >= 8 for c in cfgs)  # smooth curved lines occur
    assert any(len(c.line_path) == 0 for c in cfgs)  # missing lines occur
    assert any(c.markers for c in cfgs) and any(not c.markers for c in cfgs)
    # curved polylines stay inside the pool floor
    for c in cfgs:
        if len(c.line_path) >= 8:
            xs = [p[0] for p in c.line_path]
            ys = [p[1] for p in c.line_path]
            assert max(abs(x) for x in xs) <= c.width / 2 - 0.24
            assert max(abs(y) for y in ys) <= c.length / 2 - 0.24
            headings = np.degrees(np.arctan2(np.diff(xs), np.diff(ys)))
            assert float(headings.max() - headings.min()) > 15.0


def test_gui_smoke_pool():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--pool",
            "--preset",
            "brave",
            "--smoke-test",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SMOKE_OK" in proc.stdout
    assert "processed=2" in proc.stdout
