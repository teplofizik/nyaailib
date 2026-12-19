import numpy as np
import pytest

from nya.bench import ModelSession, rgb_to_yuv
from nya.color import (
    FRAME_SAT_THRESHOLD,
    ZONE_SAT_THRESHOLD,
    ColorEstimate,
    color_channels,
    color_zones_from_estimates,
    detect_frame_color,
    detect_zone_colors,
)
from nya.pool_sim import PoolConfig, PoolMarker, PoolSim
from nya.scenes import SceneObject, render_scene


def test_frame_color_neutral_and_saturated():
    gray = np.full((24, 36, 3), 128, dtype=np.uint8)
    est = detect_frame_color(gray)
    assert est.brightness == pytest.approx(128 / 255, abs=0.002)
    assert est.saturation < 0.02
    assert est.valid is False
    assert est.rgb == pytest.approx((1.0, 1.0, 1.0), abs=0.03)
    assert est.coverage == 0.0

    red = np.zeros((24, 36, 3), dtype=np.uint8)
    red[:] = (220, 40, 30)
    yuv = rgb_to_yuv(red, 36, 24)
    est = detect_frame_color(yuv)
    assert est.valid is True
    assert est.saturation > 0.6
    assert est.brightness == pytest.approx(0.36, abs=0.05)
    assert est.rgb[0] > 0.9 and est.rgb[1] < 0.35 and est.rgb[2] < 0.3
    assert est.coverage > 0.9
    assert est.rgb_u8[0] == 255
    scaled = est.scaled_rgb()
    assert scaled[0] <= est.brightness and scaled[0] > 0.2

    yellow = np.zeros((24, 36, 3), dtype=np.uint8)
    yellow[:] = (240, 200, 30)
    est_y = detect_frame_color(rgb_to_yuv(yellow, 36, 24))
    assert est_y.valid is True
    assert est_y.rgb[0] > 0.9 and est_y.rgb[1] > 0.7 and est_y.rgb[2] < 0.3
    assert est_y.brightness > est_y.scaled_rgb()[2]


def test_zone_color_detects_marker_in_attention_zone():
    bg = np.full((24, 36, 3), 140.0, dtype=np.float32)
    obj = SceneObject("circle", 4, 18.0, 12.0, 5.0, (240, 200, 30))
    frame, labels = render_scene(
        [obj], None, rng=None, background=bg, augment=False
    )
    assert labels.zone_interest[4] == 1.0
    frame_est = detect_frame_color(frame)
    zones = detect_zone_colors(frame)
    assert len(zones) == 9
    assert frame_est.valid is False  # sticker is only a small part of frame
    center = zones[4]
    assert center.valid is True
    assert center.saturation > 0.6
    assert center.rgb[0] > 0.9 and center.rgb[1] > 0.7 and center.rgb[2] < 0.3
    assert center.brightness > 0.6
    corner = zones[0]
    assert corner.valid is False
    assert corner.saturation < 0.05
    mat = color_zones_from_estimates(zones)
    assert mat.shape == (9, 3)
    assert mat[4, 0] > mat[4, 2]


def test_zone_color_on_pool_marker_shifts_hue_from_background():
    cfg = PoolConfig(
        markers=(PoolMarker("floor", 0.0, -1.0, "square", 0.7, (0.98, 0.88, 0.1)),),
        line_width=0.0,
    )
    sim = PoolSim(cfg, seed=1)
    sim.x, sim.y, sim.yaw_deg = 0.0, -2.2, 0.0
    sim.z = 0.58 * cfg.depth
    sim._clamp_robot()
    frame = rgb_to_yuv(sim.step(0.0), 36, 24)
    frame_est = detect_frame_color(frame)
    zones = detect_zone_colors(frame)
    assert frame_est.valid is False
    assert frame_est.saturation < FRAME_SAT_THRESHOLD
    fg = zones[7]
    bg = zones[4]
    assert fg.rgb[0] > bg.rgb[0] + 0.15  # yellow marker shifts toward red/green
    assert fg.rgb[2] < bg.rgb[2] - 0.15  # and away from blue water
    assert fg.saturation > ZONE_SAT_THRESHOLD


def test_color_channels_and_model_session_integration():
    frame = np.full((24, 36, 3), 128, dtype=np.uint8)
    ch = color_channels(frame)
    assert set(ch) >= {
        "vision.color.brightness", "vision.color.saturation",
        "vision.color.r", "vision.color.g", "vision.color.b",
        "vision.color.coverage", "vision.color.valid",
    }
    for i in range(9):
        assert f"vision.zone{i}.color.r" in ch
        assert f"vision.zone{i}.color.brightness" in ch
    assert ch["vision.color.valid"] == 0.0

    session = ModelSession()
    res = session.process(frame, reset=True, dt=0.1)
    assert isinstance(res.frame_color, ColorEstimate)
    assert res.zone_colors is not None and len(res.zone_colors) == 9
    assert res.frame_color.saturation < 0.02
    assert res.frame_color.brightness == pytest.approx(128 / 255, abs=0.01)

    with pytest.raises(ValueError):
        detect_frame_color(np.zeros((2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        detect_zone_colors(np.zeros((24, 36, 4), dtype=np.uint8))
