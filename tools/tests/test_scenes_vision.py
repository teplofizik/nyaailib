import math

import numpy as np
import pytest

from nya.scenes import (
    H,
    W,
    LineSpec,
    SceneObject,
    random_background,
    render_scene,
    rgb_to_yuv_u8,
    sample_random_scene,
)
from nya.vision import (
    INPUT_SHAPE,
    LINE_COLORS,
    OUTPUT_LINE_COLOR_START,
    OUTPUT_LINE_OFFSET,
    OUTPUT_LINE_PRESENT,
    OUTPUT_ZONES_START,
    VISION_OUTPUT_COUNT,
    ZONE_COUNT,
    VisionLabels,
    labels_to_targets,
    outputs_to_channels,
    outputs_to_values,
    predicted_line,
    psyche_inputs_from_vision,
)


def test_yuv_conversion_and_flat_scene():
    gray = np.full((H, W, 3), 128.0, dtype=np.float32)
    yuv = rgb_to_yuv_u8(gray)
    assert yuv.shape == (H, W, 3) and yuv.dtype == np.uint8
    assert np.all(np.abs(yuv.astype(int) - 128) <= 1)

    frame, labels = render_scene([], None, background=gray)
    assert frame.shape == INPUT_SHAPE and frame.dtype == np.uint8
    assert labels.line_present == 0.0
    assert labels.line_color == -1
    assert labels.line_offset == 0.0
    assert labels.zone_interest.tolist() == [0.0] * 9
    assert labels.zone_size.tolist() == [0.0] * 9


def test_line_labels_and_colour_in_frame():
    bg = np.full((H, W, 3), 120.0, dtype=np.float32)
    line = LineSpec(color_name="red", cx=18.0, slope=0.0, halfwidth=2.0)
    frame, labels = render_scene([], line, background=bg)
    assert labels.line_present == 1.0
    assert labels.line_color == LINE_COLORS.index("red")
    assert labels.line_offset == pytest.approx((18.0 - 17.5) / 17.5, abs=1e-6)
    # bottom rows contain the red line: V (Cr) high, U (Cb) low; top stays bg
    y_bot, u_bot, v_bot = frame[20, 18].astype(int)
    assert v_bot > 170 and u_bot < 120
    assert abs(int(frame[2, 18, 0]) - 120) <= 2
    assert abs(int(frame[2, 18, 1]) - 128) <= 2
    # no line above row 18
    assert abs(int(frame[16, 18, 0]) - 120) <= 2

    frame_left, lab_left = render_scene(
        [], LineSpec("black", cx=6.0, slope=0.0, halfwidth=1.5), background=bg
    )
    frame_right, lab_right = render_scene(
        [], LineSpec("black", cx=30.0, slope=0.0, halfwidth=1.5), background=bg
    )
    assert lab_left.line_offset < -0.5 and lab_right.line_offset > 0.5
    assert int(frame_left[20, 6, 0]) < 80  # dark line
    assert int(frame_right[20, 30, 0]) < 80
    assert (frame_left != frame_right).any()


def test_object_labels_and_coverage():
    bg = np.full((H, W, 3), 150.0, dtype=np.float32)
    circle = SceneObject("circle", zone=0, cx=6.0, cy=4.0, radius=3.0, color=(220, 40, 40))
    led = SceneObject("led", zone=4, cx=18.0, cy=12.0, radius=1.5, color=(255, 255, 255))
    square = SceneObject("square", zone=8, cx=30.0, cy=20.0, radius=2.0, color=(30, 60, 230))
    frame, labels = render_scene([circle, led, square], None, background=bg)
    for z in (0, 4, 8):
        assert labels.zone_interest[z] == 1.0
    for z in range(9):
        if z not in (0, 4, 8):
            assert labels.zone_interest[z] == 0.0
            assert labels.zone_size[z] == 0.0
    assert labels.zone_size[0] == pytest.approx(min(1.0, math.pi * 9.0 / 96.0), abs=0.03)
    assert labels.zone_size[4] == pytest.approx(min(1.0, 4.0 * math.pi * 1.5 ** 2 / 96.0), abs=1e-6)
    # square 4x4 px area / 96
    assert labels.zone_size[8] == pytest.approx(16.0 / 96.0, abs=0.03)
    # circle is visibly red (center high R in RGB terms -> Cr high)
    assert int(frame[4, 6, 2]) > 160
    # LED centre is bright in Y
    assert int(frame[12, 18, 0]) > 200
    # square centre is blue: U (Cb) high, V (Cr) low
    u_c, v_c = int(frame[20, 30, 1]), int(frame[20, 30, 2])
    assert u_c > 140 and v_c < 120

    # two objects in the same zone: interest 1, size = max coverage
    c2 = SceneObject("circle", zone=0, cx=6.0, cy=4.0, radius=1.0, color=(40, 220, 40))
    _, labels2 = render_scene([circle, c2], None, background=bg)
    assert labels2.zone_interest[0] == 1.0
    assert labels2.zone_size[0] == pytest.approx(labels.zone_size[0], abs=1e-6)

    with pytest.raises(ValueError):
        render_scene([SceneObject("triangle", 0, 5, 5, 2, (1, 2, 3))], None, background=bg)


def test_random_scenes_deterministic_and_valid():
    frames_a, labels_a = zip(*[sample_random_scene(np.random.default_rng(5 + i)) for i in range(4)])
    frames_b, labels_b = zip(*[sample_random_scene(np.random.default_rng(5 + i)) for i in range(4)])
    for fa, fb, la, lb in zip(frames_a, frames_b, labels_a, labels_b):
        assert np.array_equal(fa, fb)
        assert np.array_equal(la.zone_interest, lb.zone_interest)
        assert np.array_equal(la.zone_size, lb.zone_size)
        assert fa.shape == INPUT_SHAPE and fa.dtype == np.uint8

    rng = np.random.default_rng(42)
    seen_present = set()
    for _ in range(40):
        frame, lab = sample_random_scene(rng, augment=True)
        assert frame.shape == INPUT_SHAPE and frame.dtype == np.uint8
        assert lab.line_present in (0.0, 1.0)
        if lab.line_present:
            assert lab.line_color in range(len(LINE_COLORS))
            assert -1.0 <= lab.line_offset <= 1.0
            seen_present.add(True)
        else:
            assert lab.line_color == -1
        assert lab.zone_interest.shape == (ZONE_COUNT,)
        assert lab.zone_size.shape == (ZONE_COUNT,)
        assert np.all((lab.zone_interest == 0.0) | (lab.zone_interest == 1.0))
        assert np.all((lab.zone_size >= 0.0) & (lab.zone_size <= 1.0))
        assert np.all(lab.zone_size[lab.zone_interest == 0.0] == 0.0)
    assert seen_present


def test_scenes_support_other_model_resolutions():
    rng = np.random.default_rng(77)
    for _ in range(8):
        frame, lab = sample_random_scene(rng, augment=True, height=48, width=72)
        assert frame.shape == (48, 72, 3) and frame.dtype == np.uint8
        assert lab.zone_interest.shape == (9,) and lab.zone_size.shape == (9,)
        assert np.all((lab.zone_interest == 0.0) | (lab.zone_interest == 1.0))
        assert np.all((lab.zone_size >= 0.0) & (lab.zone_size <= 1.0))

    bg = np.full((48, 72, 3), 120.0, dtype=np.float32)
    line = LineSpec(color_name="red", cx=36.0, slope=0.0, halfwidth=4.0)
    obj = SceneObject("circle", zone=4, cx=36.0, cy=24.0, radius=6.0, color=(220, 40, 40))
    frame, lab = render_scene(
        [obj], line, background=bg, height=48, width=72
    )
    assert frame.shape == (48, 72, 3)
    assert lab.line_present == 1.0 and lab.line_color == LINE_COLORS.index("red")
    assert lab.line_offset == pytest.approx((36.0 - 35.5) / 35.5, abs=1e-6)
    assert lab.zone_interest[4] == 1.0
    assert lab.zone_interest.sum() == 1.0
    assert lab.zone_size[4] == pytest.approx(math.pi * 36.0 / (16.0 * 24.0), abs=0.05)
    # line occupies the bottom quarter of the 48-row frame
    assert int(frame[40, 36, 2]) > 160
    assert abs(int(frame[4, 36, 0]) - 120) <= 2


def test_labels_to_targets_and_decoding():
    labels = VisionLabels(
        line_present=1.0,
        line_offset=-0.5,
        line_color=2,  # red
        zone_interest=np.array([1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
        zone_size=np.array([0.25, 0, 0, 0, 0.75, 0, 0, 0, 0], dtype=np.float32),
    )
    t = labels_to_targets(labels)
    assert t.shape == (VISION_OUTPUT_COUNT,)
    assert t[OUTPUT_LINE_OFFSET] == pytest.approx(0.25)
    assert t[OUTPUT_LINE_PRESENT] == 1.0
    assert t[OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + 6].tolist() == [0, 0, 1, 0, 0, 0]
    assert t[OUTPUT_ZONES_START] == 1.0 and t[OUTPUT_ZONES_START + 1] == 0.25
    assert t[OUTPUT_ZONES_START + 8] == 1.0 and t[OUTPUT_ZONES_START + 9] == 0.75

    absent = VisionLabels(0.0, 0.0, -1, np.zeros(9, np.float32), np.zeros(9, np.float32))
    ta = labels_to_targets(absent)
    assert ta[OUTPUT_LINE_OFFSET] == 0.5 and ta[OUTPUT_LINE_PRESENT] == 0.0
    assert np.all(ta[OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + 6] == 0.0)

    # Decode a quantized u8 output
    out = np.zeros(VISION_OUTPUT_COUNT, dtype=np.uint8)
    out[OUTPUT_LINE_OFFSET] = 128  # -> 2*128/255 - 1 ~= 0.004
    out[OUTPUT_LINE_PRESENT] = 255
    out[OUTPUT_LINE_COLOR_START + 4] = 204  # blue score 0.8
    out[OUTPUT_ZONES_START + 2 * 4] = 255
    out[OUTPUT_ZONES_START + 2 * 4 + 1] = 64
    ch = outputs_to_channels(out)
    assert ch["line.present"] == pytest.approx(1.0)
    assert ch["line.offset"] == pytest.approx(2 * 128 / 255 - 1.0, abs=1e-6)
    assert ch["line.color.blue"] == pytest.approx(204 / 255, abs=1e-4)
    assert ch["zone4.interest"] == pytest.approx(1.0)
    assert ch["zone4.size"] == pytest.approx(64 / 255, abs=1e-4)
    assert ch["zone0.interest"] == 0.0
    present, offset, best = predicted_line(out)
    assert present is True and best == "blue"
    zones = psyche_inputs_from_vision(out)
    assert zones["vision.zone4.interest"] == pytest.approx(1.0)
    assert zones["vision.zone4.size"] == pytest.approx(64 / 255, abs=1e-4)
    assert len(zones) == 18

    vals = outputs_to_values(out)
    assert vals.shape == (VISION_OUTPUT_COUNT,)
    assert vals[OUTPUT_LINE_PRESENT] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        outputs_to_values(np.zeros(10, dtype=np.uint8))
