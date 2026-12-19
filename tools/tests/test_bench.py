import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import gen_m4_fixture
from nya.bench import (
    AFFECT_NAMES,
    CameraSource,
    ImageSource,
    ModelSession,
    UDP_CHUNK_SIZE,
    VideoFileSource,
    WiFiStreamSource,
    build_udp_datagram,
    build_wifi_packet,
    crop_geometry,
    load_image_rgb,
    parse_wifi_packets,
    rgb565_to_rgb565_array,
    rgb_to_yuv,
    rgb_to_yuv36x24,
    render_model_view,
    render_source_view,
    yuv36x24_to_rgb,
)
from nya.errors import ModelError
from nya.scenes import LineSpec, SceneObject, render_scene

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent


def test_preprocess_matches_firmware_reference():
    rng = np.random.default_rng(20261221)
    images = gen_m4_fixture._make_images(rng)
    for _name, img565 in images:
        # expand RGB565 exactly like firmware and convert RGB888 -> YUV 36x24
        px = img565.astype(np.uint32)
        r5 = (px >> 11) & 0x1F
        g6 = (px >> 5) & 0x3F
        b5 = px & 0x1F
        rgb = np.stack(
            [
                ((r5 << 3) | (r5 >> 2)).astype(np.uint8),
                ((g6 << 2) | (g6 >> 4)).astype(np.uint8),
                ((b5 << 3) | (b5 >> 2)).astype(np.uint8),
            ],
            axis=-1,
        )
        got = rgb_to_yuv36x24(rgb)
        exp = gen_m4_fixture.ref_rgb565_to_yuv36x24(img565)
        assert got.shape == (24, 36, 3) and got.dtype == np.uint8
        assert np.array_equal(got, exp), _name


def test_preprocess_crop_and_preview():
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[:] = (120, 120, 120)
    yuv = rgb_to_yuv36x24(rgb)
    assert yuv.shape == (24, 36, 3)
    assert np.all(np.abs(yuv[..., 0].astype(int) - 120) <= 2)
    assert np.all(np.abs(yuv[..., 1].astype(int) - 128) <= 2)
    assert np.all(np.abs(yuv[..., 2].astype(int) - 128) <= 2)
    assert crop_geometry(160, 120) == (0, 6, 160, 107)
    prev = yuv36x24_to_rgb(yuv)
    assert prev.shape == (24, 36, 3)
    assert np.all(np.abs(prev.astype(int) - 120) <= 3)
    with pytest.raises(ValueError):
        rgb_to_yuv36x24(np.zeros((10, 10), dtype=np.uint8))
    # RGBA input is accepted
    rgba = np.dstack([rgb[:24, :36], np.full((24, 36, 1), 255, dtype=np.uint8)])
    assert rgb_to_yuv36x24(rgba).shape == (24, 36, 3)

    # generic model resolution (e.g. 72x48 for Raspberry Pi): 3:2 crop and
    # normalised content; the 36x24 wrapper stays bit-identical
    rng = np.random.default_rng(20261222)
    src = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    assert np.array_equal(rgb_to_yuv(src, 36, 24), rgb_to_yuv36x24(src))
    yuv72 = rgb_to_yuv(src, 72, 48)
    assert yuv72.shape == (48, 72, 3) and yuv72.dtype == np.uint8
    ref = rgb_to_yuv(src[6:113], 36, 24)
    # doubled grid box-averages source; brightness/chroma stays in the same range
    lo = int(yuv72[..., 0].min())
    hi = int(yuv72[..., 0].max())
    assert lo <= int(ref[..., 0].mean()) <= hi


def test_wifi_packet_build_parse_and_resync():
    rng = np.random.default_rng(7)
    w, h = 8, 6
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    # encode RGB into RGB565 bytes
    r5 = rgb[..., 0] >> 3
    g6 = rgb[..., 1] >> 2
    b5 = rgb[..., 2] >> 3
    px = ((r5.astype(np.uint16) << 11) | (g6.astype(np.uint16) << 5) | b5).astype(">u2")
    frame_bytes = px.tobytes()
    vision = np.arange(30, dtype=np.uint8) * 3
    pkt = build_wifi_packet(
        frame_bytes,
        w,
        h,
        vision,
        seq=42,
        t_ms=1234,
        affects={"fear": 0.25, "interest": 0.75},
        cap_ms=1.5,
        vis_ms=2.5,
        psy_ms=0.5,
    )
    buf = bytearray(b"boot log text\r\n" + pkt[:40])
    assert parse_wifi_packets(buf) == []
    buf.extend(pkt[40:] + b"tail")
    out = parse_wifi_packets(buf)
    assert len(out) == 1
    p = out[0]
    assert p["seq"] == 42 and p["t_ms"] == 1234
    assert p["timings"] == {"cap_ms": 1.5, "vis_ms": 2.5, "psy_ms": 0.5}
    assert p["affects"]["fear"] == pytest.approx(0.25)
    assert p["affects"]["interest"] == pytest.approx(0.75)
    assert np.array_equal(p["vision_q"], vision)
    assert p["rgb"].shape == (h, w, 3)
    assert np.array_equal(p["rgb"], rgb565_to_rgb565_array(frame_bytes, w, h))

    # corrupted checksum is rejected and following packet still found
    bad = bytearray(pkt)
    bad[70] ^= 0xFF
    buf = bytearray(bad + pkt)
    out2 = parse_wifi_packets(buf)
    assert len(out2) == 1 and out2[0]["seq"] == 42


def test_udp_chunk_reassembly():
    w, h = 60, 40  # 4800-byte RGB565 frame -> several UDP chunks
    rgb = np.full((h, w, 3), 200, dtype=np.uint8)
    rgb[0, 0] = (255, 0, 0)
    rgb565 = rgb.copy()
    px = (
        ((rgb565[..., 0].astype(np.uint16) >> 3) << 11)
        | ((rgb565[..., 1].astype(np.uint16) >> 2) << 5)
        | (rgb565[..., 2].astype(np.uint16) >> 3)
    ).astype(">u2")
    vision = (np.arange(30) + 1).astype(np.uint8)
    pkt = build_wifi_packet(px.tobytes(), w, h, vision, seq=5, t_ms=99)

    src = WiFiStreamSource("127.0.0.1", 1)
    try:
        chunks = [pkt[i:i + UDP_CHUNK_SIZE] for i in range(0, len(pkt), UDP_CHUNK_SIZE)]
        n = len(chunks)
        datagrams = [build_udp_datagram(5, i, n, c) for i, c in enumerate(chunks)]
        # feed out of order
        assert src.feed_bytes(datagrams[2]) == []
        assert src.feed_bytes(datagrams[0]) == []
        assert src.feed_bytes(datagrams[0]) == []  # duplicate chunk
        done = []
        for d in datagrams[1:]:
            done.extend(src.feed_bytes(d))
        if not done:
            done = src._queue
        assert len(done) == 1
        p = done[0]
        assert p["seq"] == 5 and p["t_ms"] == 99
        assert np.array_equal(p["vision_q"], vision)
        assert p["rgb"].shape == (h, w, 3)

        # incomplete frame is ignored; next frame still assembles
        src.feed_bytes(datagrams[0])
        frame = src.read()
        assert frame is not None
        assert frame.device["seq"] == 5
        assert frame.model_yuv.shape == (24, 36, 3)
        assert frame.rgb.shape == (h, w, 3)

        # invalid datagram ignored
        assert src.feed_bytes(b"garbage") == []
        assert src.feed_bytes(b"NYU1" + b"\x00" * 4) == []
    finally:
        src.close()


def _scene_with_center_circle(radius: float = 5.0):
    bg = np.full((24, 36, 3), 120.0, dtype=np.float32)
    obj = SceneObject("circle", 4, 18.0, 12.0, radius, (220.0, 45.0, 45.0))
    return render_scene([obj], None, rng=None, background=bg, augment=False)


def test_model_session_processing_presets_and_traits():
    session = ModelSession()
    assert session.preset == "neutral"
    assert set(session.traits) == {"bravery", "curiosity", "pain_tolerance", "sensitivity"}
    frame, labels = _scene_with_center_circle(5.0)
    assert frame.shape == (24, 36, 3)
    res = session.process(frame, reset=True, dt=0.1)
    assert res.vision_q.shape == (30,) and res.vision_q.dtype == np.uint8
    assert set(res.affects) == set(AFFECT_NAMES)
    for v in res.affects.values():
        assert 0.0 <= v <= 1.0
    assert res.zone_interest.shape == (9,)
    assert res.zone_size.shape == (9,)
    assert res.zone_interest[4] > 0.6  # centre sticker should be noticed
    assert res.model_ms > 0.0
    assert res.preset == "neutral"
    ch = None
    # SET/decoding of line values
    assert 0.0 <= res.line_present <= 1.0
    assert -1.0 <= res.line_offset <= 1.0
    assert res.line_color in ("black", "white", "red", "green", "blue", "yellow")
    ch = res.line_color_scores
    assert len(ch) == 6

    session.apply_preset("brave")
    assert session.preset == "brave"
    assert session.traits["bravery"] == pytest.approx(0.9)
    session.set_trait("bravery", 0.1)
    assert session.preset == "custom"
    assert session.traits["bravery"] == pytest.approx(0.1)
    session.set_trait("bravery", 5.0)
    assert session.traits["bravery"] == 1.0
    session.set_trait("bravery", -2.0)
    assert session.traits["bravery"] == 0.0
    with pytest.raises(ModelError):
        session.set_trait("nope", 0.5)
    with pytest.raises(ModelError):
        session.apply_preset("nope")
    with pytest.raises(ModelError):
        session.process(np.zeros((10, 10, 3), dtype=np.uint8))


def test_model_session_looming_dynamics_and_character():
    bg = np.full((24, 36, 3), 120.0, dtype=np.float32)

    def render_loom(radius):
        obj = SceneObject("circle", 4, 18.0, 12.0, radius, (220.0, 45.0, 45.0))
        return render_scene([obj], None, rng=None, background=bg, augment=False)[0]

    radii = np.linspace(2.0, 7.0, 18)
    results = {}
    for preset in ("neutral", "brave", "coward"):
        sess = ModelSession()
        sess.apply_preset(preset)
        seq = []
        for i, r in enumerate(radii):
            res = sess.process(render_loom(float(r)), dt=0.1, reset=(i == 0))
            seq.append(res)
        results[preset] = seq

    for preset, seq in results.items():
        fear = [r.affects["fear"] for r in seq]
        assert max(fear) > fear[0] + 0.05, preset
        assert all(0.0 <= v <= 1.0 for v in fear)
    assert results["brave"][-1].affects["fear"] <= results["neutral"][-1].affects["fear"]
    assert results["coward"][-1].affects["fear"] >= results["neutral"][-1].affects["fear"]


def test_overlay_renderers():
    session = ModelSession()
    frame_yuv, _ = _scene_with_center_circle(4.0)
    res = session.process(frame_yuv, reset=True)
    model_img = render_model_view(frame_yuv, res, scale=10)
    assert model_img.shape == (240, 360, 3) and model_img.dtype == np.uint8
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[:] = 100
    src_img = render_source_view(rgb, res)
    assert src_img.shape == rgb.shape and src_img.dtype == np.uint8
    # crop grid/line drawing should change the source image
    assert not np.array_equal(src_img, rgb)


def test_image_and_video_sources(tmp_path):
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:] = (120, 60, 200)
    img[60:100, 40:110] = (240, 200, 40)
    path = tmp_path / "test_scene.png"
    cv2.imwrite(str(path), img[:, :, ::-1])
    loaded = load_image_rgb(path)
    assert np.array_equal(loaded, img)

    src = ImageSource(path)
    fr = src.read()
    assert src.static is True
    assert fr is not None
    assert fr.rgb.shape == (120, 160, 3)
    assert fr.model_yuv.shape == (24, 36, 3)
    assert fr.source_size == (160, 120)
    assert "test_scene.png" in src.describe()
    src.close()

    with pytest.raises(ValueError):
        ImageSource(tmp_path / "missing.png")

    # simple video file (skip if the local OpenCV build cannot write MJPG)
    vpath = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if writer.isOpened():
        for i in range(5):
            frame = np.full((48, 64, 3), 40 + i * 30, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        vsrc = VideoFileSource(vpath, loop=True)
        got = []
        for _ in range(7):
            f = vsrc.read()
            assert f is not None
            assert f.rgb.shape == (48, 64, 3)
            assert f.model_yuv.shape == (24, 36, 3)
            got.append(int(f.rgb[0, 0, 0]))
        assert got[5] == got[0]  # loops back
        vsrc.close()
    else:
        writer.release()


def test_gui_smoke_image(tmp_path):
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:] = (110, 110, 110)
    img[50:100, 50:110] = (220, 50, 50)
    path = tmp_path / "gui_scene.png"
    cv2.imwrite(str(path), img[:, :, ::-1])
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "nya_bench.py"),
            "--image",
            str(path),
            "--preset",
            "curious",
            "--smoke-test",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SMOKE_OK" in proc.stdout
    assert "preset=curious" in proc.stdout
