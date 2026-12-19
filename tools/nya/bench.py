"""Test-bench core (no GUI): frame preprocessing, model session, sources, ESP32 stream.

Used by tools/nya_bench.py (PyQt6 UI) and by tests.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import compiler as _compiler  # noqa: F401  (keeps import side effects local)
from .color import ColorEstimate, color_channels, detect_frame_color, detect_zone_colors
from .compiler import CompiledModel, compile_model
from .errors import ModelError
from .graph_model import compile_graph, load_graph_model
from .model_io import load_model_spec
from .psyche import CompiledPsyche, compile_psyche
from .quant import dequantize, quantize
from .sensor_teacher import (
    SENSOR_INPUT_COUNT,
    SENSOR_OUTPUT_COUNT,
    SENSOR_OUTPUTS,
    SENSOR_SLOT_COUNT,
    normalize_temperature,
    pack_inputs,
)
from .vision import (
    LINE_COLORS,
    OUTPUT_LINE_COLOR_START,
    OUTPUT_LINE_OFFSET,
    OUTPUT_RING_DX,
    OUTPUT_RING_DY,
    OUTPUT_RING_PRESENT,
    OUTPUT_RING_RADIUS,
    OUTPUT_ZONES_START,
    VISION_OUTPUT_COUNT,
    ZONE_COUNT,
    outputs_to_values,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VISION_SPEC = REPO_ROOT / "models" / "vision" / "vision_36x24_spec.npz"
DEFAULT_SENSOR_SPEC = REPO_ROOT / "models" / "sensor" / "sensor_affect_spec.npz"

IMG_W = 36
IMG_H = 24
IMG_C = 3

AFFECT_NAMES = ("fear", "pain", "comfort", "energy", "boredom", "interest")
TRAIT_NAMES = ("bravery", "curiosity", "pain_tolerance", "sensitivity")
LINE_COLOR_RGB = {
    "black": (30, 30, 30),
    "white": (240, 240, 240),
    "red": (220, 50, 50),
    "green": (50, 200, 80),
    "blue": (60, 110, 240),
    "yellow": (235, 210, 50),
}


# ---------------------------------------------------------------------------
# Frame preprocessing (matches platform/esp32cam/src/nya_image.c)
# ---------------------------------------------------------------------------
def rgb_to_yuv(rgb: np.ndarray, width: int = IMG_W,
               height: int = IMG_H) -> np.ndarray:
    """RGB u8 [H,W,3|4] -> width x height Y,Cb,Cr u8 (3:2 centre crop).

    Box-averages with the same integer rectangle mapping the ESP32 firmware
    uses for 36x24 and converts with integer BT.601.  The crop is always 3:2
    (the input aspect), so normalised labels are resolution independent.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("expected RGB/RGBA image [H, W, 3|4]")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w, _ = arr.shape
    if h < 1 or w < 1:
        raise ValueError("empty image")
    if width < 1 or height < 1:
        raise ValueError("model size must be positive")

    crop_w = w
    crop_h = min(h, max(1, (w * height + width // 2) // width))
    crop_y0 = (h - crop_h) // 2

    dy = np.arange(height, dtype=np.int64)
    dx = np.arange(width, dtype=np.int64)
    sy0 = crop_y0 + (dy * crop_h) // height
    sy1 = crop_y0 + ((dy + 1) * crop_h) // height
    sy1 = np.maximum(sy1, sy0 + 1)
    np.minimum(sy1, h, out=sy1)
    sx0 = (dx * crop_w) // width
    sx1 = ((dx + 1) * crop_w) // width
    sx1 = np.maximum(sx1, sx0 + 1)
    np.minimum(sx1, w, out=sx1)

    # integral image for fast exact box sums
    ii = np.zeros((h + 1, w + 1, 3), dtype=np.int64)
    ii[1:, 1:, :] = np.cumsum(np.cumsum(arr.astype(np.int64), axis=0), axis=1)
    rows0 = ii[sy0]
    rows1 = ii[sy1]
    sums = (
        rows1[:, sx1, :]
        - rows0[:, sx1, :]
        - rows1[:, sx0, :]
        + rows0[:, sx0, :]
    )
    counts = ((sy1 - sy0)[:, None] * (sx1 - sx0)[None, :]).astype(np.int64)
    avg = (sums + (counts // 2)[..., None]) // counts[..., None]
    r = avg[..., 0]
    g = avg[..., 1]
    b = avg[..., 2]
    y = (77 * r + 150 * g + 29 * b + 128) // 256
    u = (-43 * r - 85 * g + 128 * b + 32768) // 256
    v = (128 * r - 107 * g - 21 * b + 32768) // 256
    out = np.stack([y, u, v], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def rgb_to_yuv36x24(rgb: np.ndarray) -> np.ndarray:
    """RGB u8 [H,W,3|4] -> 36x24 Y,Cb,Cr u8 (ESP32-CAM model input)."""
    return rgb_to_yuv(rgb, IMG_W, IMG_H)


def yuv36x24_to_rgb(yuv: np.ndarray) -> np.ndarray:
    """Inverse of the full-range BT.601 conversion for display previews."""
    arr = np.asarray(yuv, dtype=np.float32)
    y = arr[..., 0]
    u = arr[..., 1] - 128.0
    v = arr[..., 2] - 128.0
    r = y + 1.402 * v
    g = y - 0.344136 * u - 0.714136 * v
    b = y + 1.772 * u
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def crop_geometry(src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """(x0, y0, crop_w, crop_h) selected by rgb_to_yuv36x24 for a source frame."""
    crop_h = min(src_h, max(1, (src_w * IMG_H + IMG_W // 2) // IMG_W))
    return 0, (src_h - crop_h) // 2, src_w, crop_h


# ---------------------------------------------------------------------------
# ESP32 Wi-Fi stream protocol (matches platform/esp32cam/src/main.c)
# ---------------------------------------------------------------------------
WIFI_MAGIC = b"NYW1"
WIFI_HEADER_SIZE = 64
WIFI_FORMAT_RGB565 = 0
UDP_MAGIC = b"NYU1"
UDP_HEADER_SIZE = 16
UDP_PROBE = b"NYA?"
UDP_CHUNK_SIZE = 1400


def build_udp_datagram(frame_id: int, chunk_idx: int, chunk_count: int,
                       payload: bytes, reserved: int = 0) -> bytes:
    """Builds one UDP chunk datagram (protocol tests; firmware mirrors it)."""
    header = struct.pack("<4sIHHHH", UDP_MAGIC, int(frame_id) & 0xFFFFFFFF,
                         int(chunk_idx), int(chunk_count), len(payload), int(reserved))
    assert len(header) == UDP_HEADER_SIZE
    return header + bytes(payload)


def rgb565_to_rgb565_array(frame_bytes: bytes, w: int, h: int) -> np.ndarray:
    """Raw MSB-first RGB565 bytes (esp32-camera) -> RGB u8 [h, w, 3]."""
    px = np.frombuffer(frame_bytes, dtype=">u2").reshape(h, w).astype(np.uint32)
    r5 = (px >> 11) & 0x1F
    g6 = (px >> 5) & 0x3F
    b5 = px & 0x1F
    r = ((r5 << 3) | (r5 >> 2)).astype(np.uint8)
    g = ((g6 << 2) | (g6 >> 4)).astype(np.uint8)
    b = ((b5 << 3) | (b5 >> 2)).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def build_wifi_packet(
    rgb565_bytes: bytes,
    width: int,
    height: int,
    vision_q: np.ndarray,
    *,
    seq: int = 0,
    t_ms: int = 0,
    affects: dict | tuple | None = None,
    cap_ms: float = 0.0,
    vis_ms: float = 0.0,
    psy_ms: float = 0.0,
) -> bytes:
    """Builds a Wi-Fi stream packet (protocol tests; firmware mirrors it)."""
    frame = bytes(rgb565_bytes)
    if len(frame) != int(width) * int(height) * 2:
        raise ValueError("RGB565 payload size mismatch")
    vis = np.ascontiguousarray(vision_q, dtype=np.uint8).reshape(-1)
    payload = frame + vis.tobytes()
    if affects is None:
        aff = (0.0,) * 6
    elif isinstance(affects, dict):
        aff = tuple(float(affects.get(k, 0.0)) for k in AFFECT_NAMES)
    else:
        aff = tuple(float(v) for v in affects)
    checksum = sum(payload) & 0xFFFF
    header = struct.pack(
        "<4sHHHHII6f3fHHI",
        WIFI_MAGIC,
        int(width),
        int(height),
        WIFI_FORMAT_RGB565,
        len(vis),
        int(seq) & 0xFFFFFFFF,
        int(t_ms) & 0xFFFFFFFF,
        *aff,
        float(cap_ms),
        float(vis_ms),
        float(psy_ms),
        checksum,
        0,
        0,
    )
    assert len(header) == WIFI_HEADER_SIZE
    return header + payload


def parse_wifi_packets(buffer: bytearray) -> list[dict]:
    """Extracts complete NYW1 packets from a TCP/UART byte buffer (mutates it)."""
    out: list[dict] = []
    while True:
        idx = buffer.find(WIFI_MAGIC)
        if idx < 0:
            if len(buffer) > 3:
                del buffer[:-3]
            break
        if idx > 0:
            del buffer[:idx]
        if len(buffer) < WIFI_HEADER_SIZE:
            break
        w, h, fmt, vlen = struct.unpack_from("<HHHH", buffer, 4)
        if not (1 <= w <= 1024 and 1 <= h <= 1024 and fmt == WIFI_FORMAT_RGB565 and vlen <= 256):
            del buffer[:4]
            continue
        frame_len = w * h * 2
        total = WIFI_HEADER_SIZE + frame_len + vlen
        if len(buffer) < total:
            break
        payload = bytes(buffer[WIFI_HEADER_SIZE:total])
        checksum = struct.unpack_from("<H", buffer, 56)[0]
        if (sum(payload) & 0xFFFF) != checksum:
            del buffer[:4]
            continue
        seq, t_ms = struct.unpack_from("<II", buffer, 12)
        aff_vals = struct.unpack_from("<6f", buffer, 20)
        cap_ms, vis_ms, psy_ms = struct.unpack_from("<3f", buffer, 44)
        rgb = rgb565_to_rgb565_array(payload[:frame_len], w, h)
        vision = np.frombuffer(payload[frame_len:], dtype=np.uint8).copy()
        out.append(
            {
                "seq": int(seq),
                "t_ms": int(t_ms),
                "affects": {k: float(v) for k, v in zip(AFFECT_NAMES, aff_vals)},
                "timings": {
                    "cap_ms": float(cap_ms),
                    "vis_ms": float(vis_ms),
                    "psy_ms": float(psy_ms),
                },
                "rgb": rgb,
                "vision_q": vision,
            }
        )
        del buffer[:total]
    return out


# ---------------------------------------------------------------------------
# Model session: vision -> zones -> default psyche with live traits
# ---------------------------------------------------------------------------
@dataclass
class BenchResult:
    vision_q: np.ndarray
    line_present: float
    line_offset: float
    line_color: str
    line_color_scores: dict[str, float]
    zone_interest: np.ndarray
    zone_size: np.ndarray
    affects: dict[str, float]
    traits: dict[str, float]
    preset: str
    model_ms: float = 0.0
    ring_present: float = 0.0
    ring_dx: float = 0.0
    ring_dy: float = 0.0
    ring_radius: float = 0.0
    frame_color: ColorEstimate | None = None
    zone_colors: list[ColorEstimate] | None = None


class ModelSession:
    """Runs vision + sensor + psyche on 36x24 YUV frames (host CPU)."""

    def __init__(
        self,
        vision_model: CompiledModel | None = None,
        sensor_model: CompiledModel | None = None,
        psyche: CompiledPsyche | None = None,
    ) -> None:
        if vision_model is None:
            vision_model = compile_graph(load_graph_model(DEFAULT_VISION_SPEC))
        if sensor_model is None:
            sensor_model = compile_model(load_model_spec(DEFAULT_SENSOR_SPEC))
        if psyche is None:
            from default_psyche import compile_default_psyche  # local import: tools dir

            psyche = compile_default_psyche()
        self.vision_model = vision_model
        self.sensor_model = sensor_model
        self.psyche = psyche
        in_shape = getattr(vision_model, "input_shape", None)
        if in_shape is None or len(in_shape) != 3 or int(in_shape[2]) != IMG_C:
            raise ModelError(f"vision model input must be [H, W, {IMG_C}]")
        self.img_h = int(in_shape[0])
        self.img_w = int(in_shape[1])
        self.state, self.channels = psyche.init_arrays()
        self.traits: dict[str, float] = {}
        self.preset: str = "neutral"
        self._sensor_in = self._make_sensor_input()
        self._sensor_out = self._run_sensor(self._sensor_in)
        self._aff_ch = {n: psyche.channel_id(n) for n in AFFECT_NAMES}

        # comfortable robot sensors: battery 1.0, 22 C, upright, still, all present
        self.apply_preset("neutral")
        self.reset()

    # -- sensors ------------------------------------------------------------
    def _make_sensor_input(self) -> np.ndarray:
        values = np.zeros((1, SENSOR_SLOT_COUNT), dtype=np.float64)
        values[0, 0] = 1.0
        values[0, 1] = float(normalize_temperature(22.0))
        mask = np.ones((1, SENSOR_SLOT_COUNT), dtype=bool)
        packed = pack_inputs(values, mask, zero_missing=True)
        return quantize(packed, self.sensor_model.input_q)[0]

    def _run_sensor(self, sensor_input_u8: np.ndarray) -> np.ndarray:
        q = self.sensor_model.simulate(sensor_input_u8)
        return dequantize(q, self.sensor_model.output_q).astype(np.float32).reshape(-1)

    # -- traits / presets ---------------------------------------------------
    def _write_traits(self) -> None:
        for i, tr in enumerate(self.psyche.traits):
            self.channels[tr.channel] = np.float32(self.traits[tr.name])

    def reset(self) -> None:
        self.state[:] = 0.0
        self.channels[:] = 0.0
        self._write_traits()

    def apply_preset(self, name: str) -> None:
        if name not in self.psyche.presets:
            raise ModelError(f"unknown preset {name!r}")
        vals = self.psyche.presets[name]
        self.traits = {
            tr.name: float(vals[i]) for i, tr in enumerate(self.psyche.traits)
        }
        self.preset = name
        self._write_traits()

    def set_trait(self, name: str, value: float) -> None:
        if name not in self.traits:
            raise ModelError(f"unknown trait {name!r}")
        v = float(min(max(float(value), 0.0), 1.0))
        self.traits[name] = v
        tr = next(t for t in self.psyche.traits if t.name == name)
        self.channels[tr.channel] = np.float32(v)
        self.preset = "custom"

    # -- inference ----------------------------------------------------------
    def to_model_yuv(self, rgb: np.ndarray) -> np.ndarray:
        """RGB frame -> this model's YUV input resolution."""
        return rgb_to_yuv(rgb, self.img_w, self.img_h)

    def process(
        self,
        model_yuv: np.ndarray,
        *,
        dt: float = 0.1,
        reset: bool = False,
        return_line_channels: bool = False,
    ) -> BenchResult:
        arr = np.asarray(model_yuv)
        if arr.shape != (self.img_h, self.img_w, IMG_C):
            raise ModelError(
                f"model input must be [{self.img_h}, {self.img_w}, {IMG_C}], got {arr.shape}"
            )
        if reset:
            self.reset()

        t0 = time.perf_counter()
        vout = self.vision_model.simulate(arr.astype(np.uint8, copy=False))
        model_ms = (time.perf_counter() - t0) * 1000.0
        real = vout.astype(np.float32) / np.float32(255.0)

        p = self.psyche
        for i, name in enumerate(SENSOR_OUTPUTS):
            self.channels[p.channel_id(f"sensor.{name}")] = np.float32(
                self._sensor_out[i]
            )
        self.channels[p.channel_id("raw.tilt")] = 0.0
        self.channels[p.channel_id("raw.freefall")] = 0.0
        zone_interest = np.empty(ZONE_COUNT, dtype=np.float32)
        zone_size = np.empty(ZONE_COUNT, dtype=np.float32)
        for i in range(ZONE_COUNT):
            zi = float(real[OUTPUT_ZONES_START + 2 * i])
            zs = float(real[OUTPUT_ZONES_START + 2 * i + 1])
            zone_interest[i] = zi
            zone_size[i] = zs
            self.channels[p.channel_id(f"vision.zone{i}.interest")] = np.float32(zi)
            self.channels[p.channel_id(f"vision.zone{i}.size")] = np.float32(zs)

        p.step(self.state, self.channels, float(dt))
        affects = {name: float(self.channels[cid]) for name, cid in self._aff_ch.items()}
        frame_color = detect_frame_color(arr)
        zone_colors = detect_zone_colors(arr)
        for name, val in color_channels(arr).items():
            if name in p.inputs:
                self.channels[p.channel_id(name)] = np.float32(val)
        color_scores = {
            name: float(real[OUTPUT_LINE_COLOR_START + j])
            for j, name in enumerate(LINE_COLORS)
        }
        best_color = max(color_scores, key=color_scores.get)
        ring_present = float(real[OUTPUT_RING_PRESENT])
        ring_dx = float(2.0 * real[OUTPUT_RING_DX] - 1.0)
        ring_dy = float(2.0 * real[OUTPUT_RING_DY] - 1.0)
        ring_radius = float(real[OUTPUT_RING_RADIUS])
        return BenchResult(
            vision_q=vout,
            line_present=float(real[1]),
            line_offset=float(2.0 * real[0] - 1.0),
            line_color=best_color,
            line_color_scores=color_scores,
            zone_interest=zone_interest,
            zone_size=zone_size,
            affects=affects,
            traits=dict(self.traits),
            preset=self.preset,
            model_ms=model_ms,
            ring_present=ring_present,
            ring_dx=ring_dx,
            ring_dy=ring_dy,
            ring_radius=ring_radius,
            frame_color=frame_color,
            zone_colors=zone_colors,
        )


# ---------------------------------------------------------------------------
# Frame sources
# ---------------------------------------------------------------------------
@dataclass
class SourceFrame:
    model_yuv: np.ndarray
    rgb: np.ndarray | None = None
    source_size: tuple[int, int] | None = None
    device: dict | None = None


def load_image_rgb(path: str | Path) -> np.ndarray:
    import cv2

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"cannot read image {path!r}: {exc}") from None
    if data.size == 0:
        raise ValueError(f"cannot read image {path!r}: empty file")
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image {path!r}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class FrameSource:
    kind = "source"
    static = False

    def read(self) -> SourceFrame | None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return self.kind

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ImageSource(FrameSource):
    kind = "image"
    static = True

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._rgb = load_image_rgb(path)
        self._frame = SourceFrame(
            model_yuv=rgb_to_yuv36x24(self._rgb),
            rgb=self._rgb,
            source_size=(self._rgb.shape[1], self._rgb.shape[0]),
        )

    def read(self) -> SourceFrame | None:
        return self._frame

    def describe(self) -> str:
        h, w = self._rgb.shape[:2]
        return f"{Path(self.path).name} ({w}x{h})"


class _CvSource(FrameSource):
    def __init__(self) -> None:
        self._cap = None

    def _open(self, spec, api=None) -> None:
        import cv2

        if api is None:
            self._cap = cv2.VideoCapture(spec)
        else:
            self._cap = cv2.VideoCapture(spec, api)
        if self._cap is None or not self._cap.isOpened():
            raise ValueError(f"cannot open video source {spec!r}")

    def _grab_rgb(self) -> np.ndarray | None:
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        return bgr[:, :, ::-1].copy()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class VideoFileSource(_CvSource):
    kind = "video"

    def __init__(self, path: str | Path, loop: bool = True) -> None:
        super().__init__()
        self.path = str(path)
        self.loop = loop
        self._open(str(path))
        fps = self._cap.get(5)  # CAP_PROP_FPS
        self.fps_hint = float(fps) if fps and fps > 0 else 25.0

    def read(self) -> SourceFrame | None:
        rgb = self._grab_rgb()
        if rgb is None and self.loop:
            self._cap.set(1, 0)  # CAP_PROP_POS_FRAMES
            rgb = self._grab_rgb()
        if rgb is None:
            return None
        return SourceFrame(
            model_yuv=rgb_to_yuv36x24(rgb),
            rgb=rgb,
            source_size=(rgb.shape[1], rgb.shape[0]),
        )

    def describe(self) -> str:
        return f"{Path(self.path).name} ({self.fps_hint:.1f} fps)"


class CameraSource(_CvSource):
    kind = "usb camera"

    def __init__(self, index: int = 0) -> None:
        import os

        super().__init__()
        self.index = int(index)
        attempts = []
        if os.name == "nt":
            import cv2

            attempts.append((cv2.CAP_DSHOW, {}))
        attempts.append((None, {}))
        last_err = None
        for backend, _kwargs in attempts:
            try:
                self._open(self.index, api=backend)
                return
            except Exception as exc:  # try next backend
                last_err = exc
        raise ValueError(f"cannot open camera {self.index}: {last_err}")

    def read(self) -> SourceFrame | None:
        rgb = self._grab_rgb()
        if rgb is None:
            return None
        return SourceFrame(
            model_yuv=rgb_to_yuv36x24(rgb),
            rgb=rgb,
            source_size=(rgb.shape[1], rgb.shape[0]),
        )

    def describe(self) -> str:
        return f"USB camera #{self.index}"


class UrlStreamSource(_CvSource):
    kind = "url"

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = str(url)
        self._open(self.url)

    def read(self) -> SourceFrame | None:
        rgb = self._grab_rgb()
        if rgb is None:
            return None
        return SourceFrame(
            model_yuv=rgb_to_yuv36x24(rgb),
            rgb=rgb,
            source_size=(rgb.shape[1], rgb.shape[0]),
        )

    def describe(self) -> str:
        return self.url


class WiFiStreamSource(FrameSource):
    """UDP receiver for the ESP32-CAM Wi-Fi stream (NYU1 chunks -> NYW1)."""

    kind = "esp32 wifi"

    def __init__(self, host: str = "192.168.4.1", port: int = 3333,
                 probe_interval: float = 0.2) -> None:
        import socket

        self.host = str(host)
        self.port = int(port)
        self.probe_interval = float(probe_interval)
        self._addr = (self.host, self.port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("", 0))
        self._sock.setblocking(False)
        self._last_probe = 0.0
        self._partial: dict[int, dict] = {}
        self._queue: list[dict] = []
        self.last_device: dict | None = None

    def feed_bytes(self, data: bytes) -> list[dict]:
        """Feeds one UDP datagram; returns packets completed by it."""
        if len(data) < UDP_HEADER_SIZE or data[:4] != UDP_MAGIC:
            return []
        fid, idx, cnt, clen, _reserved = struct.unpack_from("<IHHHH", data, 4)
        if cnt == 0 or idx >= cnt or clen > len(data) - UDP_HEADER_SIZE:
            return []
        payload = bytes(data[UDP_HEADER_SIZE:UDP_HEADER_SIZE + clen])
        ent = self._partial.get(fid)
        if ent is None:
            ent = {"count": int(cnt), "chunks": {}}
            self._partial[fid] = ent
            while len(self._partial) > 8:
                oldest = min(self._partial)
                if oldest == fid:
                    break
                del self._partial[oldest]
        ent["chunks"][int(idx)] = payload
        if len(ent["chunks"]) == ent["count"]:
            blob = b"".join(ent["chunks"].get(i, b"") for i in range(ent["count"]))
            del self._partial[fid]
            packets = parse_wifi_packets(bytearray(blob))
            self._queue.extend(packets)
            if len(self._queue) > 4:
                del self._queue[:-4]
            return packets
        return []

    def read(self) -> SourceFrame | None:
        import socket

        now = time.monotonic()
        if now - self._last_probe >= self.probe_interval:
            self._last_probe = now
            try:
                self._sock.sendto(UDP_PROBE, self._addr)
            except OSError:
                pass
        try:
            while True:
                data, _addr = self._sock.recvfrom(65536)
                self.feed_bytes(data)
        except (BlockingIOError, socket.timeout, OSError):
            pass
        if not self._queue:
            return None
        pkt = self._queue.pop(0)
        self.last_device = pkt
        rgb = pkt["rgb"]
        return SourceFrame(
            model_yuv=rgb_to_yuv36x24(rgb),
            rgb=rgb,
            source_size=(rgb.shape[1], rgb.shape[0]),
            device=pkt,
        )

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def describe(self) -> str:
        return f"udp://{self.host}:{self.port}"


# ---------------------------------------------------------------------------
# Overlay rendering (RGB arrays, OpenCV drawing)
# ---------------------------------------------------------------------------
def _zone_color(interest: float) -> tuple[int, int, int]:
    t = float(min(max(interest, 0.0), 1.0))
    # green (low) -> yellow -> red (high)
    r = int(40 + 215 * min(1.0, t * 1.6))
    g = int(210 - 140 * t)
    b = int(40 + 30 * (1.0 - t))
    return r, g, b


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.38,
               color=(255, 255, 255), thickness: int = 1) -> None:
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def render_model_view(
    model_yuv: np.ndarray, result: BenchResult, scale: int = 10
) -> np.ndarray:
    """Upscaled 36x24 model input (YUV->RGB) with zone/line overlays (RGB u8)."""
    import cv2

    base = yuv36x24_to_rgb(model_yuv)
    img = cv2.resize(base, (IMG_W * scale, IMG_H * scale), interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    zw = w // 3
    zh = h // 3
    for zi in range(ZONE_COUNT):
        r, c = divmod(zi, 3)
        x0, x1 = c * zw, (c + 1) * zw
        y0, y1 = r * zh, (r + 1) * zh
        interest = float(result.zone_interest[zi])
        size = float(result.zone_size[zi])
        color = _zone_color(interest)
        alpha = 0.10 + 0.35 * min(1.0, interest)
        roi = img[y0:y1, x0:x1]
        tint = np.empty_like(roi)
        tint[:] = color
        img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1.0 - alpha, tint, alpha, 0.0)
    for k in range(1, 3):
        cv2.line(img, (k * zw, 0), (k * zw, h - 1), (235, 235, 235), 1)
        cv2.line(img, (0, k * zh), (w - 1, k * zh), (235, 235, 235), 1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (235, 235, 235), 1)
    for zi in range(ZONE_COUNT):
        r, c = divmod(zi, 3)
        x0 = c * zw
        y0 = r * zh
        interest = float(result.zone_interest[zi])
        size = float(result.zone_size[zi])
        _put_label(img, f"{interest:.2f}", (x0 + 3, y0 + 15), 0.42, (255, 255, 255))
        _put_label(img, f"s {size:.2f}", (x0 + 3, y0 + 31), 0.36, (230, 230, 230))

    # top banner: line head
    banner = img.copy()
    cv2.rectangle(banner, (0, 0), (w, 20), (0, 0, 0), -1)
    img = cv2.addWeighted(img, 0.45, banner, 0.55, 0.0)
    present = float(result.line_present)
    line_txt = (
        f"line p={present:.2f} o={result.line_offset:+.2f} "
        f"{result.line_color if present >= 0.5 else '- (' + result.line_color + ')'}"
    )
    _put_label(img, line_txt, (4, 14), 0.4, (255, 255, 255))

    # line marker at the bottom
    x_line = int(round((result.line_offset + 1.0) * 0.5 * (w - 1)))
    col = LINE_COLOR_RGB.get(result.line_color, (255, 255, 255))
    if present >= 0.5:
        cv2.line(img, (x_line, h - 46), (x_line, h - 2), tuple(int(v) for v in col), 3)
        cv2.circle(img, (x_line, h - 46), 4, tuple(int(v) for v in col), -1)
    else:
        cv2.line(img, (x_line, h - 30), (x_line, h - 2), (160, 160, 160), 1)
    if float(result.ring_present) >= 0.5:
        rx = int(round((result.ring_dx + 1.0) * 0.5 * (w - 1)))
        ry = int(round((result.ring_dy + 1.0) * 0.5 * (h - 1)))
        rr = max(2, int(round(float(result.ring_radius) * (w - 1) * 0.5)))
        cv2.circle(img, (rx, ry), rr, (255, 90, 220), 2)
        cv2.drawMarker(img, (rx, ry), (255, 90, 220), cv2.MARKER_CROSS, 8, 1)
    return img


def render_source_view(rgb: np.ndarray, result: BenchResult) -> np.ndarray:
    """Original source frame with crop border, zone grid and line marker."""
    import cv2

    img = np.ascontiguousarray(rgb[:, :, :3]).copy()
    h, w = img.shape[:2]
    x0, y0, cw, ch = crop_geometry(w, h)
    x1, y1 = x0 + cw, y0 + ch
    zw = max(1, cw // 3)
    zh = max(1, ch // 3)
    for zi in range(ZONE_COUNT):
        r, c = divmod(zi, 3)
        zx0 = x0 + c * zw
        zx1 = x1 if c == 2 else x0 + (c + 1) * zw
        zy0 = y0 + r * zh
        zy1 = y1 if r == 2 else y0 + (r + 1) * zh
        interest = float(result.zone_interest[zi])
        if interest > 0.02:
            color = np.array(_zone_color(interest), dtype=np.float32)
            roi = img[zy0:zy1, zx0:zx1].astype(np.float32)
            alpha = 0.08 + 0.22 * min(1.0, interest)
            img[zy0:zy1, zx0:zx1] = np.clip(
                roi * (1.0 - alpha) + color[None, None, :] * alpha, 0, 255
            ).astype(np.uint8)
    thick = max(1, min(3, w // 320))
    for k in range(1, 3):
        xx = min(x1 - 1, x0 + k * zw)
        yy = min(y1 - 1, y0 + k * zh)
        cv2.line(img, (xx, y0), (xx, y1 - 1), (235, 235, 235), thick)
        cv2.line(img, (x0, yy), (x1 - 1, yy), (235, 235, 235), thick)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (250, 220, 60), thick + 1)
    if result.line_present >= 0.5:
        lx = int(x0 + (result.line_offset + 1.0) * 0.5 * max(1, cw - 1))
        col = LINE_COLOR_RGB.get(result.line_color, (255, 255, 255))
        cv2.line(img, (lx, max(y0, y1 - ch // 5)), (lx, y1 - 1),
                 tuple(int(v) for v in col), thick + 1)
    if float(result.ring_present) >= 0.5:
        rx = int(round(x0 + (result.ring_dx + 1.0) * 0.5 * max(1, cw - 1)))
        ry = int(round(y0 + (result.ring_dy + 1.0) * 0.5 * max(1, ch - 1)))
        rr = max(3, int(round(float(result.ring_radius) * cw * 0.5)))
        cv2.circle(img, (rx, ry), rr, (255, 90, 220), thick + 1)
        cv2.drawMarker(img, (rx, ry), (255, 90, 220), cv2.MARKER_CROSS, 12, thick)
    return img
