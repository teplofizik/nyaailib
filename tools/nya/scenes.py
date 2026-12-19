"""Synthetic camera-scene renderer for the vision model (YUV u8, 36x24 default).

The renderer is resolution independent: scene geometry is in pixel units of
the requested model frame (36x24 for ESP32-CAM, 72x48 for Raspberry Pi).
Normalised labels (line offset, 3x3 zone coverage) do not depend on the
resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .vision import FRAME_H, FRAME_W, LINE_COLORS, VisionLabels


@dataclass(frozen=True)
class _Geom:
    h: int
    w: int
    sx: float
    sy: float
    yy: np.ndarray
    xx: np.ndarray
    px: np.ndarray
    py: np.ndarray
    zone_h: int
    zone_w: int
    zone_area: float
    zone_index: np.ndarray
    zone_masks: tuple[np.ndarray, ...]
    line_row_mask: np.ndarray


def _build_geom(h: int, w: int) -> _Geom:
    yy, xx = np.mgrid[0:h, 0:w]
    px = (xx + 0.5).astype(np.float32)
    py = (yy + 0.5).astype(np.float32)
    zone_h = h // 3
    zone_w = w // 3
    zone_area = float(zone_h * zone_w)
    zone_index = (yy // zone_h) * 3 + (xx // zone_w)
    zone_masks = tuple(zone_index == z for z in range(9))
    line_bottom_start = h - max(1, h // 4)  # 18 for 24, 36 for 48
    line_row_mask = (yy >= line_bottom_start).astype(np.float32)
    return _Geom(
        h=int(h),
        w=int(w),
        sx=float(w) / float(FRAME_W),
        sy=float(h) / float(FRAME_H),
        yy=yy,
        xx=xx,
        px=px,
        py=py,
        zone_h=zone_h,
        zone_w=zone_w,
        zone_area=zone_area,
        zone_index=zone_index,
        zone_masks=zone_masks,
        line_row_mask=line_row_mask,
    )


@lru_cache(maxsize=8)
def _geom_for(h: int, w: int) -> _Geom:
    return _build_geom(h, w)


def _geom(height: int | None = None, width: int | None = None) -> _Geom:
    h = FRAME_H if height is None else int(height)
    w = FRAME_W if width is None else int(width)
    if h < 3 or w < 3 or h % 3 or w % 3:
        raise ValueError("scene height and width must be positive multiples of 3")
    return _geom_for(h, w)


_DEFAULT_GEOM = _geom(FRAME_H, FRAME_W)

H = FRAME_H
W = FRAME_W
LINE_BOTTOM_START = int(_DEFAULT_GEOM.h - max(1, _DEFAULT_GEOM.h // 4))
ZONE_H = _DEFAULT_GEOM.zone_h
ZONE_W = _DEFAULT_GEOM.zone_w
ZONE_AREA = _DEFAULT_GEOM.zone_area

YY, XX = _DEFAULT_GEOM.yy, _DEFAULT_GEOM.xx
PX, PY = _DEFAULT_GEOM.px, _DEFAULT_GEOM.py
ZONE_INDEX = _DEFAULT_GEOM.zone_index
ZONE_MASKS = list(_DEFAULT_GEOM.zone_masks)
LINE_ROW_MASK = _DEFAULT_GEOM.line_row_mask

LINE_RGB: dict[str, tuple[float, float, float]] = {
    "black": (24.0, 24.0, 24.0),
    "white": (238.0, 238.0, 238.0),
    "red": (205.0, 42.0, 42.0),
    "green": (42.0, 178.0, 64.0),
    "blue": (42.0, 84.0, 210.0),
    "yellow": (220.0, 198.0, 44.0),
}

OBJECT_PALETTE = [
    (220.0, 45.0, 45.0),
    (45.0, 190.0, 70.0),
    (50.0, 95.0, 225.0),
    (235.0, 205.0, 50.0),
    (230.0, 80.0, 200.0),
    (45.0, 205.0, 215.0),
    (240.0, 135.0, 40.0),
    (240.0, 240.0, 240.0),
]
STICKER_RADII = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0], dtype=np.float32)
STICKER_PROBS = np.array([0.16, 0.18, 0.18, 0.16, 0.12, 0.10, 0.06, 0.04], dtype=np.float64)
STICKER_PROBS = STICKER_PROBS / STICKER_PROBS.sum()


@dataclass
class SceneObject:
    kind: str  # "circle" | "square" | "led"
    zone: int  # 0..8 (labels assign the object to this zone)
    cx: float
    cy: float
    radius: float
    color: tuple[float, float, float]


@dataclass
class LineSpec:
    color_name: str
    cx: float       # line centre x at the bottom row, pixels
    slope: float    # dx per row
    halfwidth: float


def rgb_to_yuv_u8(rgb: np.ndarray) -> np.ndarray:
    """Full-range BT.601 RGB (0..255 float) -> Y, Cb, Cr u8."""
    arr = np.asarray(rgb, dtype=np.float32)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    yuv = np.stack([y, u, v], axis=-1)
    yuv = np.clip(np.floor(yuv + 0.5), 0.0, 255.0)
    return yuv.astype(np.uint8)


def random_background(
    rng: np.random.Generator,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    g = _geom(height, width)
    h, w, px, py, sx, sy = g.h, g.w, g.px, g.py, g.sx, g.sy
    # Floor-like, mostly neutral mid/light background so black/white/coloured
    # lines and bright objects stay distinguishable under augmentation.
    luma = float(rng.uniform(95.0, 165.0))
    base = luma + rng.uniform(-10.0, 10.0, size=3).astype(np.float32)
    gx = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
    gy = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
    xs = (px / w - 0.5)[..., None]
    ys = (py / h - 0.5)[..., None]
    bg = base[None, None, :] + gx[None, None, :] * xs + gy[None, None, :] * ys
    n_clutter = int(rng.integers(0, 3))
    for _ in range(n_clutter):
        cx = float(rng.uniform(2.0 * sx, w - 2.0 * sx))
        cy = float(rng.uniform(2.0 * sy, h - 2.0 * sy))
        rad = float(rng.uniform(1.5, 5.0) * sx)
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        a = float(rng.uniform(0.10, 0.28)) * np.exp(-d2 / (2.0 * rad * rad))
        c_l = float(rng.uniform(65.0, 195.0))
        c = (c_l + rng.uniform(-12.0, 12.0, size=3)).astype(np.float32)
        bg = bg * (1.0 - a[..., None]) + c[None, None, :] * a[..., None]
    return np.clip(bg, 5.0, 245.0).astype(np.float32)


def _augment(
    img: np.ndarray,
    rng: np.random.Generator,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    g = _geom(height, width)
    out = img
    gray = out.mean(axis=2, keepdims=True)
    sat = float(rng.uniform(0.75, 1.20))
    out = gray + (out - gray) * sat
    gain = rng.uniform(0.85, 1.12, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-8.0, 8.0, size=(1, 1, 3)).astype(np.float32)
    out = out * gain + bias
    if rng.uniform() < 0.25:
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    sigma = float(rng.uniform(1.0, 6.0))
    out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    if rng.uniform() < 0.5:
        vig = 1.0 - float(rng.uniform(0.05, 0.25)) * (
            ((g.px - g.w / 2.0) / (g.w / 2.0)) ** 2
            + ((g.py - g.h / 2.0) / (g.h / 2.0)) ** 2
        )
        out = out * vig[..., None]
    return np.clip(out, 0.0, 255.0)


def render_scene(
    objects: list[SceneObject],
    line: LineSpec | None = None,
    *,
    rng: np.random.Generator | None = None,
    background: np.ndarray | None = None,
    augment: bool = True,
    height: int | None = None,
    width: int | None = None,
) -> tuple[np.ndarray, VisionLabels]:
    """Renders a scene and returns (YUV u8 frame [H,W,3], labels)."""
    g = _geom(height, width)
    h, w, px, py = g.h, g.w, g.px, g.py
    if background is not None:
        img = np.asarray(background, dtype=np.float32).copy()
        if img.shape != (h, w, 3):
            raise ValueError(f"background must have shape {(h, w, 3)}, got {img.shape}")
    elif rng is not None:
        img = random_background(rng, height=h, width=w)
    else:
        img = np.full((h, w, 3), 70.0, dtype=np.float32)
        img[..., 1] = 78.0
        img[..., 2] = 72.0

    labels = VisionLabels(
        line_present=0.0,
        line_offset=0.0,
        line_color=-1,
        zone_interest=np.zeros(9, dtype=np.float32),
        zone_size=np.zeros(9, dtype=np.float32),
    )

    if line is not None:
        color = np.asarray(LINE_RGB[line.color_name], dtype=np.float32)
        cx_row = float(line.cx) + float(line.slope) * (py - (h - 0.5))
        dx = np.abs(px - cx_row)
        alpha = np.clip(float(line.halfwidth) - dx + 0.5, 0.0, 1.0) * g.line_row_mask
        img = img * (1.0 - alpha[..., None]) + color[None, None, :] * alpha[..., None]
        labels.line_present = 1.0
        labels.line_color = LINE_COLORS.index(line.color_name)
        labels.line_offset = float(
            np.clip((float(line.cx) - (w - 1) / 2.0) / ((w - 1) / 2.0), -1.0, 1.0)
        )

    for obj in objects:
        color = np.asarray(obj.color, dtype=np.float32)
        dx = px - float(obj.cx)
        dy = py - float(obj.cy)
        d2 = dx * dx + dy * dy
        r = float(obj.radius)
        if obj.kind == "led":
            r = max(r, 0.6)
            core = np.exp(-d2 / (2.0 * (0.55 * r) ** 2))
            halo = np.exp(-d2 / (2.0 * (1.7 * r) ** 2))
            img = np.clip(
                img + core[..., None] * (color * 0.85) + halo[..., None] * (color * 0.35),
                0.0,
                255.0,
            )
            size_val = 4.0 * math.pi * r * r / g.zone_area
        else:
            if obj.kind == "circle":
                signed = np.sqrt(d2) - r
            elif obj.kind == "square":
                signed = np.maximum(np.abs(dx), np.abs(dy)) - r
            else:
                raise ValueError(f"unknown object kind {obj.kind!r}")
            alpha = np.clip(0.5 - signed, 0.0, 1.0)
            img = img * (1.0 - alpha[..., None]) + color[None, None, :] * alpha[..., None]
            size_val = float(alpha[g.zone_masks[int(obj.zone)]].sum()) / g.zone_area
        zi = int(obj.zone)
        labels.zone_interest[zi] = 1.0
        labels.zone_size[zi] = max(float(labels.zone_size[zi]), float(min(1.0, size_val)))

    if augment and rng is not None:
        img = _augment(img, rng, height=h, width=w)
    frame = rgb_to_yuv_u8(np.clip(img, 0.0, 255.0))
    return frame, labels


def sample_random_scene(
    rng: np.random.Generator,
    augment: bool = True,
    height: int | None = None,
    width: int | None = None,
) -> tuple[np.ndarray, VisionLabels]:
    g = _geom(height, width)
    h, w, sx, sy = g.h, g.w, g.sx, g.sy
    objects: list[SceneObject] = []
    n_obj = int(rng.choice(4, p=[0.25, 0.35, 0.27, 0.13]))
    for _ in range(n_obj):
        zone = int(rng.integers(0, 9))
        zr, zc = divmod(zone, 3)
        x0, x1 = zc * g.zone_w, (zc + 1) * g.zone_w
        y0, y1 = zr * g.zone_h, (zr + 1) * g.zone_h
        cx = float(rng.uniform(x0 + 2.0 * sx, x1 - 2.0 * sx))
        cy = float(rng.uniform(y0 + 1.5 * sy, y1 - 1.5 * sy))
        if rng.uniform() < 0.25:
            kind = "led"
            r = float(rng.uniform(0.8, 1.9) * sx)
            base = np.asarray(
                OBJECT_PALETTE[int(rng.integers(0, len(OBJECT_PALETTE)))], dtype=np.float32
            )
            c = np.clip(
                0.75 * base + 0.25 * 255.0 + rng.uniform(-10.0, 10.0, size=3), 0.0, 255.0
            )
        else:
            kind = "circle" if rng.uniform() < 0.55 else "square"
            r = float(rng.choice(STICKER_RADII, p=STICKER_PROBS) * sx)
            base = np.asarray(
                OBJECT_PALETTE[int(rng.integers(0, len(OBJECT_PALETTE)))], dtype=np.float32
            )
            c = np.clip(
                base * float(rng.uniform(0.75, 1.0)) + rng.uniform(-8.0, 8.0, size=3),
                0.0,
                255.0,
            )
        objects.append(
            SceneObject(
                kind=kind,
                zone=zone,
                cx=cx,
                cy=cy,
                radius=r,
                color=(float(c[0]), float(c[1]), float(c[2])),
            )
        )

    line = None
    if rng.uniform() < 0.70:
        line = LineSpec(
            color_name=LINE_COLORS[int(rng.integers(0, len(LINE_COLORS)))],
            cx=float(rng.uniform(2.5 * sx, w - 2.5 * sx)),
            slope=float(rng.uniform(-0.18, 0.18) * (sx / sy)),
            halfwidth=float(rng.uniform(0.8, 2.2) * sx),
        )
    return render_scene(
        objects, line, rng=rng, augment=augment, height=h, width=w
    )
