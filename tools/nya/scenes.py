"""Synthetic camera-scene renderer for the vision model (36x24, YUV u8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .vision import FRAME_H, FRAME_W, LINE_COLORS, VisionLabels

H = FRAME_H
W = FRAME_W
LINE_BOTTOM_START = H - 6
ZONE_H = H // 3
ZONE_W = W // 3
ZONE_AREA = float(ZONE_H * ZONE_W)

YY, XX = np.mgrid[0:H, 0:W]
PX = (XX + 0.5).astype(np.float32)
PY = (YY + 0.5).astype(np.float32)

ZONE_INDEX = (YY // ZONE_H) * 3 + (XX // ZONE_W)
ZONE_MASKS = [ZONE_INDEX == z for z in range(9)]
LINE_ROW_MASK = (YY >= LINE_BOTTOM_START).astype(np.float32)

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


def random_background(rng: np.random.Generator) -> np.ndarray:
    # Floor-like, mostly neutral mid/light background so black/white/coloured
    # lines and bright objects stay distinguishable under augmentation.
    luma = float(rng.uniform(95.0, 165.0))
    base = luma + rng.uniform(-10.0, 10.0, size=3).astype(np.float32)
    gx = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
    gy = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
    xs = (PX / W - 0.5)[..., None]
    ys = (PY / H - 0.5)[..., None]
    bg = base[None, None, :] + gx[None, None, :] * xs + gy[None, None, :] * ys
    n_clutter = int(rng.integers(0, 3))
    for _ in range(n_clutter):
        cx = float(rng.uniform(2.0, W - 2.0))
        cy = float(rng.uniform(2.0, H - 2.0))
        rad = float(rng.uniform(1.5, 5.0))
        d2 = (PX - cx) ** 2 + (PY - cy) ** 2
        a = float(rng.uniform(0.10, 0.28)) * np.exp(-d2 / (2.0 * rad * rad))
        c_l = float(rng.uniform(65.0, 195.0))
        c = (c_l + rng.uniform(-12.0, 12.0, size=3)).astype(np.float32)
        bg = bg * (1.0 - a[..., None]) + c[None, None, :] * a[..., None]
    return np.clip(bg, 5.0, 245.0).astype(np.float32)


def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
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
            ((PX - W / 2.0) / (W / 2.0)) ** 2 + ((PY - H / 2.0) / (H / 2.0)) ** 2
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
) -> tuple[np.ndarray, VisionLabels]:
    """Renders a scene and returns (YUV u8 frame [24,36,3], labels)."""
    if background is not None:
        img = np.asarray(background, dtype=np.float32).copy()
    elif rng is not None:
        img = random_background(rng)
    else:
        img = np.full((H, W, 3), 70.0, dtype=np.float32)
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
        cx_row = float(line.cx) + float(line.slope) * (PY - (H - 0.5))
        dx = np.abs(PX - cx_row)
        alpha = np.clip(float(line.halfwidth) - dx + 0.5, 0.0, 1.0) * LINE_ROW_MASK
        img = img * (1.0 - alpha[..., None]) + color[None, None, :] * alpha[..., None]
        labels.line_present = 1.0
        labels.line_color = LINE_COLORS.index(line.color_name)
        labels.line_offset = float(
            np.clip((float(line.cx) - (W - 1) / 2.0) / ((W - 1) / 2.0), -1.0, 1.0)
        )

    for obj in objects:
        color = np.asarray(obj.color, dtype=np.float32)
        dx = PX - float(obj.cx)
        dy = PY - float(obj.cy)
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
            size_val = 4.0 * math.pi * r * r / ZONE_AREA
        else:
            if obj.kind == "circle":
                signed = np.sqrt(d2) - r
            elif obj.kind == "square":
                signed = np.maximum(np.abs(dx), np.abs(dy)) - r
            else:
                raise ValueError(f"unknown object kind {obj.kind!r}")
            alpha = np.clip(0.5 - signed, 0.0, 1.0)
            img = img * (1.0 - alpha[..., None]) + color[None, None, :] * alpha[..., None]
            size_val = float(alpha[ZONE_MASKS[int(obj.zone)]].sum()) / ZONE_AREA
        zi = int(obj.zone)
        labels.zone_interest[zi] = 1.0
        labels.zone_size[zi] = max(float(labels.zone_size[zi]), float(min(1.0, size_val)))

    if augment and rng is not None:
        img = _augment(img, rng)
    frame = rgb_to_yuv_u8(np.clip(img, 0.0, 255.0))
    return frame, labels


def sample_random_scene(
    rng: np.random.Generator, augment: bool = True
) -> tuple[np.ndarray, VisionLabels]:
    objects: list[SceneObject] = []
    n_obj = int(rng.choice(4, p=[0.25, 0.35, 0.27, 0.13]))
    for _ in range(n_obj):
        zone = int(rng.integers(0, 9))
        zr, zc = divmod(zone, 3)
        x0, x1 = zc * ZONE_W, (zc + 1) * ZONE_W
        y0, y1 = zr * ZONE_H, (zr + 1) * ZONE_H
        cx = float(rng.uniform(x0 + 2.0, x1 - 2.0))
        cy = float(rng.uniform(y0 + 1.5, y1 - 1.5))
        if rng.uniform() < 0.25:
            kind = "led"
            r = float(rng.uniform(0.8, 1.9))
            base = np.asarray(
                OBJECT_PALETTE[int(rng.integers(0, len(OBJECT_PALETTE)))], dtype=np.float32
            )
            c = np.clip(
                0.75 * base + 0.25 * 255.0 + rng.uniform(-10.0, 10.0, size=3), 0.0, 255.0
            )
        else:
            kind = "circle" if rng.uniform() < 0.55 else "square"
            r = float(rng.choice(STICKER_RADII, p=STICKER_PROBS))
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
            cx=float(rng.uniform(2.5, W - 2.5)),
            slope=float(rng.uniform(-0.18, 0.18)),
            halfwidth=float(rng.uniform(0.8, 2.2)),
        )
    return render_scene(objects, line, rng=rng, augment=augment)
