"""Cheap colour detector for model-resolution YUV frames.

No neural network is needed: pixel colour statistics of the Y, Cb, Cr planes
give a compact estimate that can be converted to RGB.

Format (same for the whole frame and for each of the 3x3 zones):
  brightness  0..1   mean luma (BT.601 Y')
  saturation  0..1   colourfulness: 2 * |mean (Cb-128, Cr-128)| / 255
  rgb         (r,g,b) in 0..1, normalised so that max(r,g,b) == 1 (pure hue;
                      neutral grey gives (1, 1, 1)); multiply by brightness for
                      an approximate absolute colour
  coverage    0..1   fraction of pixels in the region above the strong-chroma
                      threshold (0.35)
  valid       bool   saturation >= threshold (default: frame 0.40, zones 0.25)

For the global estimate the mean is taken over the whole frame, so only a
strong overall colour cast (a coloured lamp filling the view) reaches `valid`.
For zones, the mean chroma is weighted towards strongly coloured pixels, so a
coloured marker in an attention zone tints that zone's `rgb` even on a
coloured pool background.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ZONE_ROWS = 3
ZONE_COLS = 3
FRAME_SAT_THRESHOLD = 0.40
ZONE_SAT_THRESHOLD = 0.25
CHROMA_FLOOR = 0.15
STRONG_CHROMA = 0.35


@dataclass(frozen=True)
class ColorEstimate:
    brightness: float
    saturation: float
    rgb: tuple[float, float, float]
    coverage: float = 0.0
    valid: bool = False

    @property
    def rgb_u8(self) -> tuple[int, int, int]:
        return tuple(int(round(float(c) * 255.0)) for c in self.rgb)  # type: ignore[return-value]

    def scaled_rgb(self, gain: float | None = None) -> tuple[float, float, float]:
        """Approximate absolute RGB (brightness * pure colour), optionally scaled."""
        b = self.brightness if gain is None else float(gain)
        return tuple(float(np.clip(b * c, 0.0, 1.0)) for c in self.rgb)  # type: ignore[return-value]

    def channels(self, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}.brightness": float(self.brightness),
            f"{prefix}.saturation": float(self.saturation),
            f"{prefix}.r": float(self.rgb[0]),
            f"{prefix}.g": float(self.rgb[1]),
            f"{prefix}.b": float(self.rgb[2]),
            f"{prefix}.coverage": float(self.coverage),
            f"{prefix}.valid": 1.0 if self.valid else 0.0,
        }


def _norm_rgb(y: float, cb: float, cr: float) -> tuple[float, float, float]:
    """Full-range BT.601 (Y in 0..1, Cb/Cr offsets from 0.5) -> normalised RGB."""
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    arr = np.clip(np.array([r, g, b], dtype=np.float64), 0.0, 1.0)
    mx = float(arr.max())
    if mx < 1e-4:
        return (1.0, 1.0, 1.0)
    arr = arr / mx
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _normalise_yuv(yuv: np.ndarray):
    arr = np.asarray(yuv, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected YUV array [H, W, 3]")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError("frame must be at least 3x3")
    y = arr[..., 0] / 255.0
    cb = arr[..., 1] / 255.0 - 0.5
    cr = arr[..., 2] / 255.0 - 0.5
    return y, cb, cr


def detect_frame_color(
    yuv: np.ndarray, *, sat_threshold: float = FRAME_SAT_THRESHOLD
) -> ColorEstimate:
    """Global frame brightness / saturation / normalised RGB."""
    y, cb, cr = _normalise_yuv(yuv)
    brightness = float(y.mean())
    mb = float(cb.mean())
    mr = float(cr.mean())
    saturation = float(np.clip(2.0 * np.hypot(mb, mr), 0.0, 1.0))
    chroma_px = np.clip(2.0 * np.hypot(cb, cr), 0.0, 1.0)
    coverage = float((chroma_px >= STRONG_CHROMA).mean())
    rgb = _norm_rgb(brightness, mb, mr)
    if saturation < 1e-4:
        rgb = (1.0, 1.0, 1.0)
    return ColorEstimate(
        brightness=brightness,
        saturation=saturation,
        rgb=rgb,
        coverage=coverage,
        valid=bool(saturation >= float(sat_threshold)),
    )


def detect_zone_colors(
    yuv: np.ndarray,
    *,
    sat_threshold: float = ZONE_SAT_THRESHOLD,
    chroma_floor: float = CHROMA_FLOOR,
) -> list[ColorEstimate]:
    """Per 3x3 zone colour estimates (row-major, 9 entries)."""
    y, cb, cr = _normalise_yuv(yuv)
    h, w = y.shape

    def bounds(i: int, n: int) -> tuple[int, int]:
        return (i * n) // 3, ((i + 1) * n) // 3

    out: list[ColorEstimate] = []
    for zi in range(ZONE_ROWS * ZONE_COLS):
        zr, zc = divmod(zi, ZONE_COLS)
        r0, r1 = bounds(zr, h)
        c0, c1 = bounds(zc, w)
        yz = y[r0:r1, c0:c1]
        cbz = cb[r0:r1, c0:c1]
        crz = cr[r0:r1, c0:c1]
        chroma = np.clip(2.0 * np.hypot(cbz, crz), 0.0, 1.0)
        weights = np.clip(chroma - float(chroma_floor), 0.0, 1.0) ** 2
        wsum = float(weights.sum())
        if wsum > 1e-5:
            mb = float((weights * cbz).sum() / wsum)
            mr = float((weights * crz).sum() / wsum)
            yc = float((weights * yz).sum() / wsum)
        else:
            mb = float(cbz.mean())
            mr = float(crz.mean())
            yc = float(yz.mean())
        brightness = float(yz.mean())
        saturation = float(np.clip(2.0 * np.hypot(mb, mr), 0.0, 1.0))
        rgb = _norm_rgb(yc, mb, mr)
        if saturation < 1e-4:
            rgb = (1.0, 1.0, 1.0)
        coverage = float((chroma >= STRONG_CHROMA).mean())
        out.append(ColorEstimate(
            brightness=brightness,
            saturation=saturation,
            rgb=rgb,
            coverage=coverage,
            valid=bool(saturation >= float(sat_threshold)),
        ))
    return out


def color_channels(
    yuv: np.ndarray,
    *,
    frame_threshold: float = FRAME_SAT_THRESHOLD,
    zone_threshold: float = ZONE_SAT_THRESHOLD,
) -> dict[str, float]:
    """All colour channels in the psyche/bench naming convention."""
    frame = detect_frame_color(yuv, sat_threshold=frame_threshold)
    zones = detect_zone_colors(yuv, sat_threshold=zone_threshold)
    out = frame.channels("vision.color")
    for i, z in enumerate(zones):
        out.update(z.channels(f"vision.zone{i}.color"))
    return out


def color_zones_from_estimates(zones: list[ColorEstimate]) -> np.ndarray:
    """(9, 3) normalised RGB matrix for plotting/inspection."""
    return np.asarray([z.rgb for z in zones], dtype=np.float32).reshape(9, 3)


def yuv36x24_to_rgb(yuv: np.ndarray) -> np.ndarray:
    """Inverse full-range BT.601 YUV->RGB preview (any model resolution)."""
    arr = np.asarray(yuv, dtype=np.float32)
    y = arr[..., 0]
    u = arr[..., 1] - 128.0
    v = arr[..., 2] - 128.0
    r = y + 1.402 * v
    g = y - 0.344136 * u - 0.714136 * v
    b = y + 1.772 * u
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)


# The inverse BT.601 helper is kept here so callers of this module that only
# need to display the model YUV frame do not depend on the bench module.
__all__ = [
    "ColorEstimate",
    "FRAME_SAT_THRESHOLD",
    "ZONE_SAT_THRESHOLD",
    "detect_frame_color",
    "detect_zone_colors",
    "color_channels",
    "color_zones_from_estimates",
    "yuv36x24_to_rgb",
]
