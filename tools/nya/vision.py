"""Vision model contract: frame layout, labels, output channel mapping.

Model input: Y, Cb, Cr (u8, NHWC [24, 36, 3], scale 1/255, zp 0).
Model output: 26 values on a u8 [0..255] grid (scale 1/255, zp 0):

  0      line offset, encoded as (offset + 1) / 2   -> decode 2*v - 1
  1      line present probability
  2..7   line colour scores: black, white, red, green, blue, yellow
  8..25  3x3 zones, interleaved per zone (zone = row*3 + col, row-major):
         [zone0.interest, zone0.size, zone1.interest, zone1.size, ...]

The zone interest/size channels feed the default psyche as
vision.zone{i}.interest / vision.zone{i}.size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_H = 24
FRAME_W = 36
FRAME_CHANNELS = 3
INPUT_SHAPE = (FRAME_H, FRAME_W, FRAME_CHANNELS)

LINE_COLORS = ("black", "white", "red", "green", "blue", "yellow")
LINE_COLOR_COUNT = len(LINE_COLORS)
ZONE_COUNT = 9
ZONE_ROWS = 3
ZONE_COLS = 3

OUTPUT_LINE_OFFSET = 0
OUTPUT_LINE_PRESENT = 1
OUTPUT_LINE_COLOR_START = 2
OUTPUT_ZONES_START = OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT  # 8
VISION_OUTPUT_COUNT = OUTPUT_ZONES_START + 2 * ZONE_COUNT  # 26
OUTPUT_QUANT = 1.0 / 255.0


@dataclass
class VisionLabels:
    line_present: float
    line_offset: float  # -1..1 (meaningful when line_present > 0)
    line_color: int     # index into LINE_COLORS or -1
    zone_interest: np.ndarray  # (9,) float32 in [0, 1]
    zone_size: np.ndarray      # (9,) float32 in [0, 1]

    def copy(self) -> "VisionLabels":
        return VisionLabels(
            line_present=float(self.line_present),
            line_offset=float(self.line_offset),
            line_color=int(self.line_color),
            zone_interest=self.zone_interest.copy(),
            zone_size=self.zone_size.copy(),
        )


def labels_to_targets(labels: VisionLabels) -> np.ndarray:
    """Packs VisionLabels into the 26-value training target in [0, 1]."""
    t = np.zeros(VISION_OUTPUT_COUNT, dtype=np.float32)
    present = 1.0 if labels.line_present > 0.5 else 0.0
    t[OUTPUT_LINE_OFFSET] = (float(labels.line_offset) + 1.0) * 0.5 if present else 0.5
    t[OUTPUT_LINE_PRESENT] = present
    if present and 0 <= labels.line_color < LINE_COLOR_COUNT:
        t[OUTPUT_LINE_COLOR_START + int(labels.line_color)] = 1.0
    for i in range(ZONE_COUNT):
        t[OUTPUT_ZONES_START + 2 * i] = float(labels.zone_interest[i])
        t[OUTPUT_ZONES_START + 2 * i + 1] = float(labels.zone_size[i])
    return t


def outputs_to_values(out_u8: np.ndarray) -> np.ndarray:
    """Converts quantized model output (u8 bytes) or real floats to real [0, 1] values."""
    raw = np.asarray(out_u8)
    if np.issubdtype(raw.dtype, np.integer):
        v = raw.astype(np.float32) / 255.0
    elif np.issubdtype(raw.dtype, np.floating):
        v = raw.astype(np.float32)
        if v.size and float(v.max()) > 1.0:
            v = v / 255.0
    else:
        raise ValueError("vision outputs must be integer or float")
    if v.shape != (VISION_OUTPUT_COUNT,):
        raise ValueError(f"expected {VISION_OUTPUT_COUNT} vision outputs, got {v.shape}")
    return v


def outputs_to_channels(out_u8: np.ndarray) -> dict[str, float]:
    """Decodes raw 26-value model output into named scalar channels."""
    v = outputs_to_values(out_u8)
    d: dict[str, float] = {
        "line.offset": float(2.0 * v[OUTPUT_LINE_OFFSET] - 1.0),
        "line.present": float(v[OUTPUT_LINE_PRESENT]),
    }
    for j, name in enumerate(LINE_COLORS):
        d[f"line.color.{name}"] = float(v[OUTPUT_LINE_COLOR_START + j])
    for i in range(ZONE_COUNT):
        d[f"zone{i}.interest"] = float(v[OUTPUT_ZONES_START + 2 * i])
        d[f"zone{i}.size"] = float(v[OUTPUT_ZONES_START + 2 * i + 1])
    return d


def psyche_inputs_from_vision(out_u8: np.ndarray) -> dict[str, float]:
    """Zone channels named as the default psyche expects."""
    v = outputs_to_values(out_u8)
    d: dict[str, float] = {}
    for i in range(ZONE_COUNT):
        d[f"vision.zone{i}.interest"] = float(v[OUTPUT_ZONES_START + 2 * i])
        d[f"vision.zone{i}.size"] = float(v[OUTPUT_ZONES_START + 2 * i + 1])
    return d


def predicted_line(out_u8: np.ndarray) -> tuple[bool, float, str]:
    """Convenience decoding for line following: (present, offset, best_color)."""
    ch = outputs_to_channels(out_u8)
    present = ch["line.present"] >= 0.5
    scores = [(ch[f"line.color.{name}"], name) for name in LINE_COLORS]
    best = max(scores)[1]
    return present, ch["line.offset"], best
