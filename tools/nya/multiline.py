"""Multi-line floor helpers: crossing coloured lines + colour-selective offset.

The neural vision model has a single line head (`line.offset` + colour
scores); with two or three coloured lines visible at once it cannot report a
separate offset per colour.  For the multi-line experiment we therefore add a
lightweight colour-selective line detector on the model YUV frame: at the
lower reference row it estimates the background from the row median, matches
pixel deviations to the six line-palette colours and returns the weighted
horizontal offset of the requested target colour.  It is only used by the
multi-line simulator (the normal single-line follower still uses the model).
"""

from __future__ import annotations

import numpy as np

from .bench import yuv36x24_to_rgb
from .pool_sim import BACKGROUND_STYLES, LINE_PALETTE, PoolConfig, PoolLine
from .vision import LINE_COLORS

LINE_NAMES = tuple(LINE_COLORS)
_PALETTE = np.array([LINE_PALETTE[name] for name in LINE_NAMES],
                    dtype=np.float64) * 255.0


def multiline_paths(width: float = 5.0, length: float = 7.0,
                    count: int = 3) -> tuple[PoolLine, ...]:
    """2-3 straight floor lines crossing near the pool centre."""
    lines = [
        PoolLine("yellow", ((0.0, -0.43 * length), (0.0, 0.43 * length))),
        PoolLine("red", ((-0.30 * width, -0.37 * length),
                         (0.30 * width, 0.37 * length))),
    ]
    if int(count) >= 3:
        lines.append(PoolLine("blue", ((0.30 * width, -0.37 * length),
                                       (-0.30 * width, 0.37 * length))))
    return tuple(lines[: max(2, min(3, int(count)))])


def multiline_config(
    target_color: str,
    *,
    count: int = 3,
    background_style: str = "tiles",
    pattern_contrast: float = 1.0,
    width: float = 5.0,
    length: float = 7.0,
    depth: float = 2.2,
    markers: bool = False,
) -> PoolConfig:
    if target_color not in LINE_NAMES:
        raise ValueError(f"unknown target line colour {target_color!r}")
    lines = multiline_paths(width, length, count)
    if target_color not in {ln.color_name for ln in lines}:
        raise ValueError(f"line colour {target_color!r} is not in the scenario")
    if background_style not in BACKGROUND_STYLES:
        raise ValueError(f"unknown background style {background_style!r}")
    return PoolConfig(
        width=width,
        length=length,
        depth=depth,
        markers=() if not markers else None,
        lines=lines,
        line_color_name=target_color,
        line_target_color=target_color,
        line_label_rule="target",
        background_style=background_style,
        pattern_contrast=pattern_contrast,
    )


def detect_color_line_offset(
    model_yuv: np.ndarray,
    target_color: str,
    *,
    y_frac: float = 0.86,
    cos_min: float = 0.72,
    mag_min: float = 22.0,
) -> tuple[float, float]:
    """(present 0..1, offset -1..1) of the target-coloured line near the
    lower reference row of a model-resolution YUV frame."""
    if target_color not in LINE_NAMES:
        raise ValueError(f"unknown line colour {target_color!r}")
    rgb = yuv36x24_to_rgb(model_yuv).astype(np.float64)
    h, w = rgb.shape[:2]
    scale = float(h) / 24.0
    y_ref = y_frac * float(h)
    half = max(1.0, 2.0 * scale)
    ti = LINE_NAMES.index(target_color)
    xs = np.arange(w, dtype=np.float64)

    def _row_weights(row: int) -> np.ndarray:
        pix = rgb[row]
        bg = np.median(pix, axis=0)
        diff = pix - bg
        mag = np.linalg.norm(diff, axis=1)
        dirs = _PALETTE - bg[None, :]
        dir_len = np.linalg.norm(dirs, axis=1)
        cos = (diff @ dirs.T) / (mag[:, None] * dir_len[None, :] + 1e-6)
        best = cos.argmax(axis=1)
        best_cos = cos.max(axis=1)
        return np.where(
            (best == ti) & (best_cos > cos_min) & (mag > mag_min),
            mag * np.clip(best_cos, 0.0, 1.0),
            0.0,
        )

    weight_sum = 0.0
    x_sum = 0.0
    for row in range(max(0, int(np.floor(y_ref - half))),
                     min(h, int(np.ceil(y_ref + half)) + 1)):
        wt = _row_weights(row)
        wt *= np.exp(-0.5 * ((row - y_ref) / max(0.6, 1.2 * scale)) ** 2)
        weight_sum += float(wt.sum())
        x_sum += float((wt * xs).sum())
    if weight_sum < 15.0:
        # near the end of the line it may already leave the reference row but
        # still be visible closer to the bottom edge: look at lower rows too
        for row in range(max(0, int(np.ceil(y_ref + half))), h):
            wt = _row_weights(row)
            weight_sum += float(wt.sum())
            x_sum += float((wt * xs).sum())
    if weight_sum < 1.0:
        return 0.0, 0.0
    xc = x_sum / weight_sum
    offset = float(np.clip(2.0 * ((xc + 0.5) / float(w)) - 1.0, -1.0, 1.0))
    present = float(np.clip((weight_sum - 8.0) / 40.0, 0.0, 1.0))
    return present, offset
