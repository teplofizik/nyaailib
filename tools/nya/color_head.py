"""NumPy inference for the optional per-colour line head (`color_head_36x24`).

The head is a tiny alternative to the shipped 30-output vision model's single
line head, intended for multi-line scenes (and also usable on single lines):

  input 36x24 YUV u8 (Y, Cb, Cr)
  -> normalise Y to 0..1 and subtract 0.5 from Cb/Cr
  -> rows 20..22 -> 1x1 conv 3->24 + ReLU -> max over rows
  -> per-colour column attention (softmax tau=2, soft-argmax X) -> offsets
  -> per-colour presence from attention-weighted pooled column features

`ColorHeadOutput` returns 6 offsets in [-1, 1] and 6 probabilities matching
`nya.vision.LINE_COLORS`.  The weights are a plain `.npz` artifact with no
PyTorch dependency at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vision import FRAME_H, FRAME_W, LINE_COLOR_COUNT, LINE_COLORS

DEFAULT_HEAD_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "vision" / "color_head_36x24.npz"
)


@dataclass(frozen=True)
class ColorHeadWeights:
    c1_w: np.ndarray
    c1_b: np.ndarray
    att_w: np.ndarray
    att_b: np.ndarray
    pres_w: np.ndarray
    pres_b: np.ndarray
    rows_start: int = 20
    rows_end: int = 23
    tau: float = 2.0
    frame_h: int = FRAME_H
    frame_w: int = FRAME_W
    colors: tuple[str, ...] = LINE_COLORS

    def validate(self) -> None:
        if self.c1_w.ndim != 2 or self.c1_w.shape[1] != 3:
            raise ValueError("c1_w must have shape [hidden, 3]")
        hidden = self.c1_w.shape[0]
        if hidden <= 0:
            raise ValueError("hidden must be positive")
        if self.c1_b.shape != (hidden,):
            raise ValueError("c1_b must have shape [hidden]")
        n_colors = len(self.colors)
        if self.att_w.shape != (n_colors, hidden) or self.pres_w.shape != (n_colors, hidden):
            raise ValueError("attention/presence weights have incompatible shape")
        if self.att_b.shape != (n_colors,) or self.pres_b.shape != (n_colors,):
            raise ValueError("attention/presence biases have incompatible shape")
        if not (0 <= int(self.rows_start) < int(self.rows_end) <= int(self.frame_h)):
            raise ValueError("row range is outside the frame")
        if self.frame_h <= 0 or self.frame_w <= 0:
            raise ValueError("frame size must be positive")
        if float(self.tau) <= 0.0:
            raise ValueError("tau must be positive")

    @property
    def hidden(self) -> int:
        return int(self.c1_w.shape[0])

    @property
    def macs(self) -> int:
        rows = int(self.rows_end) - int(self.rows_start)
        return int(
            3 * self.hidden * rows * int(self.frame_w)
            + self.hidden * int(self.frame_w) * len(self.colors) * 2
            + self.hidden * len(self.colors)
        )

    @property
    def params(self) -> int:
        return int(
            self.c1_w.size + self.c1_b.size
            + self.att_w.size + self.att_b.size
            + self.pres_w.size + self.pres_b.size
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_HEAD_PATH) -> "ColorHeadWeights":
        with np.load(Path(path), allow_pickle=False) as z:
            colors = tuple(str(c) for c in z["colors"].tolist())
            weights = cls(
                c1_w=np.asarray(z["c1_w"], dtype=np.float32),
                c1_b=np.asarray(z["c1_b"], dtype=np.float32),
                att_w=np.asarray(z["att_w"], dtype=np.float32),
                att_b=np.asarray(z["att_b"], dtype=np.float32),
                pres_w=np.asarray(z["pres_w"], dtype=np.float32),
                pres_b=np.asarray(z["pres_b"], dtype=np.float32),
                rows_start=int(np.asarray(z["rows_start"]).reshape(())),
                rows_end=int(np.asarray(z["rows_end"]).reshape(())),
                tau=float(np.asarray(z["tau"]).reshape(())),
                frame_h=int(np.asarray(z["frame_h"]).reshape(())),
                frame_w=int(np.asarray(z["frame_w"]).reshape(())),
                colors=colors,
            )
        weights.validate()
        return weights


@dataclass(frozen=True)
class ColorHeadOutput:
    offsets: np.ndarray       # (6,) in [-1, 1]
    probabilities: np.ndarray  # (6,) in [0, 1]
    colors: tuple[str, ...] = LINE_COLORS

    def for_color(self, color: str) -> tuple[float, float]:
        """(presence probability, offset) for one of the 6 line colours."""
        if color not in self.colors:
            raise ValueError(f"unknown line colour {color!r}")
        i = self.colors.index(color)
        return float(self.probabilities[i]), float(self.offsets[i])

    def best(self) -> tuple[str, float, float]:
        """(colour, presence probability, offset) with the highest presence."""
        i = int(np.argmax(self.probabilities))
        return self.colors[i], float(self.probabilities[i]), float(self.offsets[i])


class ColorHead:
    """Loads the numpy weights and runs inference on a 36x24 model YUV frame."""

    def __init__(self, weights: ColorHeadWeights | None = None,
                 path: str | Path = DEFAULT_HEAD_PATH) -> None:
        self.weights = weights if weights is not None else ColorHeadWeights.load(path)
        self.weights.validate()

    def forward(self, yuv: np.ndarray) -> ColorHeadOutput:
        w = self.weights
        arr = np.asarray(yuv)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("expected YUV array [H, W, 3]")
        if arr.shape[0] != w.frame_h or arr.shape[1] != w.frame_w:
            raise ValueError(
                f"expected {w.frame_h}x{w.frame_w} YUV frame, got {arr.shape[:2]}"
            )
        x = arr.astype(np.float32) / 255.0
        x[..., 1:] -= 0.5
        rows = x[int(w.rows_start):int(w.rows_end)]
        # 1x1 conv over the lower band, ReLU, max over rows -> [W, hidden]
        feat = np.einsum("hwc,oc->hwo", rows, w.c1_w) + w.c1_b
        feat = np.maximum(feat, 0.0)
        col = feat.max(axis=0)  # [W, hidden]
        # attention logits per colour/column -> softmax over columns -> soft-argmax
        logits = col @ w.att_w.T + w.att_b  # [W, C]
        logits = logits.T * float(w.tau)    # [C, W]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        att = exp / exp.sum(axis=1, keepdims=True)
        width = int(w.frame_w)
        centers = ((np.arange(width, dtype=np.float32) + 0.5) / float(width))
        offsets = (att * centers[None, :]).sum(axis=1) * 2.0 - 1.0
        pooled = att @ col  # [C, W] @ [W, hidden] -> [C, hidden]
        plog = (pooled * w.pres_w).sum(axis=1) + w.pres_b  # [C]
        probs = 1.0 / (1.0 + np.exp(-plog.astype(np.float64)))
        return ColorHeadOutput(
            offsets=offsets.astype(np.float32),
            probabilities=probs.astype(np.float32),
            colors=w.colors,
        )

    def __call__(self, yuv: np.ndarray) -> ColorHeadOutput:
        return self.forward(yuv)


__all__ = [
    "ColorHead",
    "ColorHeadOutput",
    "ColorHeadWeights",
    "DEFAULT_HEAD_PATH",
    "LINE_COLOR_COUNT",
]
