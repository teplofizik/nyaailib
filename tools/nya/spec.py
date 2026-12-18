"""High-level model specification (what a user/training script builds)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quant import AffineQuant

ACTIVATIONS = ("relu", "relu6", "sigmoid", "tanh")


@dataclass
class DenseLayer:
    """Fully connected layer followed by no activation (linear part only).

    weights: int8 [out_features, in_features]
    weight_scales: positive floats [out_features], per output channel
    bias: optional int32 [out_features], quantized with
          input_scale * weight_scale[k]
    weight_zero_points: optional int32 [out_features] in [-128, 127]
    output_q: quantization grid of the layer output (before any activation)
    """

    weights: np.ndarray
    weight_scales: np.ndarray
    output_q: AffineQuant
    bias: np.ndarray | None = None
    weight_zero_points: np.ndarray | None = None


@dataclass
class ActivationLayer:
    """Activation op. kind is one of relu, relu6, sigmoid, tanh.

    For relu/relu6 output_q must equal the input quantization grid.
    For sigmoid/tanh output_q may be any u8/s8 grid; a LUT is built per node.
    """

    kind: str
    output_q: AffineQuant


Layer = DenseLayer | ActivationLayer


@dataclass
class ModelSpec:
    name: str
    input_q: AffineQuant
    layers: list[Layer]
