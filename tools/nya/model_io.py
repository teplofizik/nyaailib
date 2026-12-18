"""Serialization of quantized ModelSpec objects (.npz).

A saved artifact is a self-contained quantized model specification: quantized
weights, per-channel scales, int32 biases, activation grids. Loading it does
not require PyTorch/training code, so tools and tests can compile/simulate or
re-export the model from the artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .errors import ModelError
from .quant import AffineQuant
from .spec import ActivationLayer, DenseLayer, ModelSpec


def _q_to_json(q: AffineQuant) -> list:
    return [q.dtype, float(q.scale), int(q.zero_point)]


def _q_from_json(obj) -> AffineQuant:
    if not isinstance(obj, list) or len(obj) != 3:
        raise ModelError("bad quant params in model artifact")
    return AffineQuant(str(obj[0]), float(obj[1]), int(obj[2]))


def save_model_spec(spec: ModelSpec, path: str | Path) -> Path:
    if not isinstance(spec, ModelSpec):
        raise ModelError("expected ModelSpec")
    meta = {
        "format": "nya-model-spec-v1",
        "name": spec.name,
        "input_q": _q_to_json(spec.input_q),
        "layers": [],
    }
    arrays: dict[str, np.ndarray] = {}
    for i, layer in enumerate(spec.layers):
        if isinstance(layer, DenseLayer):
            entry = {
                "type": "dense",
                "weights": f"l{i}_weights",
                "weight_scales": f"l{i}_scales",
                "output_q": _q_to_json(layer.output_q),
                "has_bias": layer.bias is not None,
                "has_wzp": layer.weight_zero_points is not None,
            }
            arrays[entry["weights"]] = np.asarray(layer.weights, dtype=np.int8)
            arrays[entry["weight_scales"]] = np.asarray(layer.weight_scales, dtype=np.float64)
            if layer.bias is not None:
                entry["bias"] = f"l{i}_bias"
                arrays[entry["bias"]] = np.asarray(layer.bias, dtype=np.int32)
            if layer.weight_zero_points is not None:
                entry["wzp"] = f"l{i}_wzp"
                arrays[entry["wzp"]] = np.asarray(layer.weight_zero_points, dtype=np.int32)
        elif isinstance(layer, ActivationLayer):
            entry = {
                "type": "activation",
                "kind": layer.kind,
                "output_q": _q_to_json(layer.output_q),
            }
        else:
            raise ModelError(f"unsupported layer type {type(layer).__name__}")
        meta["layers"].append(entry)
    arrays["__meta__"] = np.array(json.dumps(meta))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    return out


def load_model_spec(path: str | Path) -> ModelSpec:
    src = Path(path)
    with np.load(src, allow_pickle=False) as z:
        if "__meta__" not in z.files:
            raise ModelError("model artifact has no __meta__")
        meta = json.loads(str(z["__meta__"]))
        if meta.get("format") != "nya-model-spec-v1":
            raise ModelError("unsupported model artifact format")
        layers = []
        for entry in meta["layers"]:
            ltype = entry.get("type")
            if ltype == "dense":
                weights = np.array(z[entry["weights"]], dtype=np.int8, copy=True)
                scales = np.array(z[entry["weight_scales"]], dtype=np.float64, copy=True)
                bias = (
                    np.array(z[entry["bias"]], dtype=np.int32, copy=True)
                    if entry.get("has_bias")
                    else None
                )
                wzp = (
                    np.array(z[entry["wzp"]], dtype=np.int32, copy=True)
                    if entry.get("has_wzp")
                    else None
                )
                layers.append(
                    DenseLayer(
                        weights=weights,
                        weight_scales=scales,
                        output_q=_q_from_json(entry["output_q"]),
                        bias=bias,
                        weight_zero_points=wzp,
                    )
                )
            elif ltype == "activation":
                layers.append(
                    ActivationLayer(
                        kind=str(entry["kind"]),
                        output_q=_q_from_json(entry["output_q"]),
                    )
                )
            else:
                raise ModelError(f"unknown layer type {ltype!r} in model artifact")
    return ModelSpec(
        name=str(meta["name"]),
        input_q=_q_from_json(meta["input_q"]),
        layers=layers,
    )
