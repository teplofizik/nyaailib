"""Runtime pipeline helper: scenario -> sensor model -> psyche channels -> psyche.

Mirrors what the C firmware will do each tick (perception models first, then
psyche step), using the bit-exact integer simulator for the sensor model and
the f32 simulator for the psyche.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .compiler import CompiledModel
from .color import color_channels
from .errors import ModelError
from .psyche import CompiledPsyche
from .quant import dequantize, quantize
from .scenarios import Scenario
from .sensor_teacher import (
    SENSOR_INPUT_COUNT,
    SENSOR_OUTPUTS,
    SENSOR_SLOT_COUNT,
    normalize_temperature,
    pack_inputs,
)
from .vision import (
    FRAME_CHANNELS,
    FRAME_H,
    FRAME_W,
    OUTPUT_ZONES_START,
    VISION_OUTPUT_COUNT,
    ZONE_COUNT,
)


@dataclass
class PipelineResult:
    scenario: str
    preset: str | None
    dt: float
    time: np.ndarray
    sensor_inputs_q: np.ndarray   # [steps, 14] u8
    sensor_outputs_q: np.ndarray  # [steps, 5] u8
    sensor_outputs: np.ndarray    # [steps, 5] float32 (dequantized)
    channels: dict[str, np.ndarray]


def validate_sensor_model(sensor_model: CompiledModel) -> None:
    if not isinstance(sensor_model, CompiledModel):
        raise ModelError("sensor_model must be a CompiledModel")
    if sensor_model.input_count != SENSOR_INPUT_COUNT:
        raise ModelError(
            f"sensor model expects {SENSOR_INPUT_COUNT} inputs, got {sensor_model.input_count}"
        )
    if sensor_model.output_count != len(SENSOR_OUTPUTS):
        raise ModelError(
            f"sensor model must have {len(SENSOR_OUTPUTS)} outputs, got {sensor_model.output_count}"
        )


def run_scenario(
    scenario: Scenario,
    sensor_model: CompiledModel,
    psyche: CompiledPsyche,
    *,
    preset: str | None = "neutral",
    record: Sequence[str] | None = None,
) -> PipelineResult:
    validate_sensor_model(sensor_model)
    steps = scenario.steps
    packed = scenario.packed_sensor_inputs()
    sensor_inputs_q = quantize(packed, sensor_model.input_q)
    sensor_outputs_q = np.stack([sensor_model.simulate(row) for row in sensor_inputs_q])
    sensor_outputs = dequantize(sensor_outputs_q, sensor_model.output_q)

    inputs: dict[str, np.ndarray] = {}
    for i, name in enumerate(SENSOR_OUTPUTS):
        ch = f"sensor.{name}"
        if ch in psyche.inputs:
            inputs[ch] = sensor_outputs[:, i]
    if "raw.tilt" in psyche.inputs:
        inputs["raw.tilt"] = scenario.raw_tilt
    if "raw.freefall" in psyche.inputs:
        inputs["raw.freefall"] = scenario.raw_freefall
    for zi in range(ZONE_COUNT):
        ch_int = f"vision.zone{zi}.interest"
        ch_size = f"vision.zone{zi}.size"
        if ch_int in psyche.inputs:
            inputs[ch_int] = scenario.zone_interest[:, zi]
        if ch_size in psyche.inputs:
            inputs[ch_size] = scenario.zone_size[:, zi]
    if not inputs:
        raise ModelError("scenario provides no channels consumed by this psyche")

    traces = psyche.simulate(inputs, scenario.dt, preset=preset, record=record)
    return PipelineResult(
        scenario=scenario.name,
        preset=preset,
        dt=scenario.dt,
        time=scenario.time,
        sensor_inputs_q=sensor_inputs_q,
        sensor_outputs_q=sensor_outputs_q,
        sensor_outputs=sensor_outputs,
        channels=traces,
    )


@dataclass
class VisionPipelineResult:
    preset: str | None
    dt: float
    vision_outputs_q: np.ndarray   # [steps, 26] u8
    sensor_inputs_q: np.ndarray    # [steps, 14] u8
    sensor_outputs_q: np.ndarray   # [steps, 5] u8
    sensor_outputs: np.ndarray     # [steps, 5] float32
    channels: dict[str, np.ndarray]


def validate_vision_model(vision_model: CompiledModel) -> None:
    if not isinstance(vision_model, CompiledModel):
        raise ModelError("vision_model must be a CompiledModel")
    if vision_model.input_shape != (FRAME_H, FRAME_W, FRAME_CHANNELS):
        raise ModelError(
            f"vision model input shape must be {(FRAME_H, FRAME_W, FRAME_CHANNELS)}, "
            f"got {vision_model.input_shape}"
        )
    if vision_model.output_count != VISION_OUTPUT_COUNT:
        raise ModelError(
            f"vision model must have {VISION_OUTPUT_COUNT} outputs, "
            f"got {vision_model.output_count}"
        )


def run_vision_sequence(
    frames,
    vision_model: CompiledModel,
    sensor_model: CompiledModel,
    psyche: CompiledPsyche,
    *,
    dt: float = 0.05,
    preset: str | None = "neutral",
    record: Sequence[str] | None = None,
    sensor_values=None,
    sensor_mask=None,
    raw_tilt=None,
    raw_freefall=None,
    vision_outputs_q=None,
) -> VisionPipelineResult:
    """Runs RGB/YUV frames -> vision model -> vision.zone channels -> psyche.

    frames: [steps, 24, 36, 3] u8 (Y, Cb, Cr). Sensor slots default to a
    comfortable robot (battery 1.0, 22 C, upright, still, all sensors present).
    """
    validate_vision_model(vision_model)
    validate_sensor_model(sensor_model)
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[1:] != (FRAME_H, FRAME_W, FRAME_CHANNELS):
        raise ModelError(
            f"frames must have shape [steps, {FRAME_H}, {FRAME_W}, {FRAME_CHANNELS}]"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise ModelError("frames must be an integer (u8) array")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
        raise ModelError("frame values must be in 0..255")
    arr = arr.astype(np.uint8, copy=False)
    steps = int(arr.shape[0])
    if steps == 0:
        raise ModelError("sequence needs at least one frame")

    if sensor_values is None:
        values = np.zeros((steps, SENSOR_SLOT_COUNT), dtype=np.float64)
        values[:, 0] = 1.0
        values[:, 1] = float(normalize_temperature(22.0))
    else:
        values = np.asarray(sensor_values, dtype=np.float64)
        if values.shape != (steps, SENSOR_SLOT_COUNT):
            raise ModelError(f"sensor_values must have shape [{steps}, {SENSOR_SLOT_COUNT}]")
    if sensor_mask is None:
        mask = np.ones((steps, SENSOR_SLOT_COUNT), dtype=bool)
    else:
        mask_arr = np.asarray(sensor_mask)
        if mask_arr.shape != (steps, SENSOR_SLOT_COUNT):
            raise ModelError(f"sensor_mask must have shape [{steps}, {SENSOR_SLOT_COUNT}]")
        mask = mask_arr > 0

    packed = pack_inputs(values, mask, zero_missing=True)
    sensor_inputs_q = quantize(packed, sensor_model.input_q)
    sensor_outputs_q = np.stack([sensor_model.simulate(row) for row in sensor_inputs_q])
    sensor_outputs = dequantize(sensor_outputs_q, sensor_model.output_q)

    if vision_outputs_q is None:
        vision_outputs_q = np.stack([vision_model.simulate(frame) for frame in arr])
    else:
        vout = np.asarray(vision_outputs_q)
        if vout.shape != (steps, VISION_OUTPUT_COUNT):
            raise ModelError(
                f"vision_outputs_q must have shape [{steps}, {VISION_OUTPUT_COUNT}]"
            )
        if not np.issubdtype(vout.dtype, np.integer):
            raise ModelError("vision_outputs_q must be an integer array")
        if vout.size and (int(vout.min()) < 0 or int(vout.max()) > 255):
            raise ModelError("vision_outputs_q values must be in 0..255")
        vision_outputs_q = vout.astype(np.uint8, copy=False)
    vreal = vision_outputs_q.astype(np.float32) / np.float32(255.0)

    inputs: dict[str, np.ndarray] = {}
    for i, name in enumerate(SENSOR_OUTPUTS):
        ch = f"sensor.{name}"
        if ch in psyche.inputs:
            inputs[ch] = sensor_outputs[:, i]
    if "raw.tilt" in psyche.inputs:
        inputs["raw.tilt"] = (
            np.zeros(steps, dtype=np.float32)
            if raw_tilt is None
            else np.asarray(raw_tilt, dtype=np.float32)
        )
    if "raw.freefall" in psyche.inputs:
        inputs["raw.freefall"] = (
            np.zeros(steps, dtype=np.float32)
            if raw_freefall is None
            else np.asarray(raw_freefall, dtype=np.float32)
        )
    for i in range(ZONE_COUNT):
        ch_int = f"vision.zone{i}.interest"
        ch_size = f"vision.zone{i}.size"
        if ch_int in psyche.inputs:
            inputs[ch_int] = vreal[:, OUTPUT_ZONES_START + 2 * i]
        if ch_size in psyche.inputs:
            inputs[ch_size] = vreal[:, OUTPUT_ZONES_START + 2 * i + 1]
    color_rows = [color_channels(frame) for frame in arr]
    if color_rows:
        for name in color_rows[0]:
            if name in psyche.inputs:
                inputs[name] = np.asarray(
                    [row[name] for row in color_rows], dtype=np.float32
                )
    if not inputs:
        raise ModelError("psyche consumes no channels produced by this pipeline")

    traces = psyche.simulate(inputs, dt, preset=preset, record=record)
    return VisionPipelineResult(
        preset=preset,
        dt=dt,
        vision_outputs_q=vision_outputs_q,
        sensor_inputs_q=sensor_inputs_q,
        sensor_outputs_q=sensor_outputs_q,
        sensor_outputs=sensor_outputs,
        channels=traces,
    )
