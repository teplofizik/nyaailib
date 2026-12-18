"""Sensor affect model contract: feature slots, input packing, teacher rules.

Input vector (14 real values on the model's u8 grid, scale 1/255, zp 0):
  [battery, temperature, tilt, upside_down, shake, impact, freefall,
   m_battery, m_temperature, m_tilt, m_upside_down, m_shake, m_impact, m_freefall]

  - The first 7 values are normalized to [0, 1]:
      battery      charge (0 empty .. 1 full)
      temperature  (-20..60 C) mapped to (0..1): (T + 20) / 80
      tilt         angle from vertical (0..180 deg) / 180
      upside_down  0 or 1
      shake        vibration/agitation energy 0..1
      impact       recent impact magnitude 0..1
      freefall     0 or 1
  - m_* are validity flags: 1.0 = sensor present, 0.0 = missing.
    Contract: for a missing sensor the value slot is 0.0.

Output vector (5 channels, 0..1):
  [cold, hot, energy, pain, discomfort]

Teacher behavior for missing sensors (the network learns this from the mask):
  - missing temperature -> cold = hot = 0;
  - missing battery     -> energy = 0.5 (neutral/unknown);
  - missing threat sensor contributes nothing to pain/discomfort.
"""

from __future__ import annotations

import numpy as np

SENSOR_SLOTS = (
    "battery",
    "temperature",
    "tilt",
    "upside_down",
    "shake",
    "impact",
    "freefall",
)
SENSOR_SLOT_COUNT = len(SENSOR_SLOTS)
SENSOR_INPUT_COUNT = 2 * SENSOR_SLOT_COUNT
SENSOR_OUTPUTS = ("cold", "hot", "energy", "pain", "discomfort")
SENSOR_OUTPUT_COUNT = len(SENSOR_OUTPUTS)

TEMP_MIN_C = -20.0
TEMP_MAX_C = 60.0
SENSOR_INPUT_SCALE = 1.0 / 255.0


def clip01(v):
    return np.clip(v, 0.0, 1.0)


def normalize_temperature(temp_c):
    return clip01((np.asarray(temp_c, dtype=np.float64) - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C))


def normalize_tilt_deg(tilt_deg):
    return clip01(np.asarray(tilt_deg, dtype=np.float64) / 180.0)


def pack_inputs(values, mask, *, zero_missing: bool = True) -> np.ndarray:
    """Packs 7 slot values and 7 validity flags into the 14-value input vector.

    values, mask: arrays [N, 7] or [7]. Returns float64 [N, 14] or [14].
    When zero_missing is True, values of missing slots are forced to 0.0
    (the adapter contract); training uses this to match inference.
    """
    v = np.asarray(values, dtype=np.float64)
    m = (np.asarray(mask) > 0).astype(np.float64)
    if v.shape != m.shape or v.ndim not in (1, 2) or v.shape[-1] != SENSOR_SLOT_COUNT:
        raise ValueError("values and mask must have shape [N, 7] or [7]")
    out = np.concatenate([v, m], axis=-1).copy()
    if zero_missing:
        out[..., :SENSOR_SLOT_COUNT] *= m
    return out


def teacher(values, mask) -> np.ndarray:
    """Reference affect teacher: (values, mask) -> [cold, hot, energy, pain, discomfort].

    values, mask: [N, 7] or [7]. Returns float64 [N, 5] or [5].
    """
    v = np.atleast_2d(np.asarray(values, dtype=np.float64))
    m = np.atleast_2d((np.asarray(mask) > 0).astype(np.float64))
    if v.shape[1] != SENSOR_SLOT_COUNT or m.shape != v.shape:
        raise ValueError("values and mask must have shape [N, 7] or [7]")
    if v.shape[0] != m.shape[0]:
        raise ValueError("values and mask must have the same number of rows")

    battery, temp_n, tilt, upside, shake, impact, freefall = (v[:, i] for i in range(7))
    mb = m[:, 0]
    mt = m[:, 1]
    mo = m[:, 2]
    mu = m[:, 3]
    ms = m[:, 4]
    mi = m[:, 5]
    mf = m[:, 6]

    temp_c = TEMP_MIN_C + (TEMP_MAX_C - TEMP_MIN_C) * temp_n
    cold = mt * clip01((15.0 - temp_c) / 20.0)
    hot = mt * clip01((temp_c - 32.0) / 15.0)
    energy = mb * clip01((battery - 0.1) / 0.5) + (1.0 - mb) * 0.5

    pain = clip01(
        mi * impact
        + ms * 0.6 * clip01((shake - 0.6) / 0.4)
        + mu * 0.5 * upside
    )
    discomfort = clip01(
        ms * 0.7 * clip01((shake - 0.15) / 0.85)
        + mo * 0.6 * clip01((tilt - 0.35) / 0.65)
        + mf * 0.4 * freefall
    )

    out = np.stack([cold, hot, energy, pain, discomfort], axis=1)
    if np.asarray(values).ndim == 1:
        return out[0]
    return out


def teacher_from_inputs(x14) -> np.ndarray:
    """Teacher applied to packed 14-value input vectors."""
    x = np.atleast_2d(np.asarray(x14, dtype=np.float64))
    if x.shape[1] != SENSOR_INPUT_COUNT:
        raise ValueError(f"expected {SENSOR_INPUT_COUNT} input values")
    values = x[:, :SENSOR_SLOT_COUNT]
    mask = x[:, SENSOR_SLOT_COUNT:] > 0.5
    out = teacher(values, mask)
    return out[0] if np.asarray(x14).ndim == 1 else out
