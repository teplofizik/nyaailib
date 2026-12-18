"""Synthetic scenarios for M2 (sensors + synthetic perception channels).

No camera yet: vision.zone{i}.interest/size channels are scripted here, so the
same default psyche can be exercised end to end. In M3 these channels will be
fed by the vision model instead.

Each scenario provides normalized sensor slot values + validity masks (see
sensor_teacher.py), raw.tilt / raw.freefall, and 3x3 zone channels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sensor_teacher import (
    SENSOR_SLOT_COUNT,
    pack_inputs,
    normalize_temperature,
)


def ramp_between(t: np.ndarray, t0: float, t1: float, v0: float, v1: float) -> np.ndarray:
    """v0 before t0, linear to v1 at t1, v1 after t1."""
    u = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return v0 + (v1 - v0) * u


def pulse(t: np.ndarray, t0: float, t1: float, amp: float = 1.0, edge: float = 0.0) -> np.ndarray:
    """Rectangular pulse on [t0, t1] with optional linear edges."""
    if edge <= 0.0:
        return amp * ((t >= t0) & (t < t1)).astype(np.float64)
    rise = np.clip((t - t0) / edge, 0.0, 1.0)
    fall = np.clip((t1 - t) / edge, 0.0, 1.0)
    return amp * np.clip(np.minimum(rise, fall), 0.0, 1.0)


def exp_decay(t: np.ndarray, t0: float, amp: float, tau: float) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    m = t >= t0
    out[m] = amp * np.exp(-(t[m] - t0) / tau)
    return out


@dataclass
class Scenario:
    name: str
    description: str
    dt: float
    time: np.ndarray
    sensor_values: np.ndarray  # [steps, 7] normalized real values in [0, 1]
    sensor_mask: np.ndarray    # [steps, 7] float: 1.0 present, 0.0 missing
    raw_tilt: np.ndarray       # [steps]
    raw_freefall: np.ndarray   # [steps]
    zone_interest: np.ndarray  # [steps, 9]
    zone_size: np.ndarray      # [steps, 9]

    @property
    def steps(self) -> int:
        return int(self.time.shape[0])

    def packed_sensor_inputs(self) -> np.ndarray:
        """[steps, 14] real inputs for the sensor model (missing values zeroed)."""
        return pack_inputs(self.sensor_values, self.sensor_mask, zero_missing=True)


class ScenarioBuilder:
    def __init__(self, duration: float, dt: float = 0.05) -> None:
        self.dt = float(dt)
        self.t = np.arange(0.0, duration + 0.5 * self.dt, self.dt)
        n = self.t.shape[0]
        self.battery = np.ones(n, dtype=np.float64)
        self.temp_c = np.full(n, 22.0, dtype=np.float64)
        self.tilt_deg = np.zeros(n, dtype=np.float64)
        self.shake = np.zeros(n, dtype=np.float64)
        self.impact = np.zeros(n, dtype=np.float64)
        self.freefall = np.zeros(n, dtype=np.float64)
        self.mask = np.ones((n, SENSOR_SLOT_COUNT), dtype=bool)
        self.zone_interest = np.zeros((n, 9), dtype=np.float64)
        self.zone_size = np.zeros((n, 9), dtype=np.float64)

    def finalize(self, name: str, description: str = "") -> Scenario:
        tilt_n = np.clip(self.tilt_deg / 180.0, 0.0, 1.0)
        upside = (tilt_n >= (120.0 / 180.0)).astype(np.float64)
        temp_n = normalize_temperature(self.temp_c)
        values = np.stack(
            [
                np.clip(self.battery, 0.0, 1.0),
                temp_n,
                tilt_n,
                upside,
                np.clip(self.shake, 0.0, 1.0),
                np.clip(self.impact, 0.0, 1.0),
                np.clip(self.freefall, 0.0, 1.0),
            ],
            axis=1,
        ).astype(np.float64)
        mask = self.mask.astype(np.float64)
        return Scenario(
            name=name,
            description=description,
            dt=self.dt,
            time=self.t.copy(),
            sensor_values=values,
            sensor_mask=mask,
            raw_tilt=tilt_n.astype(np.float32),
            raw_freefall=values[:, 6].astype(np.float32),
            zone_interest=np.clip(self.zone_interest, 0.0, 1.0).astype(np.float32),
            zone_size=np.clip(self.zone_size, 0.0, 1.0).astype(np.float32),
        )


def scenario_calm(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(4.0, dt)
    b.temp_c[:] = 22.0
    b.battery[:] = 1.0
    return b.finalize("calm", "Comfortable robot, nothing happens; boredom slowly grows.")


def scenario_cold_drain(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(12.0, dt)
    t = b.t
    b.temp_c[:] = ramp_between(t, 1.0, 5.0, 22.0, -10.0)
    b.battery[:] = ramp_between(t, 1.0, 11.0, 1.0, 0.05)
    # Temperature sensor drops out between 8 and 10 s (mask test).
    b.mask[(t >= 8.0) & (t < 10.0), 1] = False
    return b.finalize(
        "cold_drain",
        "Freezing + draining battery; temperature sensor missing for 2 seconds.",
    )


def scenario_overheat(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(8.0, dt)
    t = b.t
    b.temp_c[:] = ramp_between(t, 1.0, 4.0, 22.0, 50.0)
    b.battery[:] = 0.85
    return b.finalize("overheat", "Temperature rises from 22 to 50 C.")


def scenario_shake_and_tip(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(10.0, dt)
    t = b.t
    b.shake[:] = pulse(t, 1.5, 2.8, amp=0.85, edge=0.1)
    up = ramp_between(t, 4.0, 5.0, 0.0, 165.0)
    down = ramp_between(t, 7.0, 8.0, 0.0, 165.0)
    b.tilt_deg[:] = up - down
    b.shake += pulse(t, 7.7, 8.4, amp=0.4, edge=0.1)
    return b.finalize(
        "shake_and_tip",
        "Shaken, then tipped over to 165 deg for ~2 s, then righted.",
    )


def scenario_impact(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(6.0, dt)
    t = b.t
    b.impact[:] = exp_decay(t, 2.0, 0.95, tau=0.35)
    b.shake[:] = exp_decay(t, 2.0, 0.5, tau=0.6)
    return b.finalize("impact", "Sudden impact at t=2 s with decaying aftershock.")


def scenario_freefall(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(6.0, dt)
    t = b.t
    b.freefall[:] = pulse(t, 1.5, 2.0, amp=1.0, edge=0.02)
    b.impact[:] = exp_decay(t, 2.0, 0.8, tau=0.3)
    b.shake[:] = exp_decay(t, 2.0, 0.6, tau=0.5)
    return b.finalize("freefall", "Half a second of free fall followed by landing.")


def scenario_looming_habituation(dt: float = 0.05) -> Scenario:
    b = ScenarioBuilder(12.0, dt)
    t = b.t
    # Center zone (index 4): sticker approaches over 1.5 s, then stays visible.
    vis = pulse(t, 1.0, 8.0, amp=1.0, edge=0.1)
    grow = ramp_between(t, 1.0, 2.5, 0.1, 0.9)
    b.zone_size[:, 4] = vis * grow
    b.zone_interest[:, 4] = 0.9 * vis
    # After a pause, something appears in zone 1 (novelty).
    vis2 = pulse(t, 9.0, 12.5, amp=1.0, edge=0.1)
    b.zone_interest[:, 1] = 0.85 * vis2
    b.zone_size[:, 1] = 0.5 * vis2
    return b.finalize(
        "looming_habituation",
        "Object approaches in center zone, stays 6.5 s (habituation), then a new object appears in zone 1.",
    )


_SCENARIO_FUNCS = {
    "calm": scenario_calm,
    "cold_drain": scenario_cold_drain,
    "overheat": scenario_overheat,
    "shake_and_tip": scenario_shake_and_tip,
    "impact": scenario_impact,
    "freefall": scenario_freefall,
    "looming_habituation": scenario_looming_habituation,
}
SCENARIO_NAMES = tuple(_SCENARIO_FUNCS)


def make_scenario(name: str, dt: float = 0.05) -> Scenario:
    try:
        fn = _SCENARIO_FUNCS[name]
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; available: {', '.join(SCENARIO_NAMES)}") from None
    return fn(dt)


def all_scenarios(dt: float = 0.05) -> list[Scenario]:
    return [fn(dt) for fn in _SCENARIO_FUNCS.values()]
