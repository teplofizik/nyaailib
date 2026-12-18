"""Default psyche graph and character presets (the M2 reference psyche).

External inputs:
  sensor.cold, sensor.hot, sensor.energy, sensor.pain, sensor.discomfort
      - outputs of the sensor_affect model (0..1);
  raw.tilt, raw.freefall
      - normalized raw sensor features supplied directly by the adapter;
  vision.zone0..8.interest, vision.zone{i}.size
      - outputs of the future vision model (M3); zeros/absent zones mean
        "no visual stimulus".

Final (named) channels of interest:
  fear, pain, comfort, energy, boredom, interest, interest.zone0..8
  (plus every intermediate channel, accessible by its generated macro).
"""

from __future__ import annotations

from nya import PsycheBuilder, compile_psyche

ZONE_COUNT = 9
ZONE_INDICES = tuple(range(ZONE_COUNT))

SENSOR_INPUTS = (
    "sensor.cold",
    "sensor.hot",
    "sensor.energy",
    "sensor.pain",
    "sensor.discomfort",
)
RAW_INPUTS = ("raw.tilt", "raw.freefall")


def zone_channels() -> list[str]:
    names: list[str] = []
    for i in ZONE_INDICES:
        names.append(f"vision.zone{i}.interest")
        names.append(f"vision.zone{i}.size")
    return names


def default_inputs() -> list[str]:
    return list(SENSOR_INPUTS) + list(RAW_INPUTS) + zone_channels()


DEFAULT_TRAITS: dict[str, float] = {
    "bravery": 0.5,
    "curiosity": 0.5,
    "pain_tolerance": 0.5,
    "sensitivity": 0.5,
}

DEFAULT_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {"bravery": 0.5, "curiosity": 0.5, "pain_tolerance": 0.5, "sensitivity": 0.5},
    "brave": {"bravery": 0.9, "curiosity": 0.5, "pain_tolerance": 0.8, "sensitivity": 0.45},
    "coward": {"bravery": 0.1, "curiosity": 0.4, "pain_tolerance": 0.4, "sensitivity": 0.8},
    "curious": {"bravery": 0.55, "curiosity": 0.95, "pain_tolerance": 0.5, "sensitivity": 0.5},
    "sensitive": {"bravery": 0.3, "curiosity": 0.45, "pain_tolerance": 0.25, "sensitivity": 0.9},
    "stoic": {"bravery": 0.8, "curiosity": 0.3, "pain_tolerance": 0.95, "sensitivity": 0.2},
}

OUTPUT_CHANNELS = (
    "fear",
    "pain",
    "comfort",
    "energy",
    "boredom",
    "interest",
    *(f"interest.zone{i}" for i in ZONE_INDICES),
)


def build_psyche_builder() -> PsycheBuilder:
    b = PsycheBuilder(
        "default_psyche",
        inputs=default_inputs(),
        traits=DEFAULT_TRAITS,
    )
    zones = list(ZONE_INDICES)

    # --- character gains: traits are just channels ------------------------
    b.linear("g.fear", ["trait.bravery"], weights=[-0.8], bias=1.25)
    b.linear("g.interest", ["trait.curiosity"], weights=[1.0], bias=0.5)
    b.linear("g.pain", ["trait.pain_tolerance"], weights=[-0.9], bias=1.3)
    b.linear("g.sense", ["trait.sensitivity"], weights=[1.0], bias=0.5)

    # --- looming: a zone's blob size grows -> object approaches -----------
    for i in zones:
        b.derivative(f"loom.zone{i}", f"vision.zone{i}.size", tau=0.4)
    b.reduce_max("loom.max", [f"loom.zone{i}" for i in zones])
    b.clamp01("loom", "loom.max")

    # --- fear --------------------------------------------------------------
    b.threshold("tilt.fear", "raw.tilt", center=0.55, width=0.25)
    b.max("fear.stim", ["loom", "raw.freefall", "tilt.fear"])
    b.linear(
        "fear.drive.raw",
        ["fear.stim", "sensor.pain", "sensor.discomfort"],
        weights=[1.0, 0.6, 0.5],
        bias=0.0,
    )
    b.clamp01("fear.drive", "fear.drive.raw")
    b.product("fear.scaled", ["fear.drive", "g.fear"])
    b.clamp01("fear.target", "fear.scaled")
    b.leaky("fear", "fear.target", tau_rise=0.25, tau_fall=2.5)

    # --- pain: fast rise, slower fade --------------------------------------
    b.product("pain.scaled", ["sensor.pain", "g.pain"])
    b.clamp01("pain.target", "pain.scaled")
    b.leaky("pain", "pain.target", tau_rise=0.08, tau_fall=1.5)

    # --- comfort: thermal discomfort, shaking, pain and fear reduce it -----
    b.max("thermal", ["sensor.cold", "sensor.hot"])
    b.product("thermal.scaled", ["thermal", "g.sense"])
    b.clamp01("thermal.s", "thermal.scaled")
    b.linear(
        "comfort.raw",
        ["thermal.s", "sensor.discomfort", "pain", "fear"],
        weights=[-0.8, -0.4, -0.4, -0.2],
        bias=1.0,
    )
    b.clamp01("comfort", "comfort.raw")

    # --- fatigue builds under stress and drains energy ---------------------
    b.linear(
        "fatigue.drive.raw",
        ["fear", "pain", "sensor.discomfort"],
        weights=[0.4, 0.6, 0.3],
        bias=0.0,
    )
    b.clamp01("fatigue.drive", "fatigue.drive.raw")
    b.leaky("fatigue", "fatigue.drive", tau_rise=6.0, tau_fall=20.0)
    b.linear("energy.raw", ["sensor.energy", "fatigue"], weights=[1.0, -0.4], bias=0.0)
    b.clamp01("energy", "energy.raw")

    # --- interest: per-zone habituation, scaled by curiosity ---------------
    for i in zones:
        b.habituation(f"hab.zone{i}", f"vision.zone{i}.interest", tau_adapt=4.0, tau_recover=3.0)
    for i in zones:
        b.product(f"interest.scaled{i}", [f"hab.zone{i}", "g.interest"])
        b.clamp01(f"interest.zone{i}", f"interest.scaled{i}")
    b.reduce_max("interest", [f"interest.zone{i}" for i in zones])

    # --- boredom: grows when there is no interest, drops when engaged ------
    b.linear("boredom.drive.raw", ["interest"], weights=[-2.0], bias=1.0)
    b.clamp01("boredom.drive", "boredom.drive.raw")
    b.leaky("boredom", "boredom.drive", tau_rise=8.0, tau_fall=0.6)

    return b


def compile_default_psyche():
    return compile_psyche(build_psyche_builder(), presets=DEFAULT_PRESETS)
