import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from default_psyche import (
    DEFAULT_PRESETS,
    OUTPUT_CHANNELS,
    compile_default_psyche,
)
from nya import compile_model, emit_c_psyche
from nya.model_io import load_model_spec
from nya.pipeline import run_scenario
from nya.scenarios import SCENARIO_NAMES, all_scenarios, make_scenario

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
SENSOR_SPEC = REPO_ROOT / "models" / "sensor" / "sensor_affect_spec.npz"


@pytest.fixture(scope="module")
def env():
    sensor_model = compile_model(load_model_spec(SENSOR_SPEC))
    psyche = compile_default_psyche()
    return sensor_model, psyche


def _run(env, scenario_name, preset="neutral", record=None):
    sensor_model, psyche = env
    scenario = make_scenario(scenario_name)
    names = record or ["fear", "pain", "comfort", "energy", "boredom", "interest"]
    return scenario, run_scenario(scenario, sensor_model, psyche, preset=preset, record=names)


def _at(res, scenario, ch, seconds):
    i = min(scenario.steps - 1, int(round(seconds / scenario.dt)))
    return float(res.channels[ch][i])


def test_default_psyche_structure(env):
    _, psyche = env
    assert psyche.name == "default_psyche"
    assert psyche.channel_count == 97
    assert len(psyche.blocks) == 68
    assert psyche.state_size == 31
    assert psyche.nn_arena_bytes == 0
    assert psyche.trait_names == ("bravery", "curiosity", "pain_tolerance", "sensitivity")
    assert list(psyche.presets.keys()) == [
        "neutral",
        "brave",
        "coward",
        "curious",
        "sensitive",
        "stoic",
    ]
    for name in OUTPUT_CHANNELS:
        assert name in psyche.channels
    assert len(set(psyche.channels)) == psyche.channel_count
    assert all(0.0 <= v <= 1.0 for v in DEFAULT_PRESETS["brave"].values())


def test_generated_default_psyche_is_fresh(env):
    _, psyche = env
    header, source = emit_c_psyche(psyche)
    assert (REPO_ROOT / "models" / "psyche" / "default_psyche.h").read_text(encoding="utf-8") == header
    assert (REPO_ROOT / "models" / "psyche" / "default_psyche.c").read_text(encoding="utf-8") == source


def test_scenarios_basic_properties():
    assert len(SCENARIO_NAMES) >= 7
    scenarios = all_scenarios(0.05)
    for sc in scenarios:
        assert sc.steps > 50
        assert sc.sensor_values.shape == (sc.steps, 7)
        assert sc.sensor_mask.shape == (sc.steps, 7)
        assert sc.raw_tilt.shape == (sc.steps,)
        assert sc.raw_freefall.shape == (sc.steps,)
        assert sc.zone_interest.shape == (sc.steps, 9)
        assert sc.zone_size.shape == (sc.steps, 9)
        assert np.all((sc.sensor_values >= 0.0) & (sc.sensor_values <= 1.0))
        assert np.all((sc.sensor_mask == 0.0) | (sc.sensor_mask == 1.0))
        assert np.all((sc.zone_interest >= 0.0) & (sc.zone_interest <= 1.0))
        packed = sc.packed_sensor_inputs()
        assert packed.shape == (sc.steps, 14)
        # missing values are zeroed in the packed input
        missing = sc.sensor_mask == 0.0
        assert np.all(packed[:, :7][missing] == 0.0)
    with pytest.raises(ValueError):
        make_scenario("does_not_exist")


def test_calm_scenario(env):
    sc, res = _run(env, "calm")
    assert float(res.channels["fear"].max()) < 0.03
    assert float(res.channels["pain"].max()) < 0.03
    assert float(res.channels["comfort"].min()) > 0.95
    assert float(res.channels["energy"].min()) > 0.98
    assert float(res.channels["interest"].max()) == 0.0
    assert float(res.channels["boredom"][-1]) > 0.25


def test_cold_drain_and_missing_temperature(env):
    sc, res = _run(env, "cold_drain")
    sensor = res.sensor_outputs
    cold = sensor[:, 0]
    energy = sensor[:, 2]
    # cold reaches saturation before dropout, drops to ~0 while sensor missing,
    # and returns after the sensor comes back
    assert cold[int(round(6.0 / sc.dt))] > 0.8
    assert cold[int(round(8.5 / sc.dt))] < 0.2
    assert cold[int(round(9.5 / sc.dt))] < 0.2
    assert cold[int(round(11.0 / sc.dt))] > 0.8
    assert energy[-1] < 0.1
    assert float(res.channels["energy"][-1]) < 0.1
    assert float(res.channels["comfort"].min()) < 0.5
    assert float(res.channels["fear"].max()) < 0.08
    assert float(res.channels["pain"].max()) < 0.08


def test_overheat_scenario(env):
    sc, res = _run(env, "overheat")
    assert float(res.sensor_outputs[:, 1].max()) > 0.8
    assert float(res.channels["comfort"].min()) < 0.35
    assert float(res.channels["fear"].max()) < 0.08
    assert float(res.channels["energy"].min()) > 0.95


def test_shake_and_tip_scenario(env):
    sc, res = _run(env, "shake_and_tip")
    fear = res.channels["fear"]
    pain = res.channels["pain"]
    assert float(fear.max()) > 0.5
    assert float(pain.max()) > 0.2
    assert float(res.channels["comfort"].min()) < 0.7
    assert float(res.channels["energy"][-1]) < 0.95
    # fear is still elevated right after being righted, but decays afterwards
    assert float(fear[-1]) < 0.6 * float(fear.max())


def test_impact_scenario(env):
    sc, res = _run(env, "impact")
    pain = res.channels["pain"]
    assert float(pain.max()) > 0.35
    assert _at(res, sc, "pain", 2.1) > 0.3
    assert _at(res, sc, "pain", 5.5) < 0.2
    assert float(res.channels["fear"].max()) > 0.15
    assert float(res.channels["comfort"].min()) < 0.85


def test_freefall_scenario(env):
    sc, res = _run(env, "freefall")
    fear = res.channels["fear"]
    assert float(fear.max()) > 0.5
    assert float(fear[-1]) < 0.35 * float(fear.max())
    assert float(res.channels["pain"].max()) > 0.2


def test_looming_habituation_and_novelty(env):
    sc, res = _run(
        env,
        "looming_habituation",
        record=["fear", "pain", "comfort", "energy", "boredom", "interest", "interest.zone4", "interest.zone1"],
    )
    z4 = res.channels["interest.zone4"]
    z1 = res.channels["interest.zone1"]
    early = _at(res, sc, "interest.zone4", 2.5)
    late = _at(res, sc, "interest.zone4", 7.5)
    assert early > 0.5
    assert late < 0.5 * early  # habituation while the object stays
    assert _at(res, sc, "interest.zone1", 10.0) > 0.5  # novelty in a fresh zone
    assert float(z4.min()) == 0.0 and float(z1[: int(8.5 / sc.dt)].max()) == 0.0
    fear = res.channels["fear"]
    news_window = fear[: int(8.5 / sc.dt)]  # before the zone-1 novelty startle
    assert float(news_window.max()) > 0.3
    peak_idx = int(np.argmax(news_window))
    assert 1.0 / sc.dt <= peak_idx <= 3.0 / sc.dt
    # after growth stops in the center zone, fear decays even though interest remains
    assert _at(res, sc, "fear", 5.0) < 0.6 * float(news_window.max())
    # boredom builds while unoccupied, drops when novel interest appears
    assert _at(res, sc, "boredom", 8.5) > 0.15
    assert _at(res, sc, "boredom", 11.9) < 0.1
    assert float(res.channels["pain"].max()) < 0.08


def test_preset_effects(env):
    _, n = _run(env, "shake_and_tip", preset="neutral")
    _, brave = _run(env, "shake_and_tip", preset="brave")
    _, coward = _run(env, "shake_and_tip", preset="coward")
    _, stoic = _run(env, "shake_and_tip", preset="stoic")
    assert float(brave.channels["fear"].max()) < float(n.channels["fear"].max()) - 0.05
    assert float(coward.channels["fear"].max()) > float(n.channels["fear"].max()) + 0.05
    assert float(stoic.channels["pain"].max()) < float(n.channels["pain"].max()) - 0.05

    _, n2 = _run(env, "looming_habituation", preset="neutral")
    _, curious = _run(env, "looming_habituation", preset="curious")
    assert float(curious.channels["interest"].max()) > float(n2.channels["interest"].max()) + 0.05

    _, n3 = _run(env, "cold_drain", preset="neutral")
    _, stoic3 = _run(env, "cold_drain", preset="stoic")
    assert float(stoic3.channels["comfort"].min()) > float(n3.channels["comfort"].min()) + 0.05


def test_simulate_cli_and_plots(tmp_path):
    out_dir = tmp_path / "plots"
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "simulate.py"),
        "--sensor-spec",
        str(SENSOR_SPEC),
        "--scenario",
        "impact",
        "--scenario",
        "looming_habituation",
        "--plot-dir",
        str(out_dir),
        "--compare-presets",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert "impact" in proc.stdout and "looming_habituation" in proc.stdout
    for fname in (
        "impact_neutral.png",
        "looming_habituation_neutral.png",
        "preset_comparison.png",
    ):
        path = out_dir / fname
        assert path.is_file() and path.stat().st_size > 1000
