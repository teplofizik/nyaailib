#!/usr/bin/env python3
"""Runs M2 scenarios through sensor_affect -> default_psyche and prints/saves plots.

Examples:
  python tools/simulate.py
  python tools/simulate.py --scenario looming_habituation --preset brave
  python tools/simulate.py --plot-dir sim_out
  python tools/simulate.py --plot-dir sim_out --compare-presets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from default_psyche import DEFAULT_PRESETS, compile_default_psyche  # noqa: E402
from nya import compile_model  # noqa: E402
from nya.model_io import load_model_spec  # noqa: E402
from nya.pipeline import PipelineResult, run_scenario  # noqa: E402
from nya.scenarios import SCENARIO_NAMES, Scenario, all_scenarios, make_scenario  # noqa: E402
from nya.sensor_teacher import TEMP_MAX_C, TEMP_MIN_C  # noqa: E402

MAIN_CHANNELS = ["fear", "pain", "comfort", "energy", "boredom", "interest"]
COMPARE_SCENARIOS = ("shake_and_tip", "looming_habituation", "cold_drain")
COMPARE_CHANNELS = ("fear", "pain", "comfort", "interest")


def load_sensor_model(spec_path: Path):
    spec = load_model_spec(spec_path)
    if spec.name != "sensor_affect":
        raise SystemExit(f"unexpected sensor spec name: {spec.name}")
    return compile_model(spec)


def print_summary(res: PipelineResult, scenario: Scenario) -> None:
    tr = res.channels
    print(
        f"{res.scenario:22s} preset={str(res.preset):9s} steps={scenario.steps:3d} "
        f"max_fear={float(tr['fear'].max()):.3f} max_pain={float(tr['pain'].max()):.3f} "
        f"min_comfort={float(tr['comfort'].min()):.3f} "
        f"energy[{float(tr['energy'][0]):.2f}->{float(tr['energy'][-1]):.2f}] "
        f"max_interest={float(tr['interest'].max()):.3f} "
        f"end_boredom={float(tr['boredom'][-1]):.3f}"
    )


def plot_scenario(res: PipelineResult, scenario: Scenario, preset: str, out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    t = res.time
    sv = scenario.sensor_values
    temp_c = TEMP_MIN_C + (TEMP_MAX_C - TEMP_MIN_C) * sv[:, 1]
    tilt_deg = 180.0 * sv[:, 2]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax0, ax1, ax2 = axes
    ax0.plot(t, temp_c, label="temperature, C")
    ax0.plot(t, 100.0 * sv[:, 0], label="battery, %")
    ax0.plot(t, 180.0 * sv[:, 2], label="tilt, deg")
    ax0.plot(t, 100.0 * sv[:, 5], label="impact, %")
    ax0.plot(t, 100.0 * sv[:, 6], label="freefall, %")
    ax0.set_ylabel("inputs")
    ax0.set_title(f"{scenario.name} (preset: {preset})")
    ax0.legend(loc="upper right", ncol=3, fontsize=8)
    ax0.grid(alpha=0.3)

    ax1.plot(t, 100.0 * sv[:, 4], label="sensor.shake, %")
    ax1.plot(t, 100.0 * scenario.zone_interest.max(axis=1), label="max zone interest, %")
    ax1.plot(t, 100.0 * scenario.zone_size.max(axis=1), label="max zone size, %")
    ax1.set_ylabel("stimuli")
    ax1.legend(loc="upper right", ncol=3, fontsize=8)
    ax1.grid(alpha=0.3)

    for name in MAIN_CHANNELS:
        ax2.plot(t, res.channels[name], label=name)
    ax2.set_ylabel("affects")
    ax2.set_xlabel("time, s")
    ax2.set_ylim(-0.02, 1.02)
    ax2.legend(loc="upper right", ncol=3, fontsize=8)
    ax2.grid(alpha=0.3)

    path = out_dir / f"{scenario.name}_{preset}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_preset_comparison(
    sensor_model, psyche, dt: float, out_dir: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    presets = list(DEFAULT_PRESETS.keys())
    scenarios = [make_scenario(name, dt) for name in COMPARE_SCENARIOS]
    fig, axes = plt.subplots(
        len(scenarios), len(COMPARE_CHANNELS), figsize=(13, 8), sharex="col"
    )
    for row, scenario in enumerate(scenarios):
        for preset in presets:
            res = run_scenario(scenario, sensor_model, psyche, preset=preset, record=list(COMPARE_CHANNELS))
            for col, ch in enumerate(COMPARE_CHANNELS):
                ax = axes[row][col]
                ax.plot(res.time, res.channels[ch], label=preset, linewidth=1.2)
        for col, ch in enumerate(COMPARE_CHANNELS):
            ax = axes[row][col]
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(ch)
            if col == 0:
                ax.set_ylabel(scenario.name)
        axes[row][0].legend(fontsize=7, loc="best")
    fig.suptitle("Character presets: same events, different psyche")
    fig.tight_layout()
    path = out_dir / "preset_comparison.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    repo_root = TOOLS_DIR.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        action="append",
        choices=("all",) + SCENARIO_NAMES,
        help="scenario name (repeatable); default: all",
    )
    parser.add_argument(
        "--preset",
        default="neutral",
        choices=tuple(DEFAULT_PRESETS.keys()),
    )
    parser.add_argument(
        "--sensor-spec",
        default=str(repo_root / "models" / "sensor" / "sensor_affect_spec.npz"),
    )
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--plot-dir", default=None, help="if set, save PNG plots here")
    parser.add_argument("--compare-presets", action="store_true")
    args = parser.parse_args(argv)

    sensor_model = load_sensor_model(Path(args.sensor_spec))
    psyche = compile_default_psyche()

    requested = args.scenario or ["all"]
    if "all" in requested:
        scenarios = all_scenarios(args.dt)
    else:
        scenarios = []
        for name in requested:
            if name not in SCENARIO_NAMES:
                raise SystemExit(f"unknown scenario {name!r}")
            scenarios.append(make_scenario(name, args.dt))

    out_dir = Path(args.plot_dir) if args.plot_dir else None
    for scenario in scenarios:
        res = run_scenario(
            scenario,
            sensor_model,
            psyche,
            preset=args.preset,
            record=MAIN_CHANNELS + ["interest.zone4", "interest.zone1", "loom"],
        )
        print_summary(res, scenario)
        if out_dir is not None:
            path = plot_scenario(res, scenario, args.preset, out_dir)
            print(f"  wrote {path}")

    if args.compare_presets:
        if out_dir is None:
            raise SystemExit("--compare-presets requires --plot-dir")
        path = plot_preset_comparison(sensor_model, psyche, args.dt, out_dir)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
