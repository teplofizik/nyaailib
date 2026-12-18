#!/usr/bin/env python3
"""Vision model demo: line examples + looming sticker -> default psyche.

Loads the trained vision graph model (models/vision/vision_36x24_spec.npz),
renders deterministic example scenes, runs the model and prints predictions.
Then renders a sequence where a sticker grows (approaches the camera) in the
centre zone, runs vision -> vision.zone* -> default_psyche and saves plots.

Outputs (default --out-dir sim_out/vision_demo):
  line_examples.png     frames + true/predicted line present/offset/colour
  looming_demo.png      approaching sticker, predicted zone4 interest/size,
                        fear/comfort for neutral / brave / coward presets
  looming_frames.png    sample frames strip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from default_psyche import compile_default_psyche  # noqa: E402
from nya import compile_graph, compile_model, load_graph_model  # noqa: E402
from nya.model_io import load_model_spec  # noqa: E402
from nya.pipeline import run_vision_sequence  # noqa: E402
from nya.scenes import (  # noqa: E402
    H,
    W,
    LineSpec,
    SceneObject,
    random_background,
    render_scene,
)
from nya.vision import (  # noqa: E402
    OUTPUT_ZONES_START,
    outputs_to_channels,
    predicted_line,
)


def yuv_to_rgb(frame: np.ndarray) -> np.ndarray:
    yuv = frame.astype(np.float32)
    y = yuv[..., 0]
    u = yuv[..., 1] - 128.0
    v = yuv[..., 2] - 128.0
    r = y + 1.402 * v
    g = y - 0.344136 * u - 0.714136 * v
    b = y + 1.772 * u
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def line_examples(out_dir: Path, vision_model) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = random_background(np.random.default_rng(101))
    cases = [
        ("black", 8.0, 0.05, 1.6),
        ("white", 26.0, -0.04, 1.8),
        ("red", 16.0, 0.08, 1.5),
        ("green", 30.0, -0.10, 2.0),
        ("blue", 5.5, 0.02, 1.4),
        ("yellow", 21.0, -0.02, 1.7),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    print("line examples:")
    for ax, (color, cx, slope, hw) in zip(axes.ravel(), cases):
        line = LineSpec(color_name=color, cx=cx, slope=slope, halfwidth=hw)
        frame, lab = render_scene([], line, rng=None, background=bg)
        out = vision_model.simulate(frame)
        ch = outputs_to_channels(out)
        present, offset, best = predicted_line(out)
        print(
            f"  true {color:6s} offset={lab.line_offset:+.2f}  ->  "
            f"pred present={ch['line.present']:.2f} ({present}) offset={offset:+.2f} "
            f"best_color={best}"
        )
        ax.imshow(yuv_to_rgb(frame))
        ax.set_title(
            f"true: {color} {lab.line_offset:+.2f}\n"
            f"pred: {best if present else 'none'} {offset:+.2f} (p={ch['line.present']:.2f})",
            fontsize=8,
        )
        ax.axis("off")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "line_examples.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def looming_demo(out_dir: Path, vision_model, sensor_model, psyche) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = random_background(np.random.default_rng(202))
    steps = 60
    dt = 0.05
    t = np.arange(steps) * dt
    radii = np.where(t < 1.2, 1.5 + 5.5 * (t / 1.2), 7.0)
    frames = []
    labels = []
    for r in radii:
        obj = SceneObject("circle", 4, 18.0, 12.0, float(r), (215.0, 50.0, 55.0))
        frame, lab = render_scene([obj], None, rng=None, background=bg)
        frames.append(frame)
        labels.append(lab)
    frames_arr = np.stack(frames)
    vision_out = np.stack([vision_model.simulate(f) for f in frames_arr])

    record = ["fear", "comfort", "interest", "interest.zone4"]
    results = {}
    for preset in ("neutral", "brave", "coward"):
        results[preset] = run_vision_sequence(
            frames_arr,
            vision_model,
            sensor_model,
            psyche,
            dt=dt,
            preset=preset,
            record=record,
            vision_outputs_q=vision_out,
        )

    v = vision_out.astype(np.float32) / 255.0
    pred_interest = v[:, OUTPUT_ZONES_START + 2 * 4]
    pred_size = v[:, OUTPUT_ZONES_START + 2 * 4 + 1]
    true_size = np.array([lab.zone_size[4] for lab in labels], dtype=np.float32)
    true_interest = np.array([lab.zone_interest[4] for lab in labels], dtype=np.float32)

    print("looming demo (sticker grows in centre zone 4):")
    print(
        f"  zone4 interest: true {true_interest.min():.2f}..{true_interest.max():.2f}, "
        f"pred {pred_interest.min():.2f}..{pred_interest.max():.2f}"
    )
    print(
        f"  zone4 size: true {true_size.min():.2f}..{true_size.max():.2f}, "
        f"pred {pred_size.min():.2f}..{pred_size.max():.2f}"
    )
    for preset in ("neutral", "brave", "coward"):
        fear = results[preset].channels["fear"]
        print(
            f"  preset {preset:7s}: max fear={float(fear.max()):.3f} "
            f"end fear={float(fear[-1]):.3f} min comfort={float(results[preset].channels['comfort'].min()):.3f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    ax0 = axes[0]
    idx = [0, 15, 30, 45, 59]
    strip = np.concatenate([yuv_to_rgb(frames_arr[i]) for i in idx], axis=1)
    ax0.imshow(strip)
    ax0.set_title("approaching sticker (frames 0, 0.75, 1.5, 2.25, 2.95 s)")
    ax0.axis("off")

    ax1 = axes[1]
    ax1.plot(t, true_interest, "k--", linewidth=1.2, label="zone4 interest (true)")
    ax1.plot(t, pred_interest, "k-", linewidth=1.5, label="zone4 interest (pred)")
    ax1.plot(t, true_size, "b--", linewidth=1.2, label="zone4 size (true)")
    ax1.plot(t, pred_size, "b-", linewidth=1.5, label="zone4 size (pred)")
    colors = {"neutral": "tab:orange", "brave": "tab:green", "coward": "tab:red"}
    for preset in ("neutral", "brave", "coward"):
        ax1.plot(
            t,
            results[preset].channels["fear"],
            color=colors[preset],
            label=f"fear ({preset})",
        )
    ax1.set_xlabel("time, s")
    ax1.set_ylabel("0..1")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    path = out_dir / "looming_demo.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")

    fig, axes = plt.subplots(1, 5, figsize=(12, 2.4))
    for ax, i in zip(axes, idx):
        ax.imshow(yuv_to_rgb(frames_arr[i]))
        ax.set_title(f"t={t[i]:.2f}s", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    strip_path = out_dir / "looming_frames.png"
    fig.savefig(strip_path, dpi=120)
    plt.close(fig)
    print(f"wrote {strip_path}")


def main(argv: list[str] | None = None) -> int:
    repo_root = TOOLS_DIR.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(repo_root / "sim_out" / "vision_demo"))
    parser.add_argument(
        "--vision-spec", default=str(repo_root / "models" / "vision" / "vision_36x24_spec.npz")
    )
    parser.add_argument(
        "--sensor-spec", default=str(repo_root / "models" / "sensor" / "sensor_affect_spec.npz")
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    vision_model = compile_graph(load_graph_model(args.vision_spec))
    sensor_model = compile_model(load_model_spec(args.sensor_spec))
    psyche = compile_default_psyche()

    line_examples(out_dir, vision_model)
    looming_demo(out_dir, vision_model, sensor_model, psyche)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
