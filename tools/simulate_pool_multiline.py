#!/usr/bin/env python3
"""Multi-line floor experiment: 2-3 crossing coloured lines, each followed separately.

For every target colour the robot is placed at the start of that line, heading
along it, and must follow it through the central intersection to its end while
ignoring the other lines.  Steering uses a colour-selective offset detector on
the model YUV frame (`nya.multiline.detect_color_line_offset`) because the
neural vision model currently has a single line.offset/colour head; the neural
model still runs in the loop for psyche/affects and its own line perception is
reported for comparison (`model_color_acc` / `model_offset_mae`).

Outputs:
  sim_out/multiline_follow.png         top-down trajectories for each target
  sim_out/multiline_follow_frames.png  contact sheet (start/crossing/end)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nya import compile_graph, load_graph_model  # noqa: E402
from nya.bench import ModelSession  # noqa: E402
from nya.line_follow import (  # noqa: E402
    LineFollowResult,
    LineFollowerConfig,
    run_line_follow,
)
from nya.multiline import multiline_config, multiline_paths  # noqa: E402
from nya.pool_sim import BACKGROUND_STYLES, LINE_PALETTE, PoolConfig  # noqa: E402

COLOR_RU = {
    "yellow": "жёлтая",
    "red": "красная",
    "blue": "синяя",
}


def _targets(count: int) -> tuple[str, ...]:
    return ("yellow", "red", "blue")[: max(2, min(3, int(count)))]


def _passed(res: LineFollowResult) -> bool:
    s = res.summary
    path_len = max(float(s.get("path_length_m", 0.0)), 1e-6)
    coverage = float(s.get("distance_m", 0.0)) / path_len
    return bool(
        (s.get("reason") == "end_of_line" or coverage >= 0.82)
        and float(s.get("lateral_max_cm", 999.0)) < 25.0
    )


def _plot(results: dict[str, LineFollowResult], cfg_lines: PoolConfig,
          out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 7.6))
    ax.add_patch(plt.Rectangle(
        (-cfg_lines.width / 2, -cfg_lines.length / 2),
        cfg_lines.width, cfg_lines.length, facecolor="#eef6f8",
        edgecolor="#345b66", linewidth=1.5,
    ))
    for ln in cfg_lines.lines or ():
        pts = np.asarray(ln.path, dtype=float)
        rgb = LINE_PALETTE[ln.color_name]
        ax.plot(pts[:, 0], pts[:, 1], color=rgb, linewidth=5.0, alpha=0.75,
                solid_capstyle="round", label=ln.color_name)
    styles = {"yellow": "-", "red": "--", "blue": ":"}
    for target, res in results.items():
        xs = [r.x for r in res.rows]
        ys = [r.y for r in res.rows]
        ax.plot(xs, ys, color="black", linestyle=styles.get(target, "-"),
                linewidth=1.6, label=f"{target} run")
        ax.plot(xs[0], ys[0], "o", color="black", markersize=4)
        ax.plot(xs[-1], ys[-1], "x", color="black", markersize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-cfg_lines.width / 2 - 0.15, cfg_lines.width / 2 + 0.15)
    ax.set_ylim(-cfg_lines.length / 2 - 0.15, cfg_lines.length / 2 + 0.15)
    ax.set_xlabel("X, м")
    ax.set_ylabel("Y, м")
    ax.set_title("Две-три пересекающиеся линии: проход по каждой отдельно")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _save_frames(results: dict[str, LineFollowResult], out_path: Path) -> None:
    import cv2

    tiles = []
    for target, res in results.items():
        frames = res.frames
        if not frames:
            continue
        n = len(frames)
        picks = [0, max(0, int(n * 0.33)), max(0, int(n * 0.66)), n - 1]
        row = []
        for k, idx in enumerate(picks):
            img = frames[idx].copy()
            row_obj = res.rows[min(idx * max(1, len(res.rows) // max(1, n)), len(res.rows) - 1)]
            label = f"{target} {k + 1}/4 y={row_obj.y:+.1f}m"
            cv2.putText(
                img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (20, 20, 20), 1, cv2.LINE_AA,
            )
            row.append(img)
        while len(row) < 4:
            row.append(np.zeros_like(row[0]))
        tiles.append(np.hstack(row))
    if tiles:
        grid = np.vstack(tiles)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--lines", type=int, choices=(2, 3), default=3,
                   help="number of crossing floor lines (2 or 3)")
    p.add_argument("--background", default="tiles", choices=list(BACKGROUND_STYLES))
    p.add_argument("--pattern-contrast", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-time", type=float, default=35.0)
    p.add_argument("--vision-spec", default=None,
                   help="optional vision model spec for the psyche loop "
                        "(e.g. models/vision/vision_72x48_spec.npz)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "sim_out"))
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    session = None
    if args.vision_spec:
        session = ModelSession(
            vision_model=compile_graph(load_graph_model(args.vision_spec))
        )
    targets = _targets(args.lines)
    results: dict[str, LineFollowResult] = {}
    print(
        f"=== многоцветные линии: {args.lines}, фон {args.background}, "
        f"seed={args.seed} ==="
    )
    for target in targets:
        cfg = multiline_config(
            target, count=args.lines,
            background_style=args.background,
            pattern_contrast=args.pattern_contrast,
        )
        fcfg = LineFollowerConfig(
            target_color=target,
            use_color_selector=True,
            lost_grace=0.7,
        )
        res = run_line_follow(
            cfg, fcfg, max_time=args.max_time, seed=args.seed,
            session=session, collect_frames=not args.no_plot, frame_stride=8,
        )
        results[target] = res
        s = res.summary
        path_len = float(s.get("path_length_m", 0.0))
        coverage = 100.0 * float(s.get("distance_m", 0.0)) / max(path_len, 1e-6)
        print(
            f"  {COLOR_RU.get(target, target):8s}: "
            f"{'ПРОШЛА' if _passed(res) else 'НЕ ПРОШЛА'}  "
            f"дистанция {s['distance_m']:.2f}/{path_len:.2f} м ({coverage:.0f}%), "
            f"боковое {s['lateral_mean_cm']:.1f}/{s['lateral_max_cm']:.1f} см, "
            f"детекция {s['detect_rate'] * 100:.0f}%, offset MAE {s['offset_mae']:.3f}"
        )
        if "model_color_acc" in s:
            print(
                f"            нейросеть (для сравнения): цвет {s['model_color_acc']:.2f}, "
                f"offset MAE {s['model_offset_mae']:.3f} — "
                f"одна line-голова путает разноцветные линии"
            )
    passed = sum(1 for t in targets if _passed(results[t]))
    print(f"итог: пройдено {passed}/{len(targets)} линий")
    if not args.no_plot:
        out_dir = Path(args.out_dir)
        plot_path = out_dir / "multiline_follow.png"
        frames_path = out_dir / "multiline_follow_frames.png"
        cfg0 = multiline_config(targets[0], count=args.lines,
                                background_style=args.background)
        _plot(results, cfg0, plot_path)
        _save_frames(results, frames_path)
        print(f"график: {plot_path}")
        print(f"кадры:  {frames_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
