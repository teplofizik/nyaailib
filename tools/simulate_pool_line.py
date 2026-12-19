#!/usr/bin/env python3
"""Line following experiment in the 3D pool simulator.

Drives the robot along the floor line using only the vision model outputs
(line.present -> speed, line.offset -> steering; see nya/line_follow.py) and
reports how long the model keeps "attention" on the line over the distance.

Examples:
  python tools/simulate_pool_line.py --color yellow
  python tools/simulate_pool_line.py --color red --markers      # with distractors
  python tools/simulate_pool_line.py --color all --no-plot

Outputs (in sim_out/ by default):
  line_follow_<color>.png         trajectory + attention/offset/control plots
  line_follow_<color>_frames.png  contact sheet of frames along the route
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
from nya.pool_sim import (  # noqa: E402
    BACKGROUND_STYLES,
    PoolConfig,
    default_line_path,
    s_curve_path,
)
from nya.vision import LINE_COLORS  # noqa: E402

COLOR_RU = {
    "black": "чёрная",
    "white": "белая",
    "red": "красная",
    "green": "зелёная",
    "blue": "синяя",
    "yellow": "жёлтая",
}


def _print_report(res: LineFollowResult, pool: PoolConfig) -> None:
    s = res.summary
    curve = pool.line_path is not None
    print(
        f"=== {COLOR_RU.get(res.color, res.color)} линия"
        f"{', S-кривая' if curve else ''}"
        f"{' + метки-отвлечения' if res.markers else ' (только линия)'}: "
        f"бассейн {pool.width:.1f}x{pool.length:.1f}x{pool.depth:.1f} м, "
        f"фон {pool.background_style} ({pool.pattern_contrast:.2f}), "
        f"видимость {pool.visibility:.1f} м, seed={s.get('seed', '-')} ==="
    )
    print(
        f"пройдено {s['distance_m']:.2f} м из {s['path_length_m']:.2f} м линии "
        f"за {s['duration_s']:.1f} с ({s['speed_mps']:.2f} м/с), кадров {s['frames']}; "
        f"боковое отклонение: среднее {s['lateral_mean_cm']:.1f} см, "
        f"макс {s['lateral_max_cm']:.1f} см"
    )
    print(
        f"линия в контрольной зоне {s['line_visible_frac'] * 100:.0f}% кадров; "
        f"детекция (p>=0.5) {s['detect_rate'] * 100:.0f}%, "
        f"средний line.present {s['mean_present']:.2f}, "
        f"уверенно (p>=0.7) {s['confident_rate'] * 100:.0f}%"
    )
    print(
        f"offset MAE {s['offset_mae']:.3f}; цвет {s['color_acc'] * 100:.0f}%; "
        f"интерес психики {s['interest_mean']:.2f}, скука {s['boredom_mean']:.2f}; "
        f"остановка: {s['reason']}, до конца линии {s['distance_to_line_end_m']:.2f} м"
    )
    print(
        "внимание по дистанции:\n"
        "  участок, м   кадров  видна  детект  ср.p  p>=0.7  offsetMAE  "
        "бок.ср/макс,см  цвет  интерес"
    )
    for b in res.buckets:
        print(
            f"  {b['from_m']:>4.0f}–{b['to_m']:<4.0f}  {b['frames']:>5d}  "
            f"{b['visible_frac'] * 100:>4.0f}%  {b['detect_rate'] * 100:>5.0f}%  "
            f"{b['mean_present']:>5.2f}  {b['confident_rate'] * 100:>4.0f}%  "
            f"{b['offset_mae']:>8.3f}   {b['lateral_mean_cm']:>4.1f}/{b['lateral_max_cm']:<4.1f}    "
            f"{b['color_acc'] * 100:>3.0f}%  {b['interest_mean']:>6.2f}"
        )


def _plot_result(res: LineFollowResult, pool: PoolConfig, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res.rows
    if not rows:
        return
    prog = np.array([r.progress for r in rows])
    xs = np.array([r.x for r in rows])
    ys = np.array([r.y for r in rows])
    lat_cm = np.array([r.lateral for r in rows]) * 100.0
    p = np.array([r.line_present for r in rows])
    off = np.array([r.line_offset for r in rows])
    gt_p = np.array([r.gt_present for r in rows])
    gt_off = np.array([r.gt_offset for r in rows])
    fwd = np.array([r.forward for r in rows])
    turn = np.array([r.turn for r in rows])
    interest = np.array([r.interest for r in rows])
    boredom = np.array([r.boredom for r in rows])

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    ax = axes[0, 0]
    path = default_line_path(pool)
    curve = pool.line_path is not None
    path_xs = [q[0] for q in path] if len(path) >= 2 else [0.0]
    path_ys = [q[1] for q in path] if len(path) >= 2 else [res.y_line_start]
    if len(path) >= 2:
        ax.plot(path_xs, path_ys, color="#d8c020", lw=4, solid_capstyle="round",
                label="линия на полу")
    sc = ax.scatter(xs, ys, c=p, cmap="RdYlGn", vmin=0.0, vmax=1.0, s=26, zorder=3,
                    edgecolors="k", linewidths=0.3, label="робот (цвет = line.present)")
    ax.scatter([xs[0]], [ys[0]], marker="o", s=90, facecolors="none", edgecolors="k", label="старт")
    ax.scatter([xs[-1]], [ys[-1]], marker="X", s=110, color="red", label="финиш")
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("line.present")
    ax.set_title(f"Траектория: {COLOR_RU.get(res.color, res.color)} "
                 f"{'S-кривая' if curve else 'линия'}, {res.summary['distance_m']:.2f} м")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    half = max(0.8, float(np.max(np.abs(xs))) + 0.4,
               float(np.max(np.abs(path_xs))) + 0.25)
    ax.set_xlim(-half, half)
    ax.set_ylim(min(res.y_line_start, min(path_ys)) - 0.3,
                max(res.y_line_end, max(path_ys)) + 0.3)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[0, 1]
    ax.plot(prog, p, color="#1f77b4", lw=1.6, label="line.present (модель)")
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="порог 0.5")
    ax.axhline(0.7, color="orange", ls=":", lw=1, label="порог 0.7")
    ax.fill_between(prog, 0, 1.05, where=gt_p > 0.5, color="#2ca02c", alpha=0.12,
                    step="mid", label="линия видна (геометрия)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("пройдено по линии, м")
    ax.set_ylabel("line.present")
    ax.set_title("Внимание к линии вдоль дистанции")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1, 0]
    ax.plot(prog, gt_off, color="black", lw=1.4, label="offset GT")
    ax.plot(prog, off, color="#d62728", lw=1.4, label="offset модели")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("пройдено по линии, м")
    ax.set_ylabel("offset (-1..1)")
    ax.set_title(f"Смещение линии: MAE {res.summary['offset_mae']:.3f}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1, 1]
    ax.plot(prog, fwd, color="#2ca02c", lw=1.4, label="forward")
    ax.plot(prog, turn, color="#9467bd", lw=1.4, label="turn")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("пройдено по линии, м")
    ax.set_ylabel("управление (-1..1)")
    ax.set_title("Команды контроллера (модель → моторы)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[2, 0]
    buckets = res.buckets
    labels = [f"{b['from_m']:.0f}–{b['to_m']:.0f}" for b in buckets]
    xb = np.arange(len(labels))
    w = 0.38
    ax.bar(xb - w / 2, [b["detect_rate"] for b in buckets], width=w, color="#1f77b4",
           label="детекция p>=0.5")
    ax.bar(xb + w / 2, [b["mean_present"] for b in buckets], width=w, color="#2ca02c",
           label="средний line.present")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("участок дистанции, м")
    ax.set_ylabel("доля / вероятность")
    ax.set_title("Внимание по участкам дистанции")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[2, 1]
    ax.plot(prog, lat_cm, color="#17becf", lw=1.6, label="боковое отклонение, см")
    ax.set_ylabel("отклонение от линии, см", color="#17becf")
    ax.set_xlabel("пройдено по линии, м")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(prog, interest, color="#ff7f0e", lw=1.3, label="interest психики")
    ax2.plot(prog, boredom, color="#7f7f7f", lw=1.3, label="boredom психики")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("аффект (зоны)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax.set_title(f"Удержание линии: среднее {res.summary['lateral_mean_cm']:.1f} см, "
                 f"макс {res.summary['lateral_max_cm']:.1f} см")

    fig.suptitle(
        f"Вождение по линии: {COLOR_RU.get(res.color, res.color)} "
        f"{'S-кривая' if curve else 'линия'}, "
        f"{'с метками' if res.markers else 'без меток'}, "
        f"поймано {res.summary['detect_rate'] * 100:.0f}% кадров, "
        f"средний line.present {res.summary['mean_present']:.2f}",
        fontsize=12,
    )
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _save_frames(res: LineFollowResult, out_path: Path, max_tiles: int = 8) -> None:
    import cv2

    rows = res.rows
    if not rows or not res.frames:
        return
    n_total = min(len(res.frames), len(rows))
    picks = np.linspace(0, n_total - 1, num=min(max_tiles, n_total), dtype=int)
    tiles = []
    for fi in sorted(set(int(k) for k in picks)):
        ri = fi
        row = rows[ri]
        img = res.frames[fi]
        h, w = img.shape[:2]
        scale = max(1, 320 // max(1, w))
        body = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        # mark model reference row (86% of the 3:2 centre crop) and predicted offset
        crop_h = min(h, max(1, (w * 24 + 18) // 36))
        crop_y0 = (h - crop_h) // 2
        y_ref = int(round(crop_y0 + 0.86 * crop_h))
        x_off = float((row.line_offset * 0.5 + 0.5) * w)
        cv2.line(body, (0, y_ref * scale), (body.shape[1], y_ref * scale), (255, 255, 255), 1)
        cv2.drawMarker(body, (int(x_off * scale), int(y_ref * scale)), (255, 0, 255),
                       cv2.MARKER_TILTED_CROSS, 16, 2)
        head = np.zeros((46, body.shape[1], 3), np.uint8)
        cv2.putText(
            head,
            f"s={row.progress:.2f}m  p={row.line_present:.2f}  off={row.line_offset:+.2f} "
            f"(GT {row.gt_offset:+.2f})",
            (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
        )
        cv2.putText(
            head,
            f"x={row.x:+.2f}m  yaw={row.yaw_deg:+.0f}deg  color={row.line_color}",
            (4, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 255), 1,
        )
        tiles.append(np.vstack([head, body]))
    if not tiles:
        return
    cols = 4 if len(tiles) >= 4 else len(tiles)
    rows_n = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows_n * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)])
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--color", default="yellow",
                   choices=list(LINE_COLORS) + ["all"], help="floor line colour (or 'all')")
    p.add_argument("--path", default="straight", choices=["straight", "s"],
                   help="line shape: straight along the pool or an S-curve (snake)")
    p.add_argument("--curve-amplitude", type=float, default=0.9,
                   help="S-curve lateral amplitude, metres")
    p.add_argument("--curve-wavelength", type=float, default=5.4,
                   help="S-curve wavelength along the pool, metres")
    p.add_argument("--background", default="tiles", choices=list(BACKGROUND_STYLES),
                   help="floor/wall material: tiles, plain, stripes or bricks")
    p.add_argument("--pattern-contrast", type=float, default=1.0,
                   help="background pattern contrast (0 = flat colour)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pool-length", type=float, default=7.0)
    p.add_argument("--pool-width", type=float, default=5.0)
    p.add_argument("--depth", type=float, default=2.2)
    p.add_argument("--visibility", type=float, default=7.0)
    p.add_argument("--noise", type=float, default=3.0)
    p.add_argument("--sway", type=float, default=0.20)
    p.add_argument("--line-width", type=float, default=0.12)
    p.add_argument("--max-time", type=float, default=45.0)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--markers", action="store_true",
                   help="enable pool markers as distractors (default: line only)")
    p.add_argument("--from-reset", action="store_true",
                   help="start from the default PoolSim landing pose instead of line start")
    p.add_argument("--vision-spec", default=None,
                   help="vision model spec npz (default 36x24; "
                        "e.g. models/vision/vision_72x48_spec.npz for RPi)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "sim_out"))
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = list(LINE_COLORS) if args.color == "all" else [args.color]
    session = None
    if args.vision_spec:
        session = ModelSession(
            vision_model=compile_graph(load_graph_model(args.vision_spec))
        )
    for color in colors:
        line_path = None
        if args.path == "s":
            line_path = s_curve_path(
                args.pool_width, args.pool_length,
                amplitude=args.curve_amplitude, wavelength=args.curve_wavelength,
            )
        cfg = PoolConfig(
            width=args.pool_width,
            length=args.pool_length,
            depth=args.depth,
            visibility=args.visibility,
            noise=args.noise,
            sway=args.sway,
            line_width=args.line_width,
            line_color_name=color,
            line_path=line_path,
            background_style=args.background,
            pattern_contrast=args.pattern_contrast,
            markers=None if args.markers else (),
        )
        res = run_line_follow(
            cfg,
            LineFollowerConfig(),
            dt=args.dt,
            max_time=args.max_time,
            seed=args.seed,
            from_reset=args.from_reset,
            collect_frames=not args.no_plot,
            session=session,
        )
        res.summary["seed"] = args.seed
        _print_report(res, cfg)
        if not args.no_plot:
            tag = f"{color}_curve" if line_path is not None else color
            plot_path = out_dir / f"line_follow_{tag}.png"
            frames_path = out_dir / f"line_follow_{tag}_frames.png"
            _plot_result(res, cfg, plot_path)
            _save_frames(res, frames_path)
            print(f"  график: {plot_path}")
            print(f"  кадры:  {frames_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
