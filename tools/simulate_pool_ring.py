#!/usr/bin/env python3
"""Ring / gate assist experiment: notice a ring, centre and swim through.

Examples:
  python tools/simulate_pool_ring.py                    # one ring
  python tools/simulate_pool_ring.py --slalom           # three staggered rings
  python tools/simulate_pool_ring.py --background plain --seed 2

Outputs (in sim_out/):
  ring_pass_single.png / ring_pass_slalom.png            trajectories + telemetry
  ring_pass_single_frames.png / ring_pass_slalom_frames.png  contact sheets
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
from nya.pool_sim import BACKGROUND_STYLES, PoolConfig  # noqa: E402
from nya.ring_pass import (  # noqa: E402
    RingPassConfig,
    RingPassResult,
    default_ring,
    run_ring_pass,
    slalom_rings,
)

PHASE_COLORS = {"search": "#ff7f0e", "track": "#1f77b4", "commit": "#2ca02c"}


def _print_report(res: RingPassResult, cfg: PoolConfig, tag: str) -> None:
    s = res.summary
    print(
        f"=== {tag}: колец {s['rings_total']}, фон {cfg.background_style}, "
        f"бассейн {cfg.width:.0f}x{cfg.length:.0f}x{cfg.depth:.1f} м, "
        f"seed={s['seed']} ==="
    )
    if res.rings:
        ys = [r.y for r in res.rings]
        gaps = [round(b - a, 2) for a, b in zip(ys, ys[1:])]
        print(
            "кольца: " + ", ".join(f"K{i + 1}(x={r.x:+.2f}, y={r.y:+.2f})"
                                   for i, r in enumerate(res.rings))
            + (f"; интервалы {gaps} м" if gaps else "")
        )
    if s["detected"]:
        print(
            f"кольцо замечено на t={s['detect_time_s']:.1f} с; "
            f"видно {s['detected_frac'] * 100:.0f}% кадров"
        )
    else:
        print("кольцо не замечено")
    print(
        f"пройдено колец: {s['rings_passed']}/{s['rings_total']} "
        f"(reason={s['reason']}, {s['duration_s']:.1f} с, "
        f"потерь слежения {s['pass_events']})"
    )
    for c in s["crossings"]:
        ring = res.rings[c["ring_index"]]
        print(
            f"  кольцо {c['ring_index'] + 1}: пересечено в t={c['time']:.1f} с; "
            f"смещение от центра {c['radial_error']:.2f} м, "
            f"зазор до края {c['clearance']:+.2f} м "
            f"({'прошёл' if c['passed'] else 'не прошёл'}; отверстие r={ring.radius:.2f} м)"
        )
    fe = s["first_pass_event"]
    if fe:
        print(
            f"  первое пропадание кольца: t={fe['time']:.1f} с, "
            f"ошибка центровки {fe['last_err']:+.2f}"
        )
    print(
        f"  страх пик {s['peak_fear']:.2f}, средний интерес {s['mean_interest']:.2f}"
    )


def _plot_result(res: RingPassResult, cfg: PoolConfig, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res.rows
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)

    # ---- top view ----
    ax = axes[0, 0]
    for k, ring in enumerate(res.rings):
        circ = plt.Circle((ring.x, ring.y), ring.radius, color="#e07b00",
                          fill=False, lw=3, label="кольцо (отверстие)" if k == 0 else None)
        ax.add_patch(circ)
        ax.add_patch(plt.Circle((ring.x, ring.y), ring.radius + ring.thickness,
                                color="#e07b00", fill=False, lw=1, alpha=0.5))
        ax.text(ring.x + 0.08, ring.y + 0.10, f"K{k + 1}", fontsize=9, color="#a05000")
    phases = np.array([r.phase for r in rows])
    for ph in ("search", "track", "commit"):
        m = phases == ph
        if np.any(m):
            ax.scatter([rows[i].x for i in np.nonzero(m)[0]],
                       [rows[i].y for i in np.nonzero(m)[0]],
                       s=12, color=PHASE_COLORS[ph], label=ph)
    ax.plot([r.x for r in rows], [r.y for r in rows], lw=1, color="#666", alpha=0.5)
    ax.scatter([rows[0].x], [rows[0].y], s=70, facecolors="none", edgecolors="k",
               label="старт")
    ax.set_xlim(-cfg.width * 0.5, cfg.width * 0.5)
    ax.set_ylim(-cfg.length * 0.5, cfg.length * 0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_title("Путь сквозь кольца (вид сверху)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # ---- ring present & radius ----
    ax = axes[0, 1]
    ts = [r.time for r in rows]
    ax.plot(ts, [r.ring_present for r in rows], color="#1f77b4", lw=1.6,
            label="ring.present")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("время, с")
    ax.set_ylabel("ring.present")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ts, [r.ring_radius for r in rows], color="#d62728", lw=1.6,
             label="ring.radius (модель)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("ring.radius", color="#d62728")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax.set_title("Что видит модель: наличие и размер кольца")

    # ---- offsets ----
    ax = axes[1, 0]
    ax.plot(ts, [r.ring_dx for r in rows], color="#2ca02c", lw=1.5, label="ring.dx")
    ax.plot(ts, [r.zone_col - 1.0 for r in rows], color="#9467bd", lw=1.5,
            label="центроид зон (col-1)")
    ax.plot(ts, [r.steer_err for r in rows], color="#111111", lw=1.2,
            label="ошибка руля (сглаж.)")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("время, с")
    ax.set_ylabel("горизонтальная ошибка")
    ax.set_title("Центровка кольца по горизонтали")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    # ---- controls ----
    ax = axes[1, 1]
    ax.plot(ts, [r.forward for r in rows], color="#2ca02c", lw=1.5, label="forward")
    ax.plot(ts, [r.turn for r in rows], color="#9467bd", lw=1.5, label="turn")
    ax.plot(ts, [r.vertical for r in rows], color="#17becf", lw=1.2, label="vertical")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("время, с")
    ax.set_ylabel("управление (-1..1)")
    ax.set_title("Команды: руль кольца → моторы")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    s = res.summary
    passed = s["rings_passed"]
    total = s["rings_total"]
    fig.suptitle(
        f"Ассист «в кольцо»: пройдено {passed}/{total} колец, "
        f"детекция {s['detected_frac'] * 100:.0f}% кадров, фон {cfg.background_style}",
        fontsize=12,
    )
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _save_frames(res: RingPassResult, out_path: Path, max_tiles: int = 8) -> None:
    import cv2

    rows = res.rows
    frames = res.frames
    if not rows or not frames:
        return
    n = min(len(rows), len(frames))
    picks = np.linspace(0, n - 1, num=min(max_tiles, n), dtype=int)
    tiles = []
    for k in sorted(set(int(v) for v in picks)):
        r = rows[k]
        img = frames[k]
        h, w = img.shape[:2]
        scale = max(1, 320 // max(1, w))
        body = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        crop_h = min(h, max(1, (w * 24 + 18) // 36))
        crop_y0 = (h - crop_h) // 2
        bh, bw = body.shape[:2]
        # model-view box
        x0p, x1p = 0, bw
        y0p = int(round(crop_y0 / h * bh))
        y1p = int(round((crop_y0 + crop_h) / h * bh))
        cv2.rectangle(body, (x0p, y0p), (x1p - 1, y1p - 1), (200, 220, 255), 1)
        if r.ring_present >= 0.45:
            cx = int(round((r.ring_dx + 1.0) * 0.5 * bw))
            cy = int(round(y0p + (r.ring_dy + 1.0) * 0.5 * (y1p - y0p)))
            rr = max(3, int(round(r.ring_radius * bw * 0.5)))
            cv2.circle(body, (cx, cy), rr, (255, 90, 220), 2)
            cv2.drawMarker(body, (cx, cy), (255, 90, 220), cv2.MARKER_CROSS, 10, 1)
        head = np.zeros((46, bw, 3), np.uint8)
        cv2.putText(
            head,
            f"t={r.time:.1f}s phase={r.phase} p={r.ring_present:.2f} "
            f"r={r.ring_radius:.2f} dx={r.ring_dx:+.2f} dy={r.ring_dy:+.2f}",
            (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
        )
        cv2.putText(
            head,
            f"x={r.x:+.2f} y={r.y:+.2f} z={r.z:.2f} yaw={r.yaw_deg:+.0f} "
            f"f={r.forward:.2f} t={r.turn:+.2f} v={r.vertical:+.2f}",
            (4, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 255), 1,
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
    p.add_argument("--slalom", action="store_true",
                   help="sparse slalom: two rings 2.5 m apart in a 10 m pool")
    p.add_argument("--slalom-count", type=int, default=2,
                   help="number of sparse slalom rings (2 is reliable, 3 experimental)")
    p.add_argument("--slalom-spacing", type=float, default=2.5,
                   help="distance between slalom rings along +Y, metres")
    p.add_argument("--pool-length", type=float, default=None,
                   help="pool length (default 10 m for --slalom, 7 m otherwise)")
    p.add_argument("--background", default="tiles", choices=list(BACKGROUND_STYLES))
    p.add_argument("--pattern-contrast", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-time", type=float, default=45.0)
    p.add_argument("--vision-spec", default=None,
                   help="vision model spec npz (default 36x24; "
                        "e.g. models/vision/vision_72x48_spec.npz for RPi)")
    p.add_argument("--align-radius", type=float, default=None,
                   help="(deprecated, kept for CLI compatibility)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "sim_out"))
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pool_len = args.pool_length if args.pool_length is not None else (
        10.0 if args.slalom else 7.0
    )
    cfg = PoolConfig(
        length=pool_len,
        cam_pitch_deg=12.0,
        background_style=args.background,
        pattern_contrast=args.pattern_contrast,
        markers=(),
        line_width=0.0,
    )
    rings = (
        slalom_rings(cfg, count=args.slalom_count, spacing=args.slalom_spacing)
        if args.slalom else (default_ring(cfg),)
    )
    pass_cfg = RingPassConfig()
    session = None
    if args.vision_spec:
        session = ModelSession(
            vision_model=compile_graph(load_graph_model(args.vision_spec))
        )
    res = run_ring_pass(
        cfg, pass_cfg, rings=rings, max_time=args.max_time, seed=args.seed,
        collect_frames=not args.no_plot, session=session,
    )
    tag = "slalom" if args.slalom else "single"
    _print_report(res, cfg, "слалом" if args.slalom else "одно кольцо")
    if not args.no_plot:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_path = out_dir / f"ring_pass_{tag}.png"
        frames_path = out_dir / f"ring_pass_{tag}_frames.png"
        _plot_result(res, cfg, plot_path)
        _save_frames(res, frames_path)
        print(f"график: {plot_path}")
        print(f"кадры:  {frames_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
