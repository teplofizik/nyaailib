#!/usr/bin/env python3
"""Marker pursuit experiment: notice a marker, swim to it, stop when big/scary.

The 3D pool contains a single target marker (default: red circle on the far
wall) and no floor line.  The vision model's zone outputs steer the robot
towards the marker; the default psyche's `fear` (looming as the marker grows)
plus perceived marker size decide when to stop -- with coward/brave presets
stopping at different distances.  The stop latches, so the robot keeps its
distance even while fear decays after stopping.

Examples:
  python tools/simulate_pool_marker.py                       # neutral preset
  python tools/simulate_pool_marker.py --presets compare     # coward, neutral, brave
  python tools/simulate_pool_marker.py --background plain --preset coward

Outputs (in sim_out/):
  marker_approach_<tag>.png          trajectories, coverage, fear, clearance
  marker_approach_<tag>_frames.png   contact sheet of the approach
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
from nya.marker_approach import (  # noqa: E402
    MarkerApproachConfig,
    MarkerApproachResult,
    default_start_pose,
    default_target_marker,
    run_marker_approach,
)
from nya.pool_sim import BACKGROUND_STYLES, PoolConfig  # noqa: E402

PRESET_RU = {
    "neutral": "нейтральный",
    "brave": "смелый",
    "coward": "трусливый",
    "curious": "любопытный",
    "sensitive": "чувствительный",
    "stoic": "стоик",
}
REASON_RU = {
    "fear": "страх (fear >= порога)",
    "size": "метка стала огромной (предел размера)",
    "timeout": "таймаут",
    "wall_limit": "уперся бы в стену (аварийный предел)",
}
PRESET_COLORS = {
    "coward": "#d62728",
    "neutral": "#1f77b4",
    "brave": "#2ca02c",
    "curious": "#9467bd",
    "sensitive": "#ff7f0e",
    "stoic": "#8c564b",
}


def _wall_gap(cfg: PoolConfig, marker, x: float, y: float) -> float | None:
    if marker.surface == "wall_y+":
        return float(cfg.length * 0.5 - y)
    if marker.surface == "wall_y-":
        return float(y + cfg.length * 0.5)
    if marker.surface == "wall_x+":
        return float(cfg.width * 0.5 - x)
    if marker.surface == "wall_x-":
        return float(x + cfg.width * 0.5)
    return None


def _print_report(res: MarkerApproachResult, cfg: PoolConfig) -> None:
    s = res.summary
    mk = res.marker
    print(
        f"=== метка: {mk.shape} {mk.size:.2f} м на {mk.surface} "
        f"(a={mk.a:+.2f}, b={mk.b:.2f}), фон {cfg.background_style}, "
        f"пресет {s['preset']} ({PRESET_RU.get(s['preset'], s['preset'])}) ==="
    )
    if s["detected"]:
        print(
            f"метка замечена на t={s['detect_time_s']:.1f} с "
            f"(интерес в зоне {s['mean_interest_seen']:.2f}); "
            f"видна {s['detected_frac'] * 100:.0f}% кадров"
        )
    else:
        print("метка так и не замечена")
    if s["stopped"]:
        gap = _wall_gap(cfg, mk, s["x_stop"] or 0.0, s["y_stop"] or 0.0)
        gap_txt = f", до стены {gap:.2f} м" if gap is not None else ""
        print(
            f"остановился на t={s['stop_time_s']:.1f} с: "
            f"причина — {REASON_RU.get(s['reason'], s['reason'])}; "
            f"зазор до края метки {s['stop_clearance_m']:.2f} м{gap_txt}; "
            f"метка занимает {s['stop_coverage'] * 100:.1f}% кадра "
            f"(макс. зона {s['stop_max_size']:.2f}); "
            f"fear в момент стопа {s['stop_fear']:.2f} (пик {s['peak_fear']:.2f})"
        )
    else:
        print(
            f"не остановился по страху/размеру: {REASON_RU.get(s['reason'], s['reason'])}; "
            f"пик fear {s['peak_fear']:.2f}"
        )


def _plot_result(
    results: list[MarkerApproachResult],
    cfg: PoolConfig,
    approach_cfg: MarkerApproachConfig,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    marker = results[0].marker
    # approach config is the same for every preset in one invocation
    min_big = approach_cfg.min_big_coverage
    max_cov = approach_cfg.max_coverage
    fear_stop = approach_cfg.fear_stop

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)

    # ---- top view ----
    ax = axes[0, 0]
    ax.plot([-cfg.width * 0.5, cfg.width * 0.5],
            [cfg.length * 0.5, cfg.length * 0.5], color="#555", lw=3)
    ax.plot([-cfg.width * 0.5, cfg.width * 0.5],
            [-cfg.length * 0.5, -cfg.length * 0.5], color="#555", lw=3)
    ax.plot([-cfg.width * 0.5, -cfg.width * 0.5],
            [-cfg.length * 0.5, cfg.length * 0.5], color="#555", lw=3)
    ax.plot([cfg.width * 0.5, cfg.width * 0.5],
            [-cfg.length * 0.5, cfg.length * 0.5], color="#555", lw=3)
    c = results[0].marker_center
    ax.scatter([c[0]], [c[1]], s=260, marker="o", color="#d62728",
               edgecolors="k", zorder=5, label="целевая метка")
    for res in results:
        rows = res.rows
        xs = np.array([r.x for r in rows])
        ys = np.array([r.y for r in rows])
        color = PRESET_COLORS.get(res.preset, None)
        ax.plot(xs, ys, lw=2.0, color=color, label=res.preset)
        stopped = [r for r in rows if r.phase == "stopped"]
        if stopped:
            r = stopped[0]
            ax.scatter([r.x], [r.y], s=70, color=color, edgecolors="k", zorder=6)
            ax.annotate(f"{res.preset}\n{r.clearance:.2f} м",
                        (r.x, r.y), textcoords="offset points", xytext=(6, -4),
                        fontsize=8)
        ax.scatter([xs[0]], [ys[0]], s=40, facecolors="none", edgecolors="#333")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_title("Путь к метке (вид сверху); круг = точка остановки")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # ---- coverage (how big the marker looks) ----
    ax = axes[0, 1]
    for res in results:
        rows = res.rows
        color = PRESET_COLORS.get(res.preset, None)
        ax.plot([r.time for r in rows], [r.coverage * 100.0 for r in rows],
                lw=1.9, color=color, label=res.preset)
        stopped = [r for r in rows if r.phase == "stopped"]
        if stopped:
            r = stopped[0]
            ax.scatter([r.time], [r.coverage * 100.0], s=55, color=color,
                       edgecolors="k", zorder=5)
    ax.axhline(min_big * 100.0, color="#888", ls="--", lw=1,
               label=f"«большая» ≥ {min_big * 100:.0f}% кадра")
    ax.axhline(max_cov * 100.0, color="#444", ls=":", lw=1.2,
               label=f"предел размера ≥ {max_cov * 100:.0f}%")
    ax.set_xlabel("время, с")
    ax.set_ylabel("доля кадра, %")
    ax.set_title("Размер метки в глазах модели (сумма zone.size)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # ---- fear ----
    ax = axes[1, 0]
    for res in results:
        rows = res.rows
        color = PRESET_COLORS.get(res.preset, None)
        ax.plot([r.time for r in rows], [r.fear for r in rows], lw=1.9,
                color=color, label=res.preset)
        stopped = [r for r in rows if r.phase == "stopped"]
        if stopped:
            r = stopped[0]
            ax.scatter([r.time], [r.fear], s=55, color=color,
                       edgecolors="k", zorder=5)
    ax.axhline(fear_stop, color="#b22222", ls="--", lw=1,
               label=f"порог страха {fear_stop:.2f}")
    ax.set_xlabel("время, с")
    ax.set_ylabel("fear (психика)")
    ax.set_ylim(0.0, max(0.55, fear_stop + 0.15))
    ax.set_title("Страх от приближения метки (looming → fear)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # ---- clearance & stop ----
    ax = axes[1, 1]
    for res in results:
        rows = res.rows
        color = PRESET_COLORS.get(res.preset, None)
        ax.plot([r.time for r in rows], [r.clearance for r in rows], lw=1.9,
                color=color, label=res.preset)
        stopped = [r for r in rows if r.phase == "stopped"]
        if stopped:
            r = stopped[0]
            ax.scatter([r.time], [r.clearance], s=55, color=color,
                       edgecolors="k", zorder=5)
    ax.axhline(0.0, color="#b22222", ls="--", lw=1, label="край метки")
    ax.set_xlabel("время, с")
    ax.set_ylabel("зазор до края метки, м")
    ax.set_ylim(bottom=-0.1)
    ax.set_title("Дистанция до метки — остановка «до неё»")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    names = PRESET_RU.get(results[0].preset, results[0].preset) if len(results) == 1 \
        else ", ".join(r.preset for r in results)
    fig.suptitle(
        f"Плыть к метке и остановиться, когда большая и страшная: {names}",
        fontsize=12,
    )
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _save_frames(res: MarkerApproachResult, cfg: PoolConfig, out_path: Path,
                 max_tiles: int = 8) -> None:
    import cv2

    if not res.frames or not res.rows:
        return
    n = min(len(res.frames), len(res.rows))
    picks = np.linspace(0, n - 1, num=min(max_tiles, n), dtype=int)
    tiles = []
    for k in sorted(set(int(v) for v in picks)):
        row = res.rows[k]
        img = res.frames[k]
        h, w = img.shape[:2]
        scale = max(1, 320 // max(1, w))
        body = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        # 3x2 centre crop used by the model -> outline the 3x3 zones
        crop_h = min(h, max(1, (w * 24 + 18) // 36))
        crop_y0 = (h - crop_h) // 2
        bh, bw = body.shape[:2]
        y0 = int(round(crop_y0 / h * bh))
        y1 = int(round((crop_y0 + crop_h) / h * bh))
        for c in (1, 2):
            x = int(round(bw * c / 3.0))
            cv2.line(body, (x, y0), (x, y1), (180, 220, 255), 1)
        for r in (1, 2):
            y = int(round(y0 + (y1 - y0) * r / 3.0))
            cv2.line(body, (0, y), (bw, y), (180, 220, 255), 1)
        head = np.zeros((46, bw, 3), np.uint8)
        cv2.putText(
            head,
            f"t={row.time:.1f}s  clearance={row.clearance:.2f}m  cov={row.coverage * 100:.1f}%",
            (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1,
        )
        cv2.putText(
            head,
            f"fear={row.fear:.2f}  interest={row.max_interest:.2f}  phase={row.phase}",
            (4, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 220, 255), 1,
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
    p.add_argument("--preset", default="neutral",
                   choices=["neutral", "brave", "coward", "curious", "sensitive", "stoic"])
    p.add_argument("--presets", default=None,
                   help="comma-separated presets to compare, or 'compare' "
                        "(coward,neutral,brave); overrides --preset")
    p.add_argument("--background", default="tiles", choices=list(BACKGROUND_STYLES))
    p.add_argument("--pattern-contrast", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fear-stop", type=float, default=0.25)
    p.add_argument("--min-big", type=float, default=0.09)
    p.add_argument("--max-coverage", type=float, default=0.24)
    p.add_argument("--max-time", type=float, default=25.0)
    p.add_argument("--hold-time", type=float, default=1.5)
    p.add_argument("--vision-spec", default=None,
                   help="vision model spec npz (default 36x24; "
                        "e.g. models/vision/vision_72x48_spec.npz for RPi)")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "sim_out"))
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.presets:
        names = ["coward", "neutral", "brave"] if args.presets == "compare" \
            else [s.strip() for s in args.presets.split(",") if s.strip()]
    else:
        names = [args.preset]
    cfg = PoolConfig(background_style=args.background,
                     pattern_contrast=args.pattern_contrast)
    marker = default_target_marker(cfg)
    start = default_start_pose(cfg)
    approach_cfg = MarkerApproachConfig(
        fear_stop=args.fear_stop,
        min_big_coverage=args.min_big,
        max_coverage=args.max_coverage,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[MarkerApproachResult] = []
    session = None
    if args.vision_spec:
        session = ModelSession(
            vision_model=compile_graph(load_graph_model(args.vision_spec))
        )
    for i, name in enumerate(names):
        res = run_marker_approach(
            cfg,
            approach_cfg,
            marker=marker,
            preset=name,
            start_pose=start,
            max_time=args.max_time,
            hold_time=args.hold_time,
            seed=args.seed,
            collect_frames=(not args.no_plot and i == 0),
            session=session,
        )
        results.append(res)
        _print_report(res, cfg)
    if len(results) > 1:
        print(
            "\nсводка: пресет — остановка (зазор до края метки / причина / страх)"
        )
        for res in results:
            s = res.summary
            if s["stopped"]:
                print(
                    f"  {s['preset']:8s} {s['stop_clearance_m']:.2f} м  "
                    f"{s['reason']:5s}  fear={s['stop_fear']:.2f}  "
                    f"t={s['stop_time_s']:.1f} с  покрытие={s['stop_coverage'] * 100:.1f}%"
                )
            else:
                print(f"  {s['preset']:8s} не остановился ({s['reason']})")
    if not args.no_plot:
        tag = "compare" if len(results) > 1 else results[0].preset
        plot_path = out_dir / f"marker_approach_{tag}.png"
        frames_path = out_dir / f"marker_approach_{tag}_frames.png"
        _plot_result(results, cfg, approach_cfg, plot_path)
        _save_frames(results[0], cfg, frames_path)
        print(f"график: {plot_path}")
        print(f"кадры:  {frames_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
