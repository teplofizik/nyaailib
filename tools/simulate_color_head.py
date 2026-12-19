#!/usr/bin/env python3
"""Closed-loop demo/evaluation of the optional per-colour line head.

The head (`nya.color_head`, artifact `models/vision/color_head_36x24.npz`) is
the second, optional line-perception variant kept alongside the shipped
30-output vision model.  This CLI runs it on:

  * single-line pool scenes (all 6 line colours, straight or S-curve),
    selecting the line colour itself via argmax presence unless
    `--known-color` is passed;
  * multi-line crossing scene (target colour known, like the classical
    colour-selective detector experiment).

Examples:
  python tools/simulate_color_head.py --task single --color yellow
  python tools/simulate_color_head.py --task single --path s --color all
  python tools/simulate_color_head.py --task multi --lines 3 --background tiles
  python tools/simulate_color_head.py --task both --max-time 30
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

from nya.color_head import ColorHead, DEFAULT_HEAD_PATH  # noqa: E402
from nya.line_follow import LineFollowerConfig, run_line_follow  # noqa: E402
from nya.multiline import multiline_config  # noqa: E402
from nya.pool_sim import (  # noqa: E402
    BACKGROUND_STYLES,
    PoolConfig,
    s_curve_path,
)
from nya.vision import LINE_COLORS  # noqa: E402


def _passed(res) -> bool:
    s = res.summary
    path_len = max(float(s.get("path_length_m", 0.0)), 1e-6)
    coverage = float(s.get("distance_m", 0.0)) / path_len
    return bool(
        (s.get("reason") == "end_of_line" or coverage >= 0.82)
        and float(s.get("lateral_max_cm", 999.0)) < 25.0
    )


def _perception(head: ColorHead, target_color: str | None):
    def perceive(yuv: np.ndarray, _cfg: LineFollowerConfig):
        out = head(yuv)
        if target_color is not None:
            p, off = out.for_color(target_color)
            color = target_color if p >= 0.5 else "none"
        else:
            color, p, off = out.best()
            if p < 0.5:
                color = "none"
        return float(p), float(off), str(color)

    return perceive


def _print_row(tag: str, res, extra: str = "") -> None:
    s = res.summary
    path_len = max(float(s.get("path_length_m", 0.0)), 1e-6)
    coverage = float(s.get("distance_m", 0.0)) / path_len
    print(
        f"{tag:34s} {'PASS' if _passed(res) else 'FAIL':4s} "
        f"cov={coverage:4.0%} latmax={float(s.get('lateral_max_cm', 0.0)):5.1f}cm "
        f"det={float(s.get('detect_rate', 0.0)):4.0%} "
        f"mae={float(s.get('offset_mae', 0.0)):.3f} "
        f"color={float(s.get('color_acc', 0.0)):4.0%} "
        f"t={float(s.get('duration_s', 0.0)):4.1f}s "
        f"{s.get('reason', '')} {extra}"
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", choices=("single", "multi", "both"), default="both")
    p.add_argument("--head", default=str(DEFAULT_HEAD_PATH),
                   help="path to color_head_*.npz weights")
    p.add_argument("--color", default="all",
                   choices=list(LINE_COLORS) + ["all"],
                   help="single-line colour(s)")
    p.add_argument("--path", choices=("straight", "s"), default="straight")
    p.add_argument("--background", default="tiles", choices=list(BACKGROUND_STYLES))
    p.add_argument("--lines", type=int, choices=(2, 3), default=3,
                   help="number of crossing lines for --task multi")
    p.add_argument("--known-color", action="store_true",
                   help="single-line mode: use the true colour instead of "
                        "argmax presence selection")
    p.add_argument("--max-time", type=float, default=45.0)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    head = ColorHead(path=args.head)

    if args.task in ("single", "both"):
        colors = list(LINE_COLORS) if args.color == "all" else [args.color]
        print(f"=== color_head single-line: path={args.path} bg={args.background} "
              f"select={'known' if args.known_color else 'argmax'} ===")
        for color in colors:
            line_path = None
            if args.path == "s":
                line_path = s_curve_path(
                    5.0, 7.0, amplitude=0.9, wavelength=5.4,
                )
            cfg = PoolConfig(
                line_color_name=color,
                line_path=line_path,
                background_style=args.background,
                markers=(),
            )
            fcfg = LineFollowerConfig(
                target_color=None, use_color_selector=False,
            )
            res = run_line_follow(
                cfg, fcfg, max_time=args.max_time, seed=args.seed,
                perception=_perception(
                    head, color if args.known_color else None
                ),
            )
            res.summary["perception"] = "color_head"
            _print_row(f"single {color} {args.path} {args.background}", res)

    if args.task in ("multi", "both"):
        targets = ("yellow", "red", "blue")[: max(2, min(3, int(args.lines)))]
        print(f"=== color_head multi-line: lines={args.lines} "
              f"bg={args.background} ===")
        for target in targets:
            cfg = multiline_config(
                target, count=args.lines, background_style=args.background,
            )
            fcfg = LineFollowerConfig(
                target_color=target,
                use_color_selector=False,
                lost_grace=0.7,
            )
            res = run_line_follow(
                cfg, fcfg, max_time=args.max_time, seed=args.seed,
                perception=_perception(head, target),
            )
            res.summary["perception"] = "color_head"
            _print_row(f"multi {target} {args.lines} {args.background}", res)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
