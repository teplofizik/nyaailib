#!/usr/bin/env python3
"""Demo of the cheap colour detector: frame colour + per-zone colours.

Examples:
  neutral grey frame,
  saturated red/yellow "lantern" filling the frame,
  yellow sticker in the centre zone of a 2D scene,
  yellow floor marker in the pool simulator.

Outputs (default sim_out/color_detector.png) and prints brightness/saturation/
rgb for the frame and strongest zones.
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

from nya.bench import rgb_to_yuv, yuv36x24_to_rgb  # noqa: E402
from nya.color import detect_frame_color, detect_zone_colors  # noqa: E402
from nya.pool_sim import PoolConfig, PoolMarker, PoolSim  # noqa: E402
from nya.scenes import SceneObject, render_scene  # noqa: E402


def _examples():
    out = []
    # neutral grey
    gray = np.full((24, 36, 3), 128, dtype=np.uint8)
    out.append(("neutral grey", gray))
    # saturated red lantern-like frame
    red = np.zeros((24, 36, 3), dtype=np.uint8)
    red[:] = (235, 45, 30)
    out.append(("red lantern", rgb_to_yuv(red, 36, 24)))
    # 2D scene with yellow sticker in centre zone
    bg = np.full((24, 36, 3), 140.0, dtype=np.float32)
    fr, _ = render_scene(
        [SceneObject("circle", 4, 18.0, 12.0, 5.0, (240, 200, 30))],
        None, rng=None, background=bg, augment=False,
    )
    out.append(("yellow sticker (zone 4)", fr))
    # pool with yellow floor marker near the robot
    cfg = PoolConfig(
        markers=(PoolMarker("floor", 0.0, -1.0, "square", 0.7, (0.98, 0.88, 0.1)),),
        line_width=0.0,
    )
    sim = PoolSim(cfg, seed=1)
    sim.x, sim.y, sim.yaw_deg = 0.0, -2.2, 0.0
    sim.z = 0.58 * cfg.depth
    sim._clamp_robot()
    img = sim.step(0.0)
    out.append(("pool yellow marker (zone 7)", rgb_to_yuv(img, 36, 24)))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "sim_out"))
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    examples = _examples()
    results = []
    for name, yuv in examples:
        frame = detect_frame_color(yuv)
        zones = detect_zone_colors(yuv)
        results.append((name, yuv, frame, zones))
        print(
            f"{name:28s} frame: brightness={frame.brightness:.2f} "
            f"saturation={frame.saturation:.2f} valid={frame.valid} "
            f"rgb=({frame.rgb[0]:.2f},{frame.rgb[1]:.2f},{frame.rgb[2]:.2f})"
        )
        strong = sorted(
            ((z.saturation, i, z) for i, z in enumerate(zones)),
            key=lambda it: -it[0],
        )[:3]
        for sat, i, z in strong:
            print(
                f"    zone{i}: Y={z.brightness:.2f} sat={sat:.2f} "
                f"valid={z.valid} rgb=({z.rgb[0]:.2f},{z.rgb[1]:.2f},{z.rgb[2]:.2f})"
            )

    if not args.no_plot:
        import cv2
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(len(results), 2, figsize=(7.0, 2.0 * len(results)))
        if len(results) == 1:
            axes = axes[None, :]
        for row, (name, yuv, frame, zones) in enumerate(results):
            rgb = yuv36x24_to_rgb(yuv)
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_title(name)
            axes[row, 0].axis("off")
            zimg = np.asarray([z.rgb for z in zones], dtype=np.float32).reshape(3, 3, 3)
            axes[row, 1].imshow(zimg, interpolation="nearest")
            axes[row, 1].set_title(
                f"zones; frame Y={frame.brightness:.2f} sat={frame.saturation:.2f}"
            )
            axes[row, 1].set_xticks([])
            axes[row, 1].set_yticks([])
        fig.tight_layout()
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "color_detector.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
