"""Synthetic training data from the 3D underwater pool simulator.

Each sample: random pool config (size, wall/floor colours, water clarity,
noise, blur, sway, camera pitch/FOV), random line (colour, width, orientation,
straight or bent, sometimes absent) and random markers; a robot pose (varied
depth, near/along the line or arbitrary) is sampled and the frame is rendered
at render_w x render_h RGB, converted to the 36x24 YUV model input, and paired
with analytic labels (line head + 3x3 marker zones) from PoolSim that take the
water visibility and the 36x24 projection into account.
"""

from __future__ import annotations

import math

import numpy as np

from .bench import rgb_to_yuv, rgb_to_yuv36x24  # noqa: F401 (re-export)
from .pool_sim import (
    BACKGROUND_STYLES,
    PoolConfig,
    PoolLine,
    PoolMarker,
    PoolRing,
    PoolSim,
    SURFACE_NAMES,
    default_line_path,
)
from .vision import LINE_COLORS, VISION_OUTPUT_COUNT, VisionLabels, labels_to_targets

WALL_PALETTE = [
    (0.62, 0.74, 0.80),
    (0.80, 0.82, 0.82),
    (0.78, 0.74, 0.62),
    (0.64, 0.78, 0.66),
    (0.56, 0.60, 0.63),
    (0.78, 0.68, 0.72),
    (0.68, 0.72, 0.82),
    (0.76, 0.78, 0.68),
    (0.50, 0.66, 0.74),
    (0.82, 0.78, 0.70),
    (0.38, 0.54, 0.62),
    (0.44, 0.58, 0.50),
    (0.58, 0.46, 0.42),
    (0.30, 0.44, 0.66),
    (0.52, 0.50, 0.60),
]
WATER_PALETTE = [
    (0.05, 0.27, 0.35),
    (0.03, 0.22, 0.30),
    (0.06, 0.30, 0.32),
    (0.04, 0.24, 0.38),
    (0.08, 0.30, 0.36),
    (0.05, 0.25, 0.28),
]
MARKER_PALETTE = [
    (0.95, 0.86, 0.12),
    (0.90, 0.20, 0.15),
    (0.12, 0.85, 0.30),
    (0.15, 0.55, 0.95),
    (0.95, 0.45, 0.10),
    (0.92, 0.92, 0.92),
    (0.85, 0.25, 0.80),
    (0.10, 0.80, 0.85),
]
RING_PALETTE = [
    (0.98, 0.62, 0.08),
    (0.96, 0.88, 0.10),
    (0.10, 0.86, 0.92),
    (0.16, 0.90, 0.32),
    (0.95, 0.14, 0.12),
    (0.94, 0.94, 0.94),
    (0.90, 0.30, 0.86),
]


def _jitter(rng: np.random.Generator, color, amount: float = 0.05):
    arr = np.asarray(color, dtype=np.float64) + rng.uniform(-amount, amount, size=3)
    return tuple(float(v) for v in np.clip(arr, 0.02, 0.98))


def _clip_ray(px, py, dx, dy, xmin, xmax, ymin, ymax):
    tmin, tmax = -1e30, 1e30
    for p, d, lo, hi in ((px, dx, xmin, xmax), (py, dy, ymin, ymax)):
        if abs(d) < 1e-9:
            if p < lo or p > hi:
                return None
        else:
            t1 = (lo - p) / d
            t2 = (hi - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin, tmax


def _smooth_curved_path(rng: np.random.Generator, width: float, length: float):
    """Random smooth curved polyline (arc or S-curve) inside the pool, or None.

    Curves are generated in a local frame along the pool's long direction and
    fitted inside the floor rectangle with a margin; heading changes cover
    gentle bends up to ~110 degrees so the robot has to steer continuously.
    """
    xmin, xmax = -width * 0.5 + 0.25, width * 0.5 - 0.25
    ymin, ymax = -length * 0.5 + 0.25, length * 0.5 - 0.25
    size = min(width, length)
    for _ in range(12):
        kind = "arc" if rng.uniform() < 0.5 else "s"
        phi = math.radians(rng.uniform(-55.0, 55.0))
        du, dv = math.sin(phi), math.cos(phi)      # base direction (mostly +Y)
        nu, nv = math.cos(phi), -math.sin(phi)     # lateral normal
        if kind == "arc":
            span = float(rng.uniform(0.35, 0.80) * size)
            theta = math.radians(rng.uniform(35.0, 110.0)) * float(rng.choice([-1.0, 1.0]))
            radius = span / max(abs(theta), 1e-3)
            ts = np.linspace(-0.5, 0.5, 25) * span
            lu = radius * np.sin(ts / radius)
            lv = radius * (1.0 - np.cos(ts / radius)) * np.sign(theta)
            lu -= lu.mean()
            lv -= lv.mean()
        else:
            span = float(rng.uniform(0.55, 1.0) * size)
            amp = float(rng.uniform(0.18, 0.42) * size)
            wavelength = float(rng.uniform(0.55, 1.05) * span)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            ts = np.linspace(-0.5, 0.5, 33) * span
            lu = ts.copy()
            lv = amp * np.sin(2.0 * math.pi * ts / wavelength + phase)
            lv -= lv.mean()
        corners = [(u, v) for u in (lu.min(), lu.max()) for v in (lv.min(), lv.max())]
        wx = [u * du + v * nu for u, v in corners]
        wy = [u * dv + v * nv for u, v in corners]
        lo_x, hi_x = xmin - min(wx), xmax - max(wx)
        lo_y, hi_y = ymin - min(wy), ymax - max(wy)
        if lo_x > hi_x or lo_y > hi_y:
            continue
        cx = float(rng.uniform(lo_x, hi_x))
        cy = float(rng.uniform(lo_y, hi_y))
        xs = cx + lu * du + lv * nu
        ys = cy + lu * dv + lv * nv
        if np.any(xs < xmin - 1e-6) or np.any(xs > xmax + 1e-6):
            continue
        if np.any(ys < ymin - 1e-6) or np.any(ys > ymax + 1e-6):
            continue
        return [(float(x), float(y)) for x, y in zip(xs, ys)]
    return None


def random_line_path(rng: np.random.Generator, width: float, length: float):
    """Returns a polyline inside the pool (empty for 'no line').

    Mix of straight lines (random orientation), bent V polylines and smooth
    curved lines (arcs / S-curves) so the vision model sees the line turning
    away to the side, not just straight segments.
    """
    xmin, xmax = -width * 0.5 + 0.25, width * 0.5 - 0.25
    ymin, ymax = -length * 0.5 + 0.25, length * 0.5 - 0.25
    if rng.uniform() < 0.12:
        return []
    shape = rng.uniform()
    if shape < 0.42:
        # straight line with random orientation and lateral position
        ang = math.radians(rng.uniform(-82.0, 82.0))
        dx, dy = math.sin(ang), math.cos(ang)
        cx = rng.uniform(-0.28 * width, 0.28 * width)
        cy = rng.uniform(-0.28 * length, 0.28 * length)
        clip = _clip_ray(cx, cy, dx, dy, xmin, xmax, ymin, ymax)
        if clip is not None and clip[1] - clip[0] > 1.0:
            t0, t1 = clip
            return [(cx + dx * t0, cy + dy * t0), (cx + dx * t1, cy + dy * t1)]
    elif shape < 0.60:
        # bent polyline: two segments meeting at a vertex
        for _ in range(4):
            vx = rng.uniform(xmin + 0.1 * width, xmax - 0.1 * width)
            vy = rng.uniform(ymin + 0.1 * length, ymax - 0.1 * length)
            a1 = math.radians(rng.uniform(-70.0, 70.0))
            a2 = a1 + math.radians(rng.choice([-1.0, 1.0]) * rng.uniform(32.0, 72.0))
            d1 = (math.sin(a1), math.cos(a1))
            d2 = (math.sin(a2), math.cos(a2))
            c_back = _clip_ray(vx, vy, -d1[0], -d1[1], xmin, xmax, ymin, ymax)
            c_fwd = _clip_ray(vx, vy, d2[0], d2[1], xmin, xmax, ymin, ymax)
            if c_back is None or c_fwd is None:
                continue
            t_back = -c_back[0]  # distance along -d1
            t_fwd = c_fwd[1]
            if t_back > 0.6 and t_fwd > 0.6:
                p0 = (vx - d1[0] * t_back, vy - d1[1] * t_back)
                p2 = (vx + d2[0] * t_fwd, vy + d2[1] * t_fwd)
                return [p0, (vx, vy), p2]
    else:
        # smooth curved line: arc or S-curve (forces steering)
        curve = _smooth_curved_path(rng, width, length)
        if curve is not None:
            return curve
    # fallback: straight along Y through the centre
    return [(0.0, ymin), (0.0, ymax)]


def random_markers(rng: np.random.Generator, cfg: PoolConfig) -> tuple[PoolMarker, ...]:
    if rng.uniform() < 0.15:
        return ()
    count = int(rng.integers(1, 8))
    markers: list[PoolMarker] = []
    w, l, d = cfg.width, cfg.length, cfg.depth
    for _ in range(count):
        if rng.uniform() < 0.50:
            surface = "floor"
        else:
            surface = SURFACE_NAMES[1 + int(rng.integers(0, len(SURFACE_NAMES) - 1))]
        shape = "circle" if rng.uniform() < 0.55 else "square"
        color = _jitter(rng, MARKER_PALETTE[int(rng.integers(0, len(MARKER_PALETTE)))], 0.04)
        if surface == "floor":
            size = float(rng.uniform(0.38, min(1.0, w * 0.32)))
            if w / 2 - size - 0.2 <= 0 or l / 2 - size - 0.2 <= 0:
                continue
            a = float(rng.uniform(-w / 2 + size + 0.2, w / 2 - size - 0.2))
            b = float(rng.uniform(-l / 2 + size + 0.2, l / 2 - size - 0.2))
        elif surface in ("wall_x-", "wall_x+"):
            size = float(rng.uniform(0.38, min(0.95, d * 0.62, l * 0.28)))
            if l / 2 - size - 0.2 <= 0 or d - size - 0.2 <= size + 0.1:
                continue
            a = float(rng.uniform(-l / 2 + size + 0.2, l / 2 - size - 0.2))
            b = float(rng.uniform(size + 0.15, d - size - 0.15))
        else:
            size = float(rng.uniform(0.38, min(0.95, d * 0.62, w * 0.28)))
            if w / 2 - size - 0.2 <= 0 or d - size - 0.2 <= size + 0.1:
                continue
            a = float(rng.uniform(-w / 2 + size + 0.2, w / 2 - size - 0.2))
            b = float(rng.uniform(size + 0.15, d - size - 0.15))
        markers.append(PoolMarker(surface, a, b, shape, size, color))
    return tuple(markers)


def random_rings(
    rng: np.random.Generator, width: float, length: float, depth: float
) -> tuple[PoolRing, ...]:
    """1-2 upright ring/gate targets (or none) for ring-passing training."""
    if rng.uniform() < 0.18:
        return ()
    max_out = min(0.88, width * 0.24, depth * 0.34)
    if max_out < 0.38:
        return ()
    count = 2 if (length > 5.5 and rng.uniform() < 0.22) else 1
    rings: list[PoolRing] = []
    for _ in range(count * 4):
        if len(rings) >= count:
            break
        thickness = float(rng.uniform(0.08, 0.16))
        r_in_max = max_out - thickness
        if r_in_max < 0.28:
            continue
        r_in = float(rng.uniform(0.28, r_in_max))
        r_out = r_in + thickness
        xlim = width * 0.5 - r_out - 0.22
        zmin = r_out + 0.16
        zmax = depth - 0.16 - r_out
        if xlim <= 0.05 or zmax <= zmin:
            continue
        x = float(rng.uniform(-xlim, xlim))
        z = float(rng.uniform(zmin, zmax))
        y = float(rng.uniform(-length * 0.22, length * 0.36))
        if any(abs(y - r.y) < 1.3 for r in rings):
            continue
        color = _jitter(rng, RING_PALETTE[int(rng.integers(0, len(RING_PALETTE)))], 0.03)
        rings.append(PoolRing(x, y, z, r_in, thickness, color))
    return tuple(rings)


def _crossing_line_path(
    rng: np.random.Generator,
    target_path: list[tuple[float, float]],
    width: float,
    length: float,
    margin: float = 0.25,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """A straight line through a random point of `target_path`, clipped to the pool."""
    seg_lens = [
        math.hypot(target_path[i + 1][0] - target_path[i][0],
                   target_path[i + 1][1] - target_path[i][1])
        for i in range(len(target_path) - 1)
    ]
    if not seg_lens or sum(seg_lens) <= 1e-6:
        return None
    pick = float(rng.uniform(0.0, sum(seg_lens)))
    acc = 0.0
    px = py = 0.0
    for i, sl in enumerate(seg_lens):
        if pick <= acc + sl or i == len(seg_lens) - 1:
            t = (pick - acc) / max(sl, 1e-9)
            ax, ay = target_path[i]
            bx, by = target_path[i + 1]
            px, py = ax + (bx - ax) * t, ay + (by - ay) * t
            break
        acc += sl
    # avoid nearly parallel lines (a crossing should be visually distinct)
    tangent = (target_path[-1][0] - target_path[0][0],
               target_path[-1][1] - target_path[0][1])
    base_ang = math.atan2(tangent[1], tangent[0])
    ang = base_ang + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.25))
    dx, dy = math.cos(ang), math.sin(ang)
    xmin, xmax = -width * 0.5 + margin, width * 0.5 - margin
    ymin, ymax = -length * 0.5 + margin, length * 0.5 - margin
    tmin, tmax = -1e9, 1e9
    for p, d, lo, hi in ((px, dx, xmin, xmax), (py, dy, ymin, ymax)):
        if abs(d) < 1e-6:
            if p < lo or p > hi:
                return None
        else:
            t1, t2 = (lo - p) / d, (hi - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
    if tmax - tmin < 1.2:
        return None
    p1 = (px + dx * tmin, py + dy * tmin)
    p2 = (px + dx * tmax, py + dy * tmax)
    if not all(math.isfinite(v) for v in (*p1, *p2)):
        return None
    return p1, p2


def random_pool_config(rng: np.random.Generator, render_w: int = 120, render_h: int = 90,
                       *, noisy: bool = True,
                       multi_line_prob: float = 0.0) -> PoolConfig:
    width = float(rng.uniform(3.2, 7.5))
    length = float(rng.uniform(4.5, 11.0))
    depth = float(rng.uniform(1.2, 4.0))
    wall = _jitter(rng, WALL_PALETTE[int(rng.integers(0, len(WALL_PALETTE)))], 0.04)
    wall = tuple(min(v, 0.84) for v in wall)
    # floor is usually lighter than walls, but sometimes contrasting; it stays
    # noticeably darker than the white line so white lines remain visible
    if rng.uniform() < 0.7:
        floor = tuple(float(v) for v in np.clip(np.array(wall) * rng.uniform(0.92, 1.08) + 0.03, 0.05, 0.80))
    else:
        floor = tuple(min(v, 0.80) for v in _jitter(rng, WALL_PALETTE[int(rng.integers(0, len(WALL_PALETTE)))], 0.04))
    water = _jitter(rng, WATER_PALETTE[int(rng.integers(0, len(WATER_PALETTE)))], 0.02)
    surface = (float(rng.uniform(0.62, 0.90)), float(rng.uniform(0.80, 0.97)),
               float(rng.uniform(0.80, 0.97)))
    # occasionally a murky pool / noisy blurry camera for robustness
    if rng.uniform() < 0.15:
        visibility = float(rng.uniform(1.4, 3.0))
        noise = float(rng.uniform(4.0, 9.0)) if noisy else 0.0
        blur = float(rng.uniform(0.4, 1.0))
    else:
        visibility = float(rng.uniform(2.4, 16.0))
        noise = float(rng.uniform(0.3, 6.5)) if noisy else 0.0
        blur = float(rng.uniform(0.0, 0.85))
    # diverse floor/wall materials: checker tiles, plain plaster, stripes, bricks
    style_weights = np.array([0.25, 0.25, 0.20, 0.30], dtype=np.float64)
    style_weights /= style_weights.sum()
    bg_style = BACKGROUND_STYLES[int(rng.choice(len(BACKGROUND_STYLES), p=style_weights))]
    if rng.uniform() < 0.45:
        wall_style = BACKGROUND_STYLES[int(rng.integers(0, len(BACKGROUND_STYLES)))]
    else:
        wall_style = bg_style
    pattern_contrast = float(rng.uniform(0.25, 1.25))
    tile_size = float(rng.uniform(0.18, 0.95))
    cfg = PoolConfig(
        width=width,
        length=length,
        depth=depth,
        render_w=int(render_w),
        render_h=int(render_h),
        hfov_deg=float(rng.uniform(62.0, 96.0)),
        cam_pitch_deg=float(rng.uniform(12.0, 60.0)),
        cam_roll_deg=float(rng.uniform(-10.0, 10.0)),
        visibility=visibility,
        noise=noise,
        blur=blur,
        sway=float(rng.uniform(0.0, 0.7)),
        caustics=float(rng.uniform(0.0, 0.32)),
        vignette=float(rng.uniform(0.0, 0.32)),
        line_width=float(rng.uniform(0.08, 0.20)),
        line_color_name=LINE_COLORS[int(rng.integers(0, len(LINE_COLORS)))],
        tile_size=tile_size,
        background_style=bg_style,
        wall_style=wall_style,
        pattern_contrast=pattern_contrast,
        rings=random_rings(rng, width, length, depth),
        water_color=water,
        floor_color=floor,
        wall_color=wall,
        surface_color=surface,
    )
    cfg.line_path = tuple(random_line_path(rng, width, length))
    if multi_line_prob > 0.0 and rng.uniform() < multi_line_prob:
        target_color = cfg.line_color_name
        target_path = list(cfg.line_path)
        n_extra = 2 if rng.uniform() < 0.35 else 1
        colors = [c for c in LINE_COLORS if c != target_color]
        order = rng.permutation(len(colors))
        lines = [PoolLine(target_color, tuple(target_path), cfg.line_width)]
        for idx in order:
            if len(lines) >= 1 + n_extra:
                break
            py = _crossing_line_path(rng, target_path, width, length)
            if py is not None:
                lines.append(PoolLine(colors[int(idx)], py, cfg.line_width))
        if len(lines) > 1:
            # keep target addressable by colour; randomise which line is on top
            perm = rng.permutation(len(lines))
            cfg.lines = tuple(lines[int(i)] for i in perm)
            cfg.line_target_color = target_color
            cfg.line_label_rule = "center"
    cfg.markers = random_markers(rng, cfg)
    return cfg


def _sample_robot_pose(rng: np.random.Generator, sim: PoolSim) -> None:
    c = sim.cfg
    xmin, xmax = -c.width * 0.5 + 0.3, c.width * 0.5 - 0.3
    ymin, ymax = -c.length * 0.5 + 0.3, c.length * 0.5 - 0.3
    z = float(rng.uniform(0.24, max(0.26, c.depth - 0.12)))
    if c.rings and rng.uniform() < 0.72:
        # face a ring/gate from a random distance, lateral and height offset
        ring = c.rings[int(rng.integers(0, len(c.rings)))]
        if rng.uniform() < 0.35:
            dist = float(rng.uniform(0.95, 2.2))
        else:
            dist = float(rng.uniform(2.2, 5.5))
        # approach from whichever side of the ring has room inside the pool
        if ring.y - dist >= ymin:
            y0 = ring.y - dist
        elif ring.y + dist <= ymax:
            y0 = ring.y + dist
        else:
            y0 = float(ring.y + (dist if ring.y < 0 else -dist))
            y0 = float(np.clip(y0, ymin, ymax))
        lat = float(np.clip(rng.normal(0.0, 0.9), -1.9, 1.9))
        x0 = float(np.clip(ring.x + lat, -c.width * 0.5 + 0.35, c.width * 0.5 - 0.35))
        dz = float(rng.uniform(-0.10, 0.80))
        z0 = float(np.clip(ring.z + dz, 0.24, c.depth - 0.12))
        bearing = math.degrees(math.atan2(ring.x - x0, ring.y - y0))
        if rng.uniform() < 0.6:
            yaw = bearing + float(rng.normal(0.0, 18.0))
        else:
            yaw = bearing + float(rng.uniform(-45.0, 45.0))
        sim.x, sim.y, sim.z, sim.yaw_deg = x0, y0, z0, yaw
        sim._clamp_robot()
        return
    path = default_line_path(c)
    near_line = len(path) >= 2 and rng.uniform() < 0.72
    if near_line:
        seg_lens = [math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                    for i in range(len(path) - 1)]
        pick = rng.uniform(0.0, sum(seg_lens))
        acc = 0.0
        for i, sl in enumerate(seg_lens):
            if pick <= acc + sl or i == len(seg_lens) - 1:
                t = (pick - acc) / max(sl, 1e-9)
                ax, ay = path[i]
                bx, by = path[i + 1]
                px = ax + (bx - ax) * t
                py = ay + (by - ay) * t
                dx = (bx - ax) / max(sl, 1e-9)
                dy = (by - ay) / max(sl, 1e-9)
                break
            acc += sl
        delta = float(np.clip(rng.normal(0.0, 0.50), -1.25, 1.25))
        x = float(px - dy * delta)
        y = float(py + dx * delta)
        yaw = math.degrees(math.atan2(dx, dy))
        r = rng.uniform()
        if r < 0.45:
            yaw += float(rng.normal(0.0, 18.0))
        elif r < 0.80:
            yaw += float(rng.uniform(-75.0, 75.0))
        else:
            # lagging/leading heading like a follower cutting a bend
            yaw += float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 85.0))
    else:
        x = float(rng.uniform(xmin, xmax))
        y = float(rng.uniform(ymin, ymax))
        yaw = float(rng.uniform(0.0, 360.0))
    sim.x = float(np.clip(x, xmin, xmax))
    sim.y = float(np.clip(y, ymin, ymax))
    sim.z = z
    sim.yaw_deg = yaw
    sim._clamp_robot()


def sample_pool_frame(rng: np.random.Generator, render_w: int = 120,
                      render_h: int = 90, *, width: int = 36,
                      height: int = 24,
                      multi_line_prob: float = 0.0) -> tuple[np.ndarray, VisionLabels]:
    """One synthetic training sample: (height x width YUV u8 [H,W,3], labels)."""
    cfg = random_pool_config(
        rng, render_w, render_h, multi_line_prob=multi_line_prob
    )
    sim = PoolSim(cfg, seed=int(rng.integers(0, 1_000_000_000)))
    sim.time = float(rng.uniform(0.0, 8.0))
    _sample_robot_pose(rng, sim)
    rgb = sim.render()
    yuv = rgb_to_yuv(rgb, width, height)
    labels = sim.vision_labels()
    return yuv, labels


def generate_pool_dataset(n: int, seed: int, render_w: int = 120,
                          render_h: int = 90, *, width: int = 36,
                          height: int = 24,
                          multi_line_prob: float = 0.0):
    """Returns (frames NCHW u8 [N,3,H,W], labels list, targets [N,30])."""
    rng = np.random.default_rng(seed)
    frames = np.empty((n, 3, height, width), dtype=np.uint8)
    targets = np.empty((n, VISION_OUTPUT_COUNT), dtype=np.float32)
    labels: list[VisionLabels] = []
    for i in range(n):
        yuv, lab = sample_pool_frame(
            rng, render_w, render_h, width=width, height=height,
            multi_line_prob=multi_line_prob,
        )
        frames[i] = yuv.transpose(2, 0, 1)
        targets[i] = labels_to_targets(lab)
        labels.append(lab)
    return frames, labels, targets
