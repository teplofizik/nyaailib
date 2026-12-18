"""Software 3D underwater pool simulator (ray-cast box renderer).

A separate signal source for the test bench (tools/nya_bench.py) and for
synthetic training data: a small underwater robot with a camera inside a
rectangular pool. Configurable pool size, water clarity (distance attenuation
+ fog), camera mount pitch, camera noise, caustics and robot sway. The floor
has a constant-width coloured line (polyline); markers (circles/squares) can be
placed on the floor or walls.

World axes: X across the pool, Y along the pool, Z up. Floor z=0, water surface
z=depth. Camera looks along +Y at yaw=0, pitched down by `cam_pitch_deg`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .bench import FrameSource, SourceFrame, rgb_to_yuv36x24
from .vision import LINE_COLORS, VisionLabels

FLOOR, SURFACE, WALL_X_MINUS, WALL_X_PLUS, WALL_Y_MINUS, WALL_Y_PLUS = range(6)
SURFACE_FACE = {
    "floor": FLOOR,
    "wall_x-": WALL_X_MINUS,
    "wall_x+": WALL_X_PLUS,
    "wall_y-": WALL_Y_MINUS,
    "wall_y+": WALL_Y_PLUS,
}
SURFACE_NAMES = tuple(SURFACE_FACE.keys())

LINE_PALETTE = {
    "red": (0.90, 0.12, 0.10),
    "yellow": (0.96, 0.82, 0.08),
    "green": (0.10, 0.86, 0.22),
    "blue": (0.12, 0.34, 0.96),
    "white": (0.97, 0.97, 0.97),
    "black": (0.03, 0.03, 0.03),
}


@dataclass
class PoolMarker:
    surface: str = "wall_y+"  # floor | wall_x- | wall_x+ | wall_y- | wall_y+
    a: float = 0.0
    b: float = 0.0
    shape: str = "circle"  # circle | square
    size: float = 0.4
    color: tuple[float, float, float] = (0.95, 0.85, 0.15)


@dataclass
class PoolConfig:
    width: float = 5.0       # X, metres
    length: float = 7.0      # Y, metres
    depth: float = 2.2       # Z, metres (water surface)
    render_w: int = 160
    render_h: int = 120
    hfov_deg: float = 80.0
    cam_pitch_deg: float = 28.0  # camera tilt down, degrees
    cam_roll_deg: float = 0.0
    visibility: float = 7.0  # water clarity, metres (distance where contrast ~5%)
    noise: float = 3.0       # additive camera noise sigma (u8 units)
    blur: float = 0.45       # small optical blur sigma, px (0 = off)
    sway: float = 0.20       # robot/camera instability 0..1
    caustics: float = 0.18   # underwater light pattern strength 0..1
    vignette: float = 0.18   # lens vignette strength
    line_width: float = 0.12  # constant physical line width, metres
    line_color_name: str = "yellow"
    line_path: tuple[tuple[float, float], ...] | None = None  # None = straight along Y at x=0
    markers: tuple[PoolMarker, ...] | None = None  # None = default markers
    tile_size: float = 0.4
    water_color: tuple[float, float, float] = (0.05, 0.27, 0.35)
    floor_color: tuple[float, float, float] = (0.62, 0.76, 0.80)
    wall_color: tuple[float, float, float] = (0.62, 0.74, 0.80)
    surface_color: tuple[float, float, float] = (0.72, 0.93, 0.96)
    forward_speed: float = 0.65   # m/s at full joystick
    turn_rate_deg: float = 65.0   # deg/s at full joystick
    vertical_speed: float = 0.35  # m/s at full vertical control


def default_line_path(cfg: PoolConfig) -> list[tuple[float, float]]:
    if cfg.line_path is not None:
        return list(cfg.line_path)
    y0 = -0.46 * cfg.length
    y1 = 0.46 * cfg.length
    return [(0.0, y0), (0.0, y1)]


def s_curve_path(
    width: float,
    length: float,
    amplitude: float = 0.9,
    wavelength: float = 5.4,
    margin: float = 0.30,
    samples: int = 64,
) -> tuple[tuple[float, float], ...]:
    """S-shaped ("snake") floor line inside the pool.

    Starts on the left lane heading roughly along +Y, then curves right, left
    and right again so a follower has to steer continuously.  The amplitude is
    clamped to stay clear of the side walls; points are ordered from -Y to +Y.
    """
    xmax = max(0.05, width * 0.5 - margin - 0.1)
    amp = float(min(max(amplitude, 0.05), xmax))
    y0 = -length * 0.5 + margin
    y1 = length * 0.5 - margin
    ys = np.linspace(y0, y1, max(4, int(samples)) + 1)
    xs = -amp * np.cos(2.0 * math.pi * (ys - y0) / max(wavelength, 0.5))
    return tuple((float(x), float(y)) for x, y in zip(xs, ys))


def default_markers(cfg: PoolConfig) -> list[PoolMarker]:
    if cfg.markers is not None:
        return list(cfg.markers)
    w, l, d = cfg.width, cfg.length, cfg.depth
    s = min(0.90, max(0.40, d * 0.36))
    return [
        PoolMarker("wall_y+", 0.0, d * 0.56, "circle", s, (0.95, 0.86, 0.12)),
        PoolMarker("wall_x-", l * 0.18, d * 0.48, "square", s * 0.85, (0.90, 0.20, 0.15)),
        PoolMarker("wall_x+", -l * 0.18, d * 0.48, "square", s * 0.85, (0.12, 0.85, 0.30)),
        PoolMarker("wall_y-", 0.0, d * 0.55, "circle", s * 0.9, (0.20, 0.55, 0.95)),
        PoolMarker("floor", min(w * 0.24, w / 2 - 0.35), l * 0.20, "circle",
                   min(0.55, w * 0.11), (0.95, 0.35, 0.10)),
        PoolMarker("floor", -min(w * 0.22, w / 2 - 0.35), -l * 0.05, "square",
                   min(0.50, w * 0.10), (0.15, 0.75, 0.85)),
    ]


def _smooth_cov(distance: np.ndarray, half: float, aa: float) -> np.ndarray:
    """1 inside (distance < half), 0 outside, smooth edge of width aa."""
    return np.clip((half - distance) / max(aa, 1e-6) + 0.5, 0.0, 1.0).astype(np.float32)


class PoolSim:
    def __init__(self, config: PoolConfig | None = None, seed: int = 1) -> None:
        self.cfg = replace(config) if config is not None else PoolConfig()
        self._validate_config()
        self.rng = np.random.default_rng(seed)
        self._rays_cam: np.ndarray | None = None
        self._vignette_cache: tuple[int, int, np.ndarray] | None = None
        # smooth pseudo-random sway phases (deterministic for a seed)
        self._sway_phases = self.rng.uniform(0.0, 2.0 * math.pi, size=10)
        self.time = 0.0
        self.control = (0.0, 0.0, 0.0)  # forward, turn, vertical in [-1, 1]
        self.reset()

    # -- configuration ------------------------------------------------------
    def _validate_config(self) -> None:
        c = self.cfg
        if c.render_w < 16 or c.render_h < 12 or c.render_w > 640 or c.render_h > 480:
            raise ValueError("render size must be within 16..640 x 12..480")
        if not (2.0 <= c.width <= 40.0 and 2.0 <= c.length <= 60.0 and 0.5 <= c.depth <= 12.0):
            raise ValueError("pool dimensions out of range")
        if not (20.0 <= c.hfov_deg <= 120.0):
            raise ValueError("hfov_deg must be 20..120")
        if c.visibility < 0.1 or c.noise < 0.0 or c.sway < 0.0 or c.caustics < 0.0 or c.line_width < 0.0:
            raise ValueError("negative/zero parameter")
        if c.line_color_name not in LINE_PALETTE:
            raise ValueError(f"unknown line colour {c.line_color_name!r}")
        for name in ("water_color", "floor_color", "wall_color", "surface_color"):
            col = getattr(c, name)
            if len(col) != 3 or any((not np.isfinite(v)) or v < 0.0 or v > 1.0 for v in col):
                raise ValueError(f"{name} must be an RGB triple in 0..1")

    def set_config(self, **kwargs) -> None:
        old = (self.cfg.render_w, self.cfg.render_h, self.cfg.hfov_deg)
        for key, value in kwargs.items():
            if not hasattr(self.cfg, key):
                raise ValueError(f"unknown pool config field {key!r}")
            setattr(self.cfg, key, value)
        self._validate_config()
        new = (self.cfg.render_w, self.cfg.render_h, self.cfg.hfov_deg)
        if new != old:
            self._rays_cam = None
            self._vignette_cache = None
        self._clamp_robot()

    def reset(self) -> None:
        c = self.cfg
        self.x = 0.0
        self.y = -0.30 * c.length
        self.z = 0.58 * c.depth
        self.yaw_deg = 0.0
        self.control = (0.0, 0.0, 0.0)
        self.time = 0.0
        self._clamp_robot()

    def place_on_line(self, offset: float = 0.15) -> None:
        """Places the robot on the floor line `offset` metres from its start,
        heading along the line (yaw = 0 for a line going straight along +Y)."""
        path = default_line_path(self.cfg)
        if len(path) < 2:
            self.reset()
            return
        pts = np.asarray(path, dtype=np.float64)
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        total = float(seg.sum())
        s = float(min(max(offset, 0.0), max(0.0, total - 0.02)))
        acc = 0.0
        px, py = float(pts[0, 0]), float(pts[0, 1])
        heading = (0.0, 1.0)
        for i, sl in enumerate(seg):
            if sl <= 1e-9:
                continue
            if s <= acc + sl or i == len(seg) - 1:
                t = float(min(max((s - acc) / sl, 0.0), 1.0))
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                px, py = ax + (bx - ax) * t, ay + (by - ay) * t
                heading = ((bx - ax) / sl, (by - ay) / sl)
                break
            acc += float(sl)
        self.x = px
        self.y = py
        self.z = 0.58 * self.cfg.depth
        self.yaw_deg = math.degrees(math.atan2(heading[0], heading[1]))
        self.control = (0.0, 0.0, 0.0)
        self._clamp_robot()

    def _clamp_robot(self) -> None:
        c = self.cfg
        mx = max(0.0, c.width / 2.0 - 0.2)
        my = max(0.0, c.length / 2.0 - 0.2)
        zmin = 0.12
        zmax = max(zmin, c.depth - 0.06)
        self.x = float(min(max(self.x, -mx), mx))
        self.y = float(min(max(self.y, -my), my))
        self.z = float(min(max(self.z, zmin), zmax))

    def set_control(self, forward: float = 0.0, turn: float = 0.0, vertical: float = 0.0) -> None:
        self.control = (
            float(np.clip(forward, -1.0, 1.0)),
            float(np.clip(turn, -1.0, 1.0)),
            float(np.clip(vertical, -1.0, 1.0)),
        )

    # -- simulation ---------------------------------------------------------
    def step(self, dt: float, control: tuple[float, float, float] | None = None) -> np.ndarray:
        if control is not None:
            self.set_control(*control)
        dt = float(np.clip(dt, 0.0, 0.5))
        c = self.cfg
        fwd, turn, vert = self.control
        self.yaw_deg += turn * c.turn_rate_deg * dt
        yaw = math.radians(self.yaw_deg)
        speed = fwd * c.forward_speed * dt
        self.x += math.sin(yaw) * speed
        self.y += math.cos(yaw) * speed
        self.z += vert * c.vertical_speed * dt
        self.time += dt
        self._clamp_robot()
        return self.render()

    def _sway_angles(self) -> tuple[float, float, float, float, float]:
        """Small camera shake from motors/instability: (yaw, pitch, roll) deg + pos dx,dz."""
        a = self.cfg.sway
        if a <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        t = self.time
        ph = self._sway_phases
        yaw = a * (0.75 * math.sin(2 * math.pi * 0.31 * t + ph[0]) +
                   0.25 * math.sin(2 * math.pi * 1.90 * t + ph[1])) * 0.8
        pitch = a * (0.75 * math.sin(2 * math.pi * 0.43 * t + ph[2]) +
                     0.25 * math.sin(2 * math.pi * 2.35 * t + ph[3])) * 1.0
        roll = a * (0.80 * math.sin(2 * math.pi * 0.27 * t + ph[4]) +
                    0.20 * math.sin(2 * math.pi * 1.70 * t + ph[5])) * 1.6
        dx = a * 0.005 * math.sin(2 * math.pi * 0.37 * t + ph[6])
        dz = a * 0.004 * math.sin(2 * math.pi * 0.49 * t + ph[7])
        return yaw, pitch, roll, dx, dz

    def _build_rays(self) -> np.ndarray:
        c = self.cfg
        W, H = int(c.render_w), int(c.render_h)
        tan_h = math.tan(math.radians(c.hfov_deg) * 0.5)
        u = (np.arange(W, dtype=np.float32) + 0.5) / W * 2.0 - 1.0
        v = 1.0 - (np.arange(H, dtype=np.float32) + 0.5) / H * 2.0
        xx, yy = np.meshgrid(u * tan_h, v * tan_h * (H / W))
        dirs = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self._rays_cam = dirs.astype(np.float32)
        return self._rays_cam

    def _vignette_mask(self) -> np.ndarray:
        c = self.cfg
        W, H = int(c.render_w), int(c.render_h)
        if self._vignette_cache is not None and self._vignette_cache[0] == W and self._vignette_cache[1] == H:
            return self._vignette_cache[2]
        u = (np.arange(W, dtype=np.float32) + 0.5) / W * 2.0 - 1.0
        v = (np.arange(H, dtype=np.float32) + 0.5) / H * 2.0 - 1.0
        xx, yy = np.meshgrid(u, v)
        r2 = (xx * xx + yy * yy) * 0.5
        mask = (1.0 - c.vignette * r2).astype(np.float32)
        self._vignette_cache = (W, H, mask)
        return mask

    def camera_pose(self):
        """Current camera pose including sway: (origin, rot, tan_h, W, H).

        rot columns are camera right/up/forward axes in world coordinates, so a
        camera-space point maps to world as `origin + cam @ rot.T`, and a world
        point maps to camera space as `(p - origin) @ rot`.
        """
        c = self.cfg
        sw_yaw, sw_pitch, sw_roll, sw_dx, sw_dz = self._sway_angles()
        yaw = math.radians(self.yaw_deg + sw_yaw)
        pitch = math.radians(c.cam_pitch_deg + sw_pitch)
        roll = math.radians(c.cam_roll_deg + sw_roll)
        sy, cy = math.sin(yaw), math.cos(yaw)
        sp, cp = math.sin(pitch), math.cos(pitch)
        sr, cr = math.sin(roll), math.cos(roll)
        forward = np.array([sy * cp, cy * cp, -sp], dtype=np.float32)
        right0 = np.array([cy, -sy, 0.0], dtype=np.float32)
        up0 = np.array([sy * sp, cy * sp, cp], dtype=np.float32)
        right = cr * right0 + sr * up0
        up = -sr * right0 + cr * up0
        rot = np.stack([right, up, forward], axis=1)
        origin = np.array([self.x + sw_dx, self.y, self.z + sw_dz], dtype=np.float32)
        tan_h = math.tan(math.radians(c.hfov_deg) * 0.5)
        return origin, rot, float(tan_h), int(c.render_w), int(c.render_h)

    def render(self) -> np.ndarray:
        c = self.cfg
        W, H = int(c.render_w), int(c.render_h)
        rays = self._rays_cam if self._rays_cam is not None else self._build_rays()
        xmin, xmax = -c.width * 0.5, c.width * 0.5
        ymin, ymax = -c.length * 0.5, c.length * 0.5
        zmin, zmax = 0.0, c.depth

        origin, rot, _tan_h, _, _ = self.camera_pose()
        dirs = rays @ rot.T
        dx = dirs[:, 0]
        dy = dirs[:, 1]
        dz = dirs[:, 2]

        ox = np.float32(origin[0])
        oy = np.float32(origin[1])
        oz = np.float32(origin[2])
        big = np.float32(1.0e9)

        def axis_t(o, d, lo, hi):
            t = np.full(d.shape, big, dtype=np.float32)
            pos = d > 1e-7
            neg = d < -1e-7
            t[pos] = (np.float32(hi) - o) / d[pos]
            t[neg] = (np.float32(lo) - o) / d[neg]
            return t

        tx = axis_t(ox, dx, xmin, xmax)
        ty = axis_t(oy, dy, ymin, ymax)
        tz = axis_t(oz, dz, zmin, zmax)
        t_all = np.stack([tx, ty, tz], axis=1)
        axis = np.argmin(t_all, axis=1)
        t = t_all[np.arange(t_all.shape[0]), axis]

        hx = ox + dx * t
        hy = oy + dy * t
        hz = oz + dz * t

        face = np.empty(t.shape, dtype=np.int32)
        ax0 = axis == 0
        ax1 = axis == 1
        ax2 = axis == 2
        face[ax0] = np.where(dx[ax0] > 0.0, WALL_X_PLUS, WALL_X_MINUS)
        face[ax1] = np.where(dy[ax1] > 0.0, WALL_Y_PLUS, WALL_Y_MINUS)
        face[ax2] = np.where(dz[ax2] < 0.0, FLOOR, SURFACE)

        col = np.empty((t.shape[0], 3), dtype=np.float32)
        tile = max(0.05, c.tile_size)
        grout_w = 0.022

        # ---- floor tiles ---------------------------------------------------
        floor_a = np.array(c.floor_color, dtype=np.float32)
        floor_b = floor_a * 0.92
        floor_g = floor_a * 0.70
        wall_a = np.array(c.wall_color, dtype=np.float32)
        wall_b = wall_a * 0.92
        wall_g = wall_a * 0.68
        surf_a = np.array(c.surface_color, dtype=np.float32)

        idx = np.nonzero(face == FLOOR)[0]
        if idx.size:
            u = hx[idx] / tile
            v = hy[idx] / tile
            fu = u - np.floor(u)
            fv = v - np.floor(v)
            checker = ((np.floor(u) + np.floor(v)).astype(np.int32) & 1).astype(bool)
            base = np.where(checker[:, None], floor_a[None, :], floor_b[None, :])
            grout = (fu < grout_w) | (fu > 1.0 - grout_w) | (fv < grout_w) | (fv > 1.0 - grout_w)
            base[grout] = floor_g
            col[idx] = base

        # ---- wall tiles ----------------------------------------------------
        idx = np.nonzero(face >= 2)[0]
        if idx.size:
            f = face[idx]
            xwall = (f == WALL_X_MINUS) | (f == WALL_X_PLUS)
            a = np.where(xwall, hy[idx], hx[idx])
            b = hz[idx]
            u = a / tile
            v = b / tile
            fu = u - np.floor(u)
            fv = v - np.floor(v)
            checker = ((np.floor(u) + np.floor(v)).astype(np.int32) & 1).astype(bool)
            base = np.where(checker[:, None], wall_a[None, :], wall_b[None, :])
            grout = (fu < grout_w) | (fu > 1.0 - grout_w) | (fv < grout_w) | (fv > 1.0 - grout_w)
            base[grout] = wall_g
            col[idx] = base

        # ---- water surface -------------------------------------------------
        idx = np.nonzero(face == SURFACE)[0]
        if idx.size:
            ripple = 0.06 * np.sin(hx[idx] * 2.1 + self.time * 1.3) * np.sin(hy[idx] * 1.7 - self.time * 0.9)
            col[idx] = surf_a[None, :] + ripple[:, None].astype(np.float32)

        # ---- caustics on floor / walls ------------------------------------
        if c.caustics > 0.0:
            solid = np.nonzero(face != SURFACE)[0]
            if solid.size:
                hxs = hx[solid]
                hys = hy[solid]
                hzs = hz[solid]
                tt = self.time
                pat = (np.sin(3.1 * hxs + 1.4 * tt) * np.sin(2.7 * hys - 1.1 * tt) +
                       0.5 * np.sin(4.3 * (hxs + hys) + 1.7 * tt) * np.cos(2.3 * hzs + 0.8 * tt))
                factor = (1.0 + c.caustics * 0.5 * pat).astype(np.float32)
                col[solid] *= factor[:, None]

        # ---- line on the floor --------------------------------------------
        path = default_line_path(c)
        if c.line_width > 0.0 and len(path) >= 2:
            idx = np.nonzero(face == FLOOR)[0]
            if idx.size:
                px = hx[idx]
                py = hy[idx]
                d2 = np.full(idx.shape, np.float32(1.0e9), dtype=np.float32)
                for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
                    vx = np.float32(bx - ax)
                    vy = np.float32(by - ay)
                    l2 = float(vx * vx + vy * vy)
                    if l2 <= 1e-9:
                        continue
                    tp = np.clip(((px - ax) * vx + (py - ay) * vy) / np.float32(l2), 0.0, 1.0)
                    ddx = px - (np.float32(ax) + tp * vx)
                    ddy = py - (np.float32(ay) + tp * vy)
                    d2 = np.minimum(d2, ddx * ddx + ddy * ddy)
                dist = np.sqrt(d2)
                half = np.float32(c.line_width * 0.5)
                cov = _smooth_cov(dist, half, 0.012)
                lc = np.array(LINE_PALETTE[c.line_color_name], dtype=np.float32)
                col[idx] = col[idx] * (1.0 - cov[:, None]) + lc[None, :] * cov[:, None]

        # ---- markers -------------------------------------------------------
        aa = 0.012
        for m in default_markers(c):
            face_id = SURFACE_FACE.get(m.surface)
            if face_id is None:
                continue
            idx = np.nonzero(face == face_id)[0]
            if idx.size == 0:
                continue
            if face_id == FLOOR:
                a, b = hx[idx], hy[idx]
            elif face_id in (WALL_X_MINUS, WALL_X_PLUS):
                a, b = hy[idx], hz[idx]
            else:
                a, b = hx[idx], hz[idx]
            da = a - np.float32(m.a)
            db = b - np.float32(m.b)
            half = np.float32(m.size * 0.5)
            if m.shape == "circle":
                dist = np.sqrt(da * da + db * db)
            elif m.shape == "square":
                dist = np.maximum(np.abs(da), np.abs(db))
            else:
                continue
            cov = _smooth_cov(dist, half, aa)
            if not np.any(cov > 0.0):
                continue
            mc = np.array(m.color, dtype=np.float32)
            col[idx] = col[idx] * (1.0 - cov[:, None]) + mc[None, :] * cov[:, None]

        # ---- water attenuation / fog --------------------------------------
        vis = max(float(c.visibility), 0.1)
        k = 3.0 / vis
        absorb = np.array([1.12, 0.96, 0.82], dtype=np.float32)
        trans = np.exp(-t[:, None] * (np.float32(k) * absorb)[None, :])
        water = np.array(c.water_color, dtype=np.float32)
        col = col * trans + water[None, :] * (1.0 - trans)
        col *= self._vignette_mask().reshape(-1, 1)

        img = np.clip(col, 0.0, 1.0).reshape(H, W, 3) * np.float32(255.0)
        if c.blur > 0.0:
            import cv2

            img = cv2.GaussianBlur(img, (3, 3), float(c.blur))
        if c.noise > 0.0:
            img = img + self.rng.normal(0.0, float(c.noise), img.shape).astype(np.float32)
        return np.clip(np.round(img), 0.0, 255.0).astype(np.uint8)

    # -- ground-truth labels for training / evaluation ----------------------
    def _project_points(self, pts: np.ndarray):
        origin, rot, tan_h, W, H = self.camera_pose()
        arr = np.asarray(pts, dtype=np.float32)
        cam = (arr - origin[None, :]) @ rot
        z = cam[:, 2]
        zs = np.maximum(z, 1e-4)
        u = ((cam[:, 0] / (zs * tan_h)) + 1.0) * 0.5 * W - 0.5
        v = (1.0 - (cam[:, 1] / (zs * tan_h * (H / W)))) * 0.5 * H - 0.5
        return u, v, z > 0.05, W, H

    @staticmethod
    def _render_to_model_uv(u, v, W: int, H: int):
        """Map render pixel coordinates to the 36x24 model input (3:2 centre crop)."""
        crop_h = min(H, max(1, (W * 24 + 36 // 2) // 36))
        crop_y0 = (H - crop_h) // 2
        um = ((u + 0.5) / W) * 36.0 - 0.5
        vm = (((v + 0.5) - crop_y0) / crop_h) * 24.0 - 0.5
        return um, vm

    def _transmittance(self, dist: float) -> float:
        k = 3.0 / max(float(self.cfg.visibility), 0.1)
        return float(math.exp(-max(float(dist), 0.0) * k * 0.97))

    def _surface_color(self, surface: str) -> np.ndarray:
        c = self.cfg
        if surface == "floor":
            return np.array(c.floor_color, dtype=np.float32)
        return np.array(c.wall_color, dtype=np.float32)

    def line_ground_truth(self) -> tuple[float, float, int]:
        """(present, offset in [-1,1], colour index or -1) on the 36x24 view.

        The line is "present" when its centreline crosses the lower reference
        row (86% down the model image), or passes through the lower band, AND is
        actually visible at that point: water fog does not wipe out its contrast
        and its projected thickness is at least a fraction of a model pixel.
        Offset is its horizontal position at that row.
        """
        c = self.cfg
        path = default_line_path(c)
        chunks = []
        for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
            dist = math.hypot(bx - ax, by - ay)
            n = max(1, int(math.ceil(dist / 0.04)))
            ts = np.linspace(0.0, 1.0, n + 1, endpoint=True)
            chunks.append(np.stack([ax + (bx - ax) * ts, ay + (by - ay) * ts,
                                    np.zeros_like(ts)], axis=1))
        if not chunks:
            return 0.0, 0.0, -1
        points = np.concatenate(chunks, axis=0).astype(np.float32)
        origin, _rot, tan_h, W, H = self.camera_pose()
        u, v, valid, W, H = self._project_points(points)
        um, vm = self._render_to_model_uv(u, v, W, H)
        y_ref = 24.0 * 0.86
        lc = np.array(LINE_PALETTE[c.line_color_name], dtype=np.float32)
        bg = np.array(c.floor_color, dtype=np.float32)
        contrast = float(np.linalg.norm(lc - bg))

        def _visible_dist(seg: int, frac: float) -> float | None:
            a = points[seg]
            b = points[seg + 1]
            world = a + (b - a) * np.float32(frac)
            ray = world - origin
            dist = float(np.linalg.norm(ray))
            if dist <= 1e-3:
                return dist
            tangent = (b - a).astype(np.float32)
            tl = float(np.linalg.norm(tangent))
            if tl <= 1e-6:
                return dist
            tangent /= tl
            u_perp = np.array([-tangent[1], tangent[0], 0.0], dtype=np.float32)
            view = ray / dist
            # apparent width of the floor stripe, in 36x24 model pixels
            thickness = (
                float(c.line_width) * math.sqrt(max(0.0, 1.0 - float(np.dot(view, u_perp)) ** 2))
                / (dist * 2.0 * tan_h) * 36.0
            )
            eff = contrast * self._transmittance(dist)
            if eff < 0.045 or thickness < 0.25:
                return None
            if eff * min(thickness, 1.0) < 0.032:
                return None
            return dist

        x_min, x_max = 1.5, 33.5  # keep the line centreline inside the view
        crossings: list[tuple[float, float]] = []
        for i in range(points.shape[0] - 1):
            if not (valid[i] and valid[i + 1]):
                continue
            v1, v2 = float(vm[i]), float(vm[i + 1])
            if v1 == v2:
                continue
            if (v1 - y_ref) * (v2 - y_ref) <= 0.0:
                t = (y_ref - v1) / (v2 - v1)
                x = float(um[i]) + t * (float(um[i + 1]) - float(um[i]))
                if x_min <= x <= x_max:
                    dist = _visible_dist(i, t)
                    if dist is not None:
                        crossings.append((dist, x))
        if crossings:
            # on a curved/bent line the reference row may be crossed more than
            # once: use the nearest visible crossing (the one the robot is on)
            x = min(crossings, key=lambda item: item[0])[1]
        else:
            # no crossing at the reference row: accept a visible line anywhere
            # below the horizon and report its lowest (nearest) point
            band = valid & (um >= x_min) & (um <= x_max) & (vm >= 4.0) & (vm <= 23.5)
            if not np.any(band):
                return 0.0, 0.0, -1
            idx = np.nonzero(band)[0]
            order = idx[np.argsort(-vm[idx])]
            chosen = None
            for k in order:
                k = int(k)
                seg = min(k, points.shape[0] - 2)
                frac = float(k - seg)
                if _visible_dist(seg, frac) is not None:
                    chosen = float(um[k])
                    break
            if chosen is None:
                return 0.0, 0.0, -1
            x = chosen
        offset = float(np.clip(2.0 * ((x + 0.5) / 36.0) - 1.0, -1.0, 1.0))
        try:
            color = LINE_COLORS.index(c.line_color_name)
        except ValueError:
            color = -1
        return 1.0, offset, color

    def zone_ground_truth(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-zone (interest[9], size[9]) from visible projected markers.

        Markers are rasterised on the render grid (sub-pixel polygons), then
        box-averaged to the 36x24 model input with the same crop/rectangle
        mapping as `rgb_to_yuv36x24`, so tiny markers get fractional coverage.
        """
        import cv2

        c = self.cfg
        origin, _rot, _tan_h, W, H = self.camera_pose()
        crop_h = min(H, max(1, (W * 24 + 36 // 2) // 36))
        crop_y0 = (H - crop_h) // 2
        cov_full = np.zeros((H, W), dtype=np.uint8)
        for m in default_markers(c):
            face = SURFACE_FACE.get(m.surface)
            if face is None:
                continue
            r = float(m.size) * 0.5
            if r <= 0.0:
                continue
            if m.shape == "square":
                local = [(-r, -r), (r, -r), (r, r), (-r, r)]
            elif m.shape == "circle":
                ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
                local = [(r * math.cos(a), r * math.sin(a)) for a in ang]
            else:
                continue
            world = np.empty((len(local), 3), dtype=np.float32)
            for i, (da, db) in enumerate(local):
                a, b = float(m.a) + da, float(m.b) + db
                if face == FLOOR:
                    world[i] = (a, b, 0.0)
                elif face == WALL_X_MINUS:
                    world[i] = (-c.width * 0.5, a, b)
                elif face == WALL_X_PLUS:
                    world[i] = (c.width * 0.5, a, b)
                elif face == WALL_Y_MINUS:
                    world[i] = (a, -c.length * 0.5, b)
                else:
                    world[i] = (a, c.length * 0.5, b)
            centre = world.mean(axis=0)
            dist = float(np.linalg.norm(centre - origin))
            contrast = float(np.linalg.norm(
                np.array(m.color, dtype=np.float32) - self._surface_color(m.surface)
            ))
            if contrast * self._transmittance(dist) < 0.061:
                continue
            u, v, valid, _, _ = self._project_points(world)
            if not np.all(valid):
                continue
            if u.max() < 0.0 or u.min() > W - 1.0 or v.max() < 0.0 or v.min() > H - 1.0:
                continue
            pts = np.round(np.stack([u, v], axis=1) * 16.0).astype(np.int32)
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(mask, pts, 1, shift=4)
            cov_full |= mask

        # exact model-grid box average (same rectangles as rgb_to_yuv36x24)
        ii = np.zeros((H + 1, W + 1), dtype=np.int64)
        ii[1:, 1:] = np.cumsum(np.cumsum(cov_full.astype(np.int64), axis=0), axis=1)
        dy = np.arange(24, dtype=np.int64)
        dx = np.arange(36, dtype=np.int64)
        sy0 = crop_y0 + (dy * crop_h) // 24
        sy1 = np.minimum(np.maximum(crop_y0 + ((dy + 1) * crop_h) // 24, sy0 + 1), H)
        sx0 = (dx * W) // 36
        sx1 = np.minimum(np.maximum(((dx + 1) * W) // 36, sx0 + 1), W)
        sums = (
            ii[sy1][:, sx1]
            - ii[sy0][:, sx1]
            - ii[sy1][:, sx0]
            + ii[sy0][:, sx0]
        )
        counts = ((sy1 - sy0)[:, None] * (sx1 - sx0)[None, :]).astype(np.float64)
        cov_model = sums.astype(np.float64) / counts
        zone_cov = cov_model.reshape(3, 8, 3, 12).sum(axis=(1, 3)).astype(np.float32) / 96.0
        zone_cov = np.clip(zone_cov, 0.0, 1.0).reshape(-1)
        interest = np.where(zone_cov > 0.05, 1.0, 0.0).astype(np.float32)
        return interest, zone_cov.astype(np.float32)

    def vision_labels(self) -> VisionLabels:
        present, offset, color = self.line_ground_truth()
        interest, size = self.zone_ground_truth()
        return VisionLabels(
            line_present=float(present),
            line_offset=float(offset),
            line_color=int(color),
            zone_interest=interest,
            zone_size=size,
        )


class PoolSimSource(FrameSource):
    """FrameSource adapter: PoolSim -> test bench / training (RGB + 36x24 YUV)."""

    kind = "pool3d"
    static = False

    def __init__(self, config: PoolConfig | None = None, seed: int = 1) -> None:
        self.sim = PoolSim(config, seed=seed)
        self._last_ts: float | None = None

    def set_control(self, forward: float = 0.0, turn: float = 0.0, vertical: float = 0.0) -> None:
        self.sim.set_control(forward, turn, vertical)

    def reset_robot(self) -> None:
        self.sim.reset()

    def read(self) -> SourceFrame | None:
        now = time.perf_counter()
        dt = 0.1 if self._last_ts is None else min(max(now - self._last_ts, 0.01), 0.25)
        self._last_ts = now
        rgb = self.sim.step(dt)
        return SourceFrame(
            model_yuv=rgb_to_yuv36x24(rgb),
            rgb=rgb,
            source_size=(rgb.shape[1], rgb.shape[0]),
        )

    def describe(self) -> str:
        c = self.sim.cfg
        shape = "S-кривая" if c.line_path is not None else "прямая"
        return (
            f"3D-бассейн {c.width:.1f}×{c.length:.1f}×{c.depth:.1f} м, "
            f"видимость {c.visibility:.1f} м, линия: {shape}, "
            f"{c.render_w}×{c.render_h}"
        )
