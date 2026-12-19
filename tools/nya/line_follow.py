"""Closed-loop line following in the 3D pool simulator.

The vision model reports `line.present` (probability that the floor line
crosses the lower reference row) and `line.offset` (-1..1, horizontal position
of the line there).  `LineFollower` turns these into pool robot controls
(forward, turn) with:

* a smoothed offset with a small dead zone (the model has a slight centre bias),
* proportional steering towards the line (positive offset = line on the right,
  positive turn rotates the robot to the right in PoolSim),
* speed scaling: fast when the line is centred and confidently detected, a
  slow crawl while confidence is marginal, full stop when the line is lost,
* stop after `lost_stop_time` seconds without the line (used by the experiment
  to detect the end of the line instead of spinning in place).

`run_line_follow()` runs the closed loop headless and records per-frame rows
for attention/distance analysis and plots (see tools/simulate_pool_line.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .bench import ModelSession, rgb_to_yuv36x24  # noqa: F401 (re-export)
from .multiline import detect_color_line_offset
from .pool_sim import PoolConfig, PoolSim, default_line_path, target_pool_line
from .vision import LINE_COLORS


@dataclass
class LineFollowerConfig:
    kp: float = 2.6            # steering gain on offset (after dead zone)
    kd: float = 0.0            # derivative gain (damping)
    deadzone: float = 0.06     # offsets smaller than this are treated as centred
    ema: float = 0.5           # offset low-pass filter weight (1 = no filter)
    base_speed: float = 0.55   # forward command at full confidence, centred line
    min_speed: float = 0.12    # minimum crawl while still tracking
    p_steer: float = 0.30      # below this line.present -> lost (no steering)
    p_forward: float = 0.55    # below this line.present -> slow crawl only
    lost_stop_time: float = 0.8  # seconds of lost line before stopping
    # optional target-colour tracking (multi-line floor)
    target_color: str | None = None
    use_color_selector: bool = True
    color_grace: float = 0.5
    color_coast_speed: float = 0.30
    color_margin: float = 0.0
    lost_grace: float = 0.0         # coast straight briefly over a crossing/noise loss
    lost_coast_speed: float = 0.30


class LineFollower:
    """Model-driven line-following controller -> (forward, turn, state)."""

    def __init__(self, config: LineFollowerConfig | None = None) -> None:
        self.cfg = replace(config) if config is not None else LineFollowerConfig()
        self.reset()

    def reset(self) -> None:
        self.filtered_offset = 0.0
        self._prev_err = 0.0
        self.lost_time = 0.0
        self.wrong_color_time = 0.0
        self.mode = "track"

    @property
    def is_lost(self) -> bool:
        return self.lost_time >= self.cfg.lost_stop_time and self.lost_time > 0.0

    def update(
        self,
        line_present: float,
        line_offset: float,
        dt: float,
        *,
        color_scores: dict[str, float] | None = None,
    ) -> tuple[float, float]:
        """Returns (forward, turn) commands in [-1, 1] for the next tick."""
        c = self.cfg
        dt = max(float(dt), 1e-3)
        if c.target_color is not None and color_scores:
            p_target = float(color_scores.get(c.target_color, 0.0))
            best = max(color_scores, key=color_scores.get)
            p_best = float(color_scores[best])
            if best != c.target_color and p_best > p_target + c.color_margin:
                self.wrong_color_time += dt
                self._prev_err = 0.0
                self.filtered_offset *= 0.7
                if self.wrong_color_time <= c.color_grace:
                    self.mode = "crossing"
                    return float(c.color_coast_speed), 0.0
                self.lost_time += dt
                self.mode = "wrong_color"
                return 0.0, 0.0
            self.wrong_color_time = 0.0
        present = float(np.clip(line_present, 0.0, 1.0))
        offset = float(np.clip(line_offset, -1.0, 1.0))
        self.filtered_offset = c.ema * offset + (1.0 - c.ema) * self.filtered_offset

        if present < c.p_steer:
            self.lost_time += dt
            self._prev_err = 0.0
            self.filtered_offset *= 0.7
            if c.lost_grace > 0.0 and self.lost_time <= c.lost_grace:
                self.mode = "coast"
                return float(c.lost_coast_speed), 0.0
            self.mode = "lost"
            return 0.0, 0.0

        self.lost_time = 0.0
        f = self.filtered_offset
        err = math.copysign(max(abs(f) - c.deadzone, 0.0), f)
        derr = (err - self._prev_err) / dt
        turn = float(np.clip(c.kp * err + c.kd * derr, -1.0, 1.0))
        self._prev_err = err

        raw_err = math.copysign(max(abs(offset) - c.deadzone, 0.0), offset)
        if present >= c.p_forward:
            speed_factor = 1.0 - 0.55 * min(1.0, abs(raw_err) * 2.0)
            forward = c.base_speed * speed_factor * (0.55 + 0.45 * present)
            forward = float(np.clip(forward, c.min_speed, 1.0))
            self.mode = "track"
        else:
            forward = c.min_speed * 0.85
            self.mode = "slow"
        return forward, turn


@dataclass
class LineFollowSample:
    time: float
    x: float
    y: float
    z: float
    yaw_deg: float
    progress: float          # metres travelled along +Y from the start pose
    lateral: float           # metres away from the floor line polyline
    line_present: float
    line_offset: float
    line_color: str
    gt_present: float
    gt_offset: float
    gt_color: str | None
    color_ok: bool
    forward: float
    turn: float
    interest: float
    boredom: float
    model_present: float = 0.0
    model_offset: float = 0.0
    model_color: str = ""


@dataclass
class LineFollowResult:
    rows: list[LineFollowSample] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    buckets: list[dict] = field(default_factory=list)
    y_start: float = 0.0
    y_line_start: float = 0.0
    y_line_end: float = 0.0
    color: str = "yellow"
    markers: bool = False
    reason: str = "timeout"


def _line_y_range(cfg: PoolConfig) -> tuple[float, float]:
    path = default_line_path(cfg)
    if not path:
        return 0.0, 0.0
    ys = [p[1] for p in path]
    return float(min(ys)), float(max(ys))


def _polyline(path: list[tuple[float, float]]):
    pts = np.asarray(path, dtype=np.float64)
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) if len(pts) >= 2 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(seg)]) if len(pts) >= 2 else np.zeros(1)
    return pts, seg, cum


def _project_on_path(path: list[tuple[float, float]], x: float, y: float) -> tuple[float, float]:
    """(arc length of the closest path point, distance to the polyline) in metres."""
    if len(path) < 2:
        return 0.0, float(math.hypot(x, y))
    pts, seg, cum = _polyline(path)
    best_d = 1e18
    best_s = 0.0
    for i, sl in enumerate(seg):
        if sl <= 1e-12:
            continue
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        t = min(max(((x - ax) * vx + (y - ay) * vy) / (sl * sl), 0.0), 1.0)
        d = math.hypot(x - (ax + t * vx), y - (ay + t * vy))
        if d < best_d:
            best_d = d
            best_s = float(cum[i] + t * sl)
    return best_s, float(best_d)


def _summarize(rows: list[LineFollowSample]) -> dict:
    if not rows:
        return {}
    ps = np.array([r.line_present for r in rows])
    offs = np.array([r.line_offset for r in rows])
    gtp = np.array([r.gt_present for r in rows])
    gto = np.array([r.gt_offset for r in rows])
    vis = gtp > 0.5
    det = ps >= 0.5
    n_vis = int(vis.sum())
    duration = rows[-1].time - rows[0].time
    distance = rows[-1].progress
    return {
        "distance_m": float(distance),
        "duration_s": float(duration),
        "speed_mps": float(distance / duration) if duration > 0 else 0.0,
        "frames": len(rows),
        "line_visible_frac": float(vis.mean()),
        "detect_rate": float(det[vis].mean()) if n_vis else 0.0,
        "mean_present": float(ps[vis].mean()) if n_vis else float(ps.mean()),
        "confident_rate": float((ps[vis] >= 0.7).mean()) if n_vis else 0.0,
        "offset_mae": float(np.abs(offs[vis] - gto[vis]).mean()) if n_vis else 0.0,
        "color_acc": float(np.mean([r.color_ok for r in rows if r.gt_present > 0.5]))
        if n_vis else 0.0,
        "interest_mean": float(np.mean([r.interest for r in rows])),
        "boredom_mean": float(np.mean([r.boredom for r in rows])),
        "lateral_mean_cm": float(np.mean([r.lateral for r in rows]) * 100.0),
        "lateral_max_cm": float(np.max([r.lateral for r in rows]) * 100.0),
        "lost_frames": int((~det).sum()),
    }


def _buckets(rows: list[LineFollowSample], bucket: float = 1.0) -> list[dict]:
    out: list[dict] = []
    if not rows:
        return out
    groups: dict[int, list[LineFollowSample]] = {}
    for r in rows:
        k = max(0, int(math.floor(max(r.progress, 0.0) / bucket)))
        groups.setdefault(k, []).append(r)
    for k in sorted(groups):
        g = groups[k]
        ps = np.array([r.line_present for r in g])
        offs = np.array([r.line_offset for r in g])
        gtp = np.array([r.gt_present for r in g])
        gto = np.array([r.gt_offset for r in g])
        vis = gtp > 0.5
        det = ps >= 0.5
        n_vis = int(vis.sum())
        out.append({
            "from_m": k * bucket,
            "to_m": (k + 1) * bucket,
            "frames": len(g),
            "visible_frac": float(vis.mean()),
            "detect_rate": float(det[vis].mean()) if n_vis else 0.0,
            "mean_present": float(ps[vis].mean()) if n_vis else float(ps.mean()),
            "confident_rate": float((ps[vis] >= 0.7).mean()) if n_vis else 0.0,
            "offset_mae": float(np.abs(offs[vis] - gto[vis]).mean()) if n_vis else 0.0,
            "lateral_mean_cm": float(np.mean([r.lateral for r in g]) * 100.0),
            "lateral_max_cm": float(np.max([r.lateral for r in g]) * 100.0),
            "color_acc": float(np.mean([r.color_ok for r in g if r.gt_present > 0.5]))
            if n_vis else 0.0,
            "interest_mean": float(np.mean([r.interest for r in g])),
        })
    return out


def run_line_follow(
    sim_config: PoolConfig | None = None,
    follower_config: LineFollowerConfig | None = None,
    *,
    dt: float = 0.1,
    max_time: float = 45.0,
    seed: int = 1,
    from_reset: bool = False,
    start_offset: float = 0.15,
    session: ModelSession | None = None,
    perception: Callable[[np.ndarray, LineFollowerConfig], tuple[float, float, str]] | None = None,
    collect_frames: bool = False,
    frame_stride: int = 1,
    stop_at_end: bool = True,
) -> LineFollowResult:
    """Closed-loop line following experiment in the pool simulator.

    If `from_reset` is False the robot is placed slightly after the start of
    the floor line (x=0, z=0.58*depth, yaw=0) so the whole line is traversed;
    otherwise the default landing pose of PoolSim is used.  Stops when the line
    is lost for `lost_stop_time`, when the robot reaches the far end of the
    line, or after `max_time`.

    `perception` optionally replaces the model/colour-selector steering source:
    a callable `(model_yuv, follower_config) -> (present, offset, color_name)`.
    The vision model still runs in the loop for psyche/affects.
    """
    cfg = replace(sim_config) if sim_config is not None else PoolConfig()
    sim = PoolSim(cfg, seed=seed)
    sess = session if session is not None else ModelSession()
    follower = LineFollower(follower_config)
    path = default_line_path(sim.cfg)
    y_line_start, y_line_end = _line_y_range(sim.cfg)
    path_len = float(_polyline(path)[2][-1]) if len(path) >= 2 else 0.0
    if not from_reset and len(path) >= 2:
        sim.place_on_line(start_offset)
    if len(path) >= 2:
        s_start, _ = _project_on_path(path, sim.x, sim.y)
    else:
        s_start = 0.0
    y_start = sim.y
    selector = bool(follower.cfg.target_color is not None
                    and follower.cfg.use_color_selector)

    rows: list[LineFollowSample] = []
    frames: list[np.ndarray] = []
    forward, turn = 0.0, 0.0
    reason = "timeout"
    steps = max(1, int(round(max_time / dt)))
    s_now = s_start
    for i in range(steps):
        img = sim.step(dt, control=(forward, turn, 0.0) if i > 0 else (0.0, 0.0, 0.0))
        yuv = sess.to_model_yuv(img)
        res = sess.process(yuv, dt=dt, reset=(i == 0))
        gt = sim.vision_labels()
        gt_color = LINE_COLORS[gt.line_color] if 0 <= gt.line_color < len(LINE_COLORS) else None
        s_now, lateral = _project_on_path(path, float(sim.x), float(sim.y))
        if perception is not None:
            ctrl_present, ctrl_offset, ctrl_color = perception(yuv, follower.cfg)
        elif selector:
            ctrl_present, ctrl_offset = detect_color_line_offset(
                yuv, str(follower.cfg.target_color)
            )
            ctrl_color = str(follower.cfg.target_color) if ctrl_present >= 0.5 else "none"
        else:
            ctrl_present, ctrl_offset = float(res.line_present), float(res.line_offset)
            ctrl_color = str(res.line_color)
        row = LineFollowSample(
            time=i * dt,
            x=float(sim.x),
            y=float(sim.y),
            z=float(sim.z),
            yaw_deg=float(sim.yaw_deg),
            progress=float(s_now - s_start),
            lateral=lateral,
            line_present=float(ctrl_present),
            line_offset=float(ctrl_offset),
            line_color=ctrl_color,
            gt_present=float(gt.line_present),
            gt_offset=float(gt.line_offset),
            gt_color=gt_color,
            color_ok=bool(gt_color == ctrl_color),
            forward=float(forward),
            turn=float(turn),
            interest=float(res.affects.get("interest", 0.0)),
            boredom=float(res.affects.get("boredom", 0.0)),
            model_present=float(res.line_present),
            model_offset=float(res.line_offset),
            model_color=str(res.line_color),
        )
        rows.append(row)
        if collect_frames and (i % max(1, frame_stride) == 0):
            frames.append(img.copy())
        forward, turn = follower.update(
            ctrl_present, ctrl_offset, dt,
            color_scores=None if (selector or perception is not None)
            else res.line_color_scores,
        )
        if stop_at_end and len(path) >= 2 and s_now >= path_len - 0.05:
            reason = "end_of_line"
            break
        if follower.is_lost:
            reason = "line_lost"
            break

    result = LineFollowResult(
        rows=rows,
        frames=frames,
        y_start=float(y_start),
        y_line_start=y_line_start,
        y_line_end=y_line_end,
        color=str(target_pool_line(sim.cfg).color_name),
        markers=True if sim.cfg.markers is None else len(sim.cfg.markers) > 0,
    )
    result.reason = reason
    result.summary = _summarize(rows)
    result.summary["reason"] = reason
    result.summary["path_length_m"] = float(path_len)
    result.summary["distance_to_line_end_m"] = (
        float(path_len - s_now) if rows else 0.0
    )
    result.summary["perception"] = (
        "color_selector" if selector else ("custom" if perception is not None else "model")
    )
    if selector and rows:
        vis_rows = [r for r in rows if r.gt_present > 0.5]
        if vis_rows:
            result.summary["model_color_acc"] = float(
                np.mean([r.model_color == r.gt_color for r in vis_rows])
            )
            result.summary["model_offset_mae"] = float(
                np.mean([abs(r.model_offset - r.gt_offset) for r in vis_rows])
            )
    result.buckets = _buckets(rows)
    return result
