"""Marker (target) notice -> approach -> stop-when-big-and-scary behaviour.

Uses the vision model's 3x3 zone outputs (`zone_interest`, `zone_size`) and the
default psyche's `fear` affect to swim towards a coloured wall/floor marker
and stop before it once it becomes big (covers a noticeable part of the view)
and scary (psyche fear from looming exceeds a threshold).  The stop is latched
so the robot keeps its distance even after fear decays.

`MarkerApproacher` is the reusable controller; `run_marker_approach()` runs
the closed loop in PoolSim with a single target marker and records samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .bench import ModelSession, rgb_to_yuv36x24  # noqa: F401 (re-export)
from .pool_sim import (
    FLOOR,
    SURFACE_FACE,
    WALL_X_MINUS,
    WALL_X_PLUS,
    WALL_Y_MINUS,
    PoolConfig,
    PoolMarker,
    PoolSim,
)


@dataclass
class MarkerApproachConfig:
    detect_threshold: float = 0.35   # max zone interest to see the marker
    steer_kp: float = 1.8            # turn gain on horizontal zone-centroid error
    steer_deadzone: float = 0.05     # ignore small centroid errors
    steer_ema: float = 0.5           # low-pass filter for centroid error
    base_speed: float = 0.60         # forward command while approaching
    slow_speed: float = 0.25         # forward when marker confidence is marginal
    confident_threshold: float = 0.50
    search_turn: float = 0.40        # turn to reacquire a lost marker
    # "big": visible marker covers at least this fraction of the 36x24 view
    min_big_coverage: float = 0.09
    # "scary": psyche fear threshold (only checked once the marker is big)
    fear_stop: float = 0.25
    # safety/size limit: stop anyway when the marker covers this much of the view
    max_coverage: float = 0.24
    min_stop_time: float = 0.0       # optional minimum time before fear can stop


class MarkerApproacher:
    """Zone-centroid pursuit of one salient marker + big-and-scary stop."""

    def __init__(self, config: MarkerApproachConfig | None = None) -> None:
        self.cfg = replace(config) if config is not None else MarkerApproachConfig()
        self.reset()

    def reset(self) -> None:
        self.phase = "search"          # search | approach | stopped
        self.stop_reason: str | None = None
        self.filtered_col = 1.0
        self.last_side = 1.0
        self.last_coverage = 0.0
        self.last_interest = 0.0
        self.detected_once = False
        self.time = 0.0

    @property
    def stopped(self) -> bool:
        return self.phase == "stopped"

    @staticmethod
    def zone_metrics(zone_interest, zone_size) -> dict:
        zi = np.asarray(zone_interest, dtype=np.float32).reshape(3, 3)
        zs = np.asarray(zone_size, dtype=np.float32).reshape(3, 3)
        w = zi * (0.02 + np.maximum(zs, 0.0))
        total = float(w.sum())
        if total > 1e-6:
            cols = np.array([0.0, 1.0, 2.0], dtype=np.float32)[None, :]
            rows = np.array([0.0, 1.0, 2.0], dtype=np.float32)[:, None]
            col = float((w * cols).sum() / total)
            row = float((w * rows).sum() / total)
        else:
            col = 1.0
            row = 1.0
        return {
            "col": col,
            "row": row,
            "max_interest": float(zi.max()),
            "max_size": float(zs.max()),
            "coverage": float(np.maximum(zs, 0.0).sum() / 9.0),
            "weight_sum": total,
        }

    def update(
        self,
        zone_interest,
        zone_size,
        fear: float,
        dt: float,
    ) -> tuple[float, float]:
        """Returns (forward, turn) commands in [-1, 1] for the next tick."""
        c = self.cfg
        dt = max(float(dt), 1e-3)
        self.time += dt
        m = self.zone_metrics(zone_interest, zone_size)
        self.last_coverage = m["coverage"]
        self.last_interest = m["max_interest"]
        if m["max_interest"] > c.detect_threshold:
            self.detected_once = True

        if self.phase == "stopped":
            return 0.0, 0.0

        # big-and-scary stop (latched); only checked when the marker is visible
        if self.detected_once and m["max_interest"] >= c.detect_threshold:
            if (
                self.time >= c.min_stop_time
                and m["coverage"] >= c.min_big_coverage
                and float(fear) >= c.fear_stop
            ):
                self.phase = "stopped"
                self.stop_reason = "fear"
                return 0.0, 0.0
            if m["coverage"] >= c.max_coverage:
                self.phase = "stopped"
                self.stop_reason = "size"
                return 0.0, 0.0

        if m["max_interest"] < c.detect_threshold:
            # marker lost: stop forward motion and turn towards where it was
            self.phase = "search"
            return 0.0, float(c.search_turn * self.last_side)

        self.phase = "approach"
        col = m["col"]
        if col > 1.08:
            self.last_side = 1.0
        elif col < 0.92:
            self.last_side = -1.0
        self.filtered_col = c.steer_ema * col + (1.0 - c.steer_ema) * self.filtered_col
        err = self.filtered_col - 1.0
        e = math.copysign(max(abs(err) - c.steer_deadzone, 0.0), err)
        turn = float(np.clip(c.steer_kp * e, -1.0, 1.0))
        if m["max_interest"] >= c.confident_threshold:
            forward = float(c.base_speed)
        else:
            forward = float(c.slow_speed)
        return forward, turn


def marker_world_center(cfg: PoolConfig, marker: PoolMarker) -> np.ndarray:
    face = SURFACE_FACE[marker.surface]
    if face == FLOOR:
        return np.array([marker.a, marker.b, 0.0], dtype=np.float64)
    if face == WALL_X_MINUS:
        return np.array([-cfg.width * 0.5, marker.a, marker.b], dtype=np.float64)
    if face == WALL_X_PLUS:
        return np.array([cfg.width * 0.5, marker.a, marker.b], dtype=np.float64)
    if face == WALL_Y_MINUS:
        return np.array([marker.a, -cfg.length * 0.5, marker.b], dtype=np.float64)
    return np.array([marker.a, cfg.length * 0.5, marker.b], dtype=np.float64)


def default_target_marker(cfg: PoolConfig | None = None) -> PoolMarker:
    cfg = cfg if cfg is not None else PoolConfig()
    size = float(min(max(0.20 * cfg.width, 0.55), 1.10))
    return PoolMarker(
        "wall_y+",
        0.10 * cfg.width,
        0.385 * cfg.depth,
        "circle",
        size,
        (0.95, 0.12, 0.10),
    )


def default_start_pose(cfg: PoolConfig) -> tuple[float, float]:
    return (-0.08 * cfg.width, -0.03 * cfg.length)


@dataclass
class MarkerApproachSample:
    time: float
    x: float
    y: float
    z: float
    yaw_deg: float
    dist_marker: float
    clearance: float
    coverage: float
    max_size: float
    max_interest: float
    col: float
    row: float
    fear: float
    interest: float
    boredom: float
    forward: float
    turn: float
    phase: str


@dataclass
class MarkerApproachResult:
    rows: list[MarkerApproachSample] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    marker: PoolMarker | None = None
    marker_center: np.ndarray | None = None
    preset: str = "neutral"


def run_marker_approach(
    sim_config: PoolConfig | None = None,
    approach_config: MarkerApproachConfig | None = None,
    *,
    marker: PoolMarker | None = None,
    preset: str = "neutral",
    start_pose: tuple[float, float] | None = None,
    dt: float = 0.1,
    max_time: float = 30.0,
    hold_time: float = 1.5,
    seed: int = 1,
    session: ModelSession | None = None,
    collect_frames: bool = False,
) -> MarkerApproachResult:
    """Closed loop: notice target marker -> approach -> stop when big/scary.

    The pool contains only the target marker (no floor line, no other markers)
    so the vision model's zone outputs and the psyche's looming fear drive the
    behaviour without extra cues.  After stopping the robot holds still for
    `hold_time` seconds (fear decays, the stop stays latched).
    """
    cfg = replace(sim_config) if sim_config is not None else PoolConfig()
    if marker is None:
        marker = default_target_marker(cfg)
    cfg.markers = (marker,)
    cfg.line_width = 0.0
    sim = PoolSim(cfg, seed=seed)
    if start_pose is None:
        start_pose = default_start_pose(cfg)
    sim.x = float(start_pose[0])
    sim.y = float(start_pose[1])
    sim.z = 0.58 * cfg.depth
    sim.yaw_deg = 0.0
    sim._clamp_robot()

    sess = session if session is not None else ModelSession()
    sess.apply_preset(preset)
    approacher = MarkerApproacher(approach_config)
    center = marker_world_center(cfg, marker)
    radius = float(marker.size) * 0.5

    rows: list[MarkerApproachSample] = []
    frames: list[np.ndarray] = []
    forward, turn = 0.0, 0.0
    stop_row: MarkerApproachSample | None = None
    hold_elapsed = 0.0
    reason = "timeout"
    steps = max(1, int(round(max_time / dt)))
    for i in range(steps):
        img = sim.step(dt, control=(forward, turn, 0.0) if i > 0 else (0.0, 0.0, 0.0))
        res = sess.process(sess.to_model_yuv(img), dt=dt, reset=(i == 0))
        m = MarkerApproacher.zone_metrics(res.zone_interest, res.zone_size)
        robot_pos = np.array([sim.x, sim.y, sim.z], dtype=np.float64)
        dist = float(np.linalg.norm(center - robot_pos))
        clearance = max(0.0, dist - radius)
        row = MarkerApproachSample(
            time=i * dt,
            x=float(sim.x),
            y=float(sim.y),
            z=float(sim.z),
            yaw_deg=float(sim.yaw_deg),
            dist_marker=dist,
            clearance=clearance,
            coverage=m["coverage"],
            max_size=m["max_size"],
            max_interest=m["max_interest"],
            col=m["col"],
            row=m["row"],
            fear=float(res.affects.get("fear", 0.0)),
            interest=float(res.affects.get("interest", 0.0)),
            boredom=float(res.affects.get("boredom", 0.0)),
            forward=float(forward),
            turn=float(turn),
            phase=approacher.phase,
        )
        rows.append(row)
        if collect_frames:
            frames.append(img.copy())

        was_stopped = approacher.stopped
        forward, turn = approacher.update(
            res.zone_interest, res.zone_size, res.affects.get("fear", 0.0), dt
        )
        if approacher.stopped and not was_stopped:
            stop_row = row
        if approacher.stopped:
            hold_elapsed += dt
            if hold_elapsed >= hold_time:
                reason = approacher.stop_reason or "stopped"
                break
        else:
            # safety: do not walk into the wall before a stop condition fires
            if sim.y >= cfg.length * 0.5 - 0.30:
                reason = "wall_limit"
                break
    if approacher.stopped and not stop_row and rows:
        stop_row = rows[-1]
        if reason == "timeout":
            reason = approacher.stop_reason or "stopped"

    result = MarkerApproachResult(
        rows=rows,
        frames=frames,
        marker=marker,
        marker_center=center,
        preset=preset,
    )
    first_det = next(
        (r for r in rows
         if r.max_interest >= approacher.cfg.detect_threshold),
        None,
    )
    vis_rows = [r for r in rows if r.max_interest >= approacher.cfg.detect_threshold]
    summary = {
        "preset": preset,
        "seed": int(seed),
        "marker_surface": marker.surface,
        "marker_a": float(marker.a),
        "marker_b": float(marker.b),
        "marker_size": float(marker.size),
        "start_x": float(start_pose[0]),
        "start_y": float(start_pose[1]),
        "detected": first_det is not None,
        "detect_time_s": float(first_det.time) if first_det is not None else None,
        "frames": len(rows),
        "duration_s": float(rows[-1].time) if rows else 0.0,
        "reason": reason,
        "stopped": approacher.stopped,
        "stop_time_s": float(stop_row.time) if stop_row is not None else None,
        "stop_clearance_m": float(stop_row.clearance) if stop_row is not None else None,
        "stop_dist_marker_m": float(stop_row.dist_marker) if stop_row is not None else None,
        "stop_coverage": float(stop_row.coverage) if stop_row is not None else None,
        "stop_max_size": float(stop_row.max_size) if stop_row is not None else None,
        "stop_fear": float(stop_row.fear) if stop_row is not None else None,
        "peak_fear": float(max(r.fear for r in rows)) if rows else 0.0,
        "detected_frac": float(len(vis_rows) / max(len(rows), 1)),
        "mean_interest_seen": float(np.mean([r.max_interest for r in vis_rows]))
        if vis_rows else 0.0,
        "fear_stop": float(approacher.cfg.fear_stop),
        "min_big_coverage": float(approacher.cfg.min_big_coverage),
        "max_coverage": float(approacher.cfg.max_coverage),
        "x_stop": float(rows[[r.phase for r in rows].index("stopped")].x)
        if any(r.phase == "stopped" for r in rows) else None,
        "y_stop": float(rows[[r.phase for r in rows].index("stopped")].y)
        if any(r.phase == "stopped" for r in rows) else None,
    }
    result.summary = summary
    return result
