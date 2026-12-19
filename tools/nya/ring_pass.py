"""Ring/gate assist: notice an upright ring, keep it centred and swim through.

The vision model reports the ring (`ring_present`, `ring_dx`, `ring_dy`,
`ring_radius`) and the 3x3 zone map (`zone_interest`, `zone_size`).  In this
task the ring has the robot's eye height and the camera looks nearly forward,
so the assistant:
  * searches by turning towards the last seen side until the ring appears;
  * tracks: steers horizontally using a blend of the zone-centroid column
    (well trained marker/object head) and the ring head's `ring.dx`;
  * swims forward (slowing when off-centre or unsure);
  * when the ring disappears after having been seen (the robot passed through
    its plane), coasts briefly and either finishes or searches for the next
    ring (slalom).

`run_ring_pass()` runs the closed loop in PoolSim with one or several rings
and records samples + crossing metrics against ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .bench import ModelSession, rgb_to_yuv36x24  # noqa: F401 (re-export)
from .pool_sim import PoolConfig, PoolRing, PoolSim


@dataclass
class RingPassConfig:
    detect_threshold: float = 0.45   # ring.present threshold to start tracking
    track_keep_threshold: float = 0.22  # keep tracking through low-confidence dips
    kp_steer: float = 1.25           # turn gain on horizontal error
    zone_weight: float = 0.75        # weight of zone-centroid column error
    ring_weight: float = 0.75        # weight of ring.dx (weakly regressed)
    steer_deadzone: float = 0.04
    steer_ema: float = 0.30
    base_speed: float = 0.45         # forward command while tracking
    slow_speed: float = 0.25         # forward when ring confidence is marginal
    confident_threshold: float = 0.65
    lost_grace: float = 0.30         # coast forward this long after ring loss
    search_turn: float = 0.45
    # gate-fills-the-view cue: zone coverage first grows, then collapses when
    # the ring surrounds the camera view -> go straight through
    need_seen_cov: float = 0.050
    close_cov_drop: float = 0.038
    commit_speed: float = 0.80
    commit_time: float = 1.60        # blind straight travel through the ring


class RingPasser:
    """Vision ring/zone outputs -> (forward, turn, vertical) commands."""

    def __init__(self, config: RingPassConfig | None = None) -> None:
        self.cfg = replace(config) if config is not None else RingPassConfig()
        self.reset()

    def reset(self) -> None:
        self.phase = "search"      # search | track
        self.passed_count = 0
        self.last_side = 1.0
        self.filtered_err = 0.0
        self.last_col = 1.0
        self.lost_time = 0.0
        self.detected_once = False
        self.track_time = 0.0
        self.max_cov = 0.0
        self.commit_elapsed = 0.0
        self.pass_events: list[dict] = []
        self.time = 0.0

    @staticmethod
    def zone_column(zone_interest, zone_size) -> tuple[float, float]:
        """(weighted centroid column 0..2, total weight) from the 3x3 zones."""
        zi = np.asarray(zone_interest, dtype=np.float32).reshape(3, 3)
        zs = np.asarray(zone_size, dtype=np.float32).reshape(3, 3)
        w = zi * (0.02 + np.maximum(zs, 0.0))
        total = float(w.sum())
        if total <= 1e-6:
            return 1.0, 0.0
        cols = np.array([0.0, 1.0, 2.0], dtype=np.float32)[None, :]
        return float((w * cols).sum() / total), total

    def update(
        self,
        ring_present: float,
        ring_dx: float,
        ring_dy: float,
        ring_radius: float,
        zone_interest,
        zone_size,
        dt: float,
    ) -> tuple[float, float, float]:
        """Returns (forward, turn, vertical) commands in [-1, 1]."""
        c = self.cfg
        dt = max(float(dt), 1e-3)
        self.time += dt
        present = float(ring_present)
        dx = float(np.clip(ring_dx, -1.0, 1.0))
        zs = np.asarray(zone_size, dtype=np.float32)
        cov = float(np.maximum(zs, 0.0).sum() / 9.0)

        if self.phase == "commit":
            self.commit_elapsed += dt
            if self.commit_elapsed >= c.commit_time:
                self.passed_count += 1
                self.pass_events.append({
                    "time": float(self.time),
                    "track_time": float(self.track_time),
                    "last_err": float(self.filtered_err),
                })
                self.phase = "search"
                self.lost_time = 0.0
                self.filtered_err = 0.0
                self.track_time = 0.0
                self.max_cov = 0.0
                self.commit_elapsed = 0.0
                self.detected_once = False
                # the next slalom ring is usually on the opposite side
                self.last_side = -1.0 if self.last_side >= 0.0 else 1.0
                return 0.0, 0.0, 0.0
            return float(c.commit_speed), 0.0, 0.0

        # gate-fills-the-view cue (checked before the ring-presence dropout:
        # when the ring surrounds the view, presence and zone coverage both
        # become unreliable at the same moment)
        if (
            self.phase == "track"
            and self.track_time >= 0.8
            and self.max_cov >= c.need_seen_cov
            and cov < c.close_cov_drop
        ):
            self.phase = "commit"
            self.commit_elapsed = 0.0
            return float(c.commit_speed), 0.0, 0.0

        threshold = (
            c.track_keep_threshold if self.phase == "track" else c.detect_threshold
        )
        if present < threshold:
            self.phase = "search"
            return 0.0, float(c.search_turn * self.last_side), 0.0

        if self.phase == "search":
            self.phase = "track"
            self.lost_time = 0.0
            self.filtered_err = 0.0
            self.track_time = 0.0
            self.max_cov = cov
        self.detected_once = True
        self.track_time += dt
        self.max_cov = max(self.max_cov, cov)

        col, weight = self.zone_column(zone_interest, zone_size)
        self.last_col = col
        err_zone = (col - 1.0) if weight > 0.05 else 0.0
        err = c.zone_weight * err_zone + c.ring_weight * dx
        self.filtered_err = c.steer_ema * err + (1.0 - c.steer_ema) * self.filtered_err
        e = float(np.clip(self.filtered_err, -0.6, 0.6))
        if abs(e) < c.steer_deadzone:
            e = 0.0
        turn = float(np.clip(c.kp_steer * e, -0.55, 0.55))
        if e > 0.06:
            self.last_side = 1.0
        elif e < -0.06:
            self.last_side = -1.0
        if present < c.detect_threshold:
            # low-confidence dip while already tracking: still steer, creep
            return float(c.slow_speed * 0.85), turn, 0.0
        forward = c.base_speed if present >= c.confident_threshold else c.slow_speed
        forward *= float(np.clip(1.0 - 0.7 * abs(e), 0.30, 1.0))
        return float(forward), turn, 0.0


def default_ring(cfg: PoolConfig | None = None) -> PoolRing:
    cfg = cfg if cfg is not None else PoolConfig()
    radius = float(min(0.62, cfg.width * 0.18, cfg.depth * 0.28))
    thickness = 0.12
    outer = radius + thickness
    # ring centre at the robot's camera height so horizontal swimming passes
    # straight through the hole without relying on the vertical thruster
    z = float(np.clip(0.58 * cfg.depth, outer + 0.18, cfg.depth - outer - 0.16))
    return PoolRing(
        x=float(min(0.45, cfg.width * 0.5 - outer - 0.25)),
        y=0.80,
        z=z,
        radius=radius,
        thickness=thickness,
        color=(0.98, 0.62, 0.08),
    )


def slalom_rings(
    cfg: PoolConfig | None = None,
    count: int = 2,
    spacing: float = 2.5,
) -> tuple[PoolRing, ...]:
    """Sparse slalom: two staggered rings ~2.5 m apart along +Y.

    With a 10 m pool (the CLI default for --slalom) the robot starts at
    y=-3.0, meets the first ring ~2.05 m ahead and gets 2.5 m to re-centre
    between rings.  An optional third ring can be requested if the pool is
    long enough; beyond two gates the current tiny ring head is still shaky.
    """
    cfg = cfg if cfg is not None else PoolConfig(length=10.0)
    count = int(count)
    radius = 0.58 if count < 3 else 0.75
    thickness = 0.12
    color = (0.98, 0.62, 0.08)
    eye = float(0.58 * cfg.depth)
    y_first = -0.30 * cfg.length + 2.05
    if count >= 3:
        # longer slalom: larger holes and gentler alternation, extra spacing
        xs = (0.30, -0.35, 0.30, -0.30, 0.25)
        dzs = (0.0, -0.02, 0.0, -0.02, 0.0)
    else:
        xs = (0.50, -0.55, 0.35, -0.40, 0.45)
        dzs = (0.0, 0.05, -0.03, 0.02, 0.0)
    out = []
    for k in range(count):
        x = xs[k % len(xs)]
        y = y_first + k * float(spacing)
        y = float(np.clip(y, -cfg.length * 0.5 + 0.9, cfg.length * 0.5 - 0.9))
        out.append(PoolRing(
            x=float(x), y=y, z=float(eye + dzs[k % len(dzs)]),
            radius=radius, thickness=thickness, color=color,
        ))
    return tuple(out)


@dataclass
class RingPassSample:
    time: float
    x: float
    y: float
    z: float
    yaw_deg: float
    ring_present: float
    ring_dx: float
    ring_dy: float
    ring_radius: float
    zone_col: float
    zone_cov: float
    steer_err: float
    forward: float
    turn: float
    vertical: float
    phase: str
    fear: float
    interest: float


@dataclass
class RingCrossing:
    ring_index: int
    time: float
    x: float
    z: float
    radial_error: float
    clearance: float
    passed: bool


@dataclass
class RingPassResult:
    rows: list[RingPassSample] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    rings: tuple[PoolRing, ...] = ()
    crossings: list[RingCrossing] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    reason: str = "timeout"


def run_ring_pass(
    sim_config: PoolConfig | None = None,
    pass_config: RingPassConfig | None = None,
    *,
    rings: tuple[PoolRing, ...] | None = None,
    start_pose: tuple[float, float, float, float] | None = None,
    dt: float = 0.1,
    max_time: float = 45.0,
    seed: int = 1,
    session: ModelSession | None = None,
    collect_frames: bool = False,
) -> RingPassResult:
    """Closed loop: notice ring -> steer while approaching -> pass through.

    The pool is cleared of the floor line and markers so only the upright
    ring(s) drive the vision model's outputs.
    """
    if sim_config is not None:
        cfg = replace(sim_config)
    else:
        # look more horizontally for the ring task so eye-level rings stay in view
        cfg = PoolConfig(cam_pitch_deg=12.0)
    cfg.markers = ()
    cfg.line_width = 0.0
    if rings is None:
        rings = cfg.rings if cfg.rings else (default_ring(cfg),)
    cfg.rings = tuple(rings)
    sim = PoolSim(cfg, seed=seed)
    if start_pose is not None:
        sim.x, sim.y, sim.z, sim.yaw_deg = (float(v) for v in start_pose)
        sim._clamp_robot()
    else:
        sim.x = 0.0
        sim.y = -0.30 * cfg.length
        sim.z = 0.58 * cfg.depth
        sim.yaw_deg = 0.0
        sim._clamp_robot()

    sess = session if session is not None else ModelSession()
    controller = RingPasser(pass_config)
    rows: list[RingPassSample] = []
    frames: list[np.ndarray] = []
    crossings: list[RingCrossing] = []
    next_cross = 0
    forward, turn, vertical = 0.0, 0.0, 0.0
    reason = "timeout"
    steps = max(1, int(round(max_time / dt)))
    for i in range(steps):
        img = sim.step(
            dt, control=(forward, turn, vertical) if i > 0 else (0.0, 0.0, 0.0)
        )
        res = sess.process(sess.to_model_yuv(img), dt=dt, reset=(i == 0))
        rows.append(RingPassSample(
            time=i * dt,
            x=float(sim.x),
            y=float(sim.y),
            z=float(sim.z),
            yaw_deg=float(sim.yaw_deg),
            ring_present=float(res.ring_present),
            ring_dx=float(res.ring_dx),
            ring_dy=float(res.ring_dy),
            ring_radius=float(res.ring_radius),
            zone_col=float(controller.zone_column(
                res.zone_interest, res.zone_size
            )[0]),
            zone_cov=float(np.asarray(res.zone_size, dtype=np.float32).sum() / 9.0),
            steer_err=float(controller.filtered_err),
            forward=float(forward),
            turn=float(turn),
            vertical=float(vertical),
            phase=controller.phase,
            fear=float(res.affects.get("fear", 0.0)),
            interest=float(res.affects.get("interest", 0.0)),
        ))
        if collect_frames:
            frames.append(img.copy())

        # register crossings of ring planes (travel direction +Y)
        while next_cross < len(rings) and sim.y >= rings[next_cross].y:
            ring = rings[next_cross]
            radial = math.hypot(sim.x - ring.x, sim.z - ring.z)
            crossings.append(RingCrossing(
                ring_index=next_cross,
                time=i * dt,
                x=float(sim.x),
                z=float(sim.z),
                radial_error=float(radial),
                clearance=float(ring.radius - radial),
                passed=bool(radial < ring.radius),
            ))
            next_cross += 1

        forward, turn, vertical = controller.update(
            res.ring_present,
            res.ring_dx,
            res.ring_dy,
            res.ring_radius,
            res.zone_interest,
            res.zone_size,
            dt,
        )
        if next_cross >= len(rings):
            reason = "passed_all"
            break
        if sim.y >= cfg.length * 0.5 - 0.30 and next_cross < len(rings):
            reason = "wall_limit"
            break

    result = RingPassResult(
        rows=rows,
        frames=frames,
        rings=tuple(rings),
        crossings=crossings,
    )
    result.reason = reason
    first_det = next(
        (r for r in rows if r.ring_present >= controller.cfg.detect_threshold), None
    )
    summary = {
        "seed": int(seed),
        "frames": len(rows),
        "duration_s": float(rows[-1].time) if rows else 0.0,
        "reason": reason,
        "rings_total": len(rings),
        "rings_passed": int(sum(1 for c in crossings if c.passed)),
        "crossings": [
            {
                "ring_index": c.ring_index,
                "time": round(c.time, 2),
                "radial_error": round(c.radial_error, 3),
                "clearance": round(c.clearance, 3),
                "passed": bool(c.passed),
            }
            for c in crossings
        ],
        "detected": first_det is not None,
        "detect_time_s": float(first_det.time) if first_det is not None else None,
        "detected_frac": float(np.mean([r.ring_present >= controller.cfg.detect_threshold
                                        for r in rows])) if rows else 0.0,
        "pass_events": len(controller.pass_events),
        "first_pass_event": controller.pass_events[0] if controller.pass_events else None,
        "peak_fear": float(max(r.fear for r in rows)) if rows else 0.0,
        "mean_interest": float(np.mean([r.interest for r in rows])) if rows else 0.0,
    }
    if crossings:
        summary["first_clearance_m"] = float(crossings[0].clearance)
        summary["first_radial_error_m"] = float(crossings[0].radial_error)
    result.summary = summary
    return result
