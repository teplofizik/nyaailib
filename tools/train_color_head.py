#!/usr/bin/env python3
"""Trains a tiny per-colour line head for the 36x24 pool YUV frame.

This is the optional second line-perception variant, kept separate from the
shipped 30-output vision model (which stays untouched for ESP32/RPi firmware):

  input [24, 36, 3] YUV u8 (Y, Cb, Cr) -> normalised Y, Cb-0.5, Cr-0.5
  rows 20..22 (lower band around the 86% reference row) -> 1x1 conv 3->24 + relu
  max over rows -> 1x36xhidden column features
  att head:  1x1 conv hidden->6 -> logits per colour/column -> softmax(tau=2) ->
             soft-argmax X -> offset in [-1, 1] for each of 6 line colours
  pres head: attention-weighted pool of the column features -> linear hidden->1
             per colour -> presence logit (attention-pooled, so thin/neutral
             lines such as white/green are not lost behind background maxima)

The head is trained on a mixture of multi-line pool frames (2-3 crossing
coloured lines) and single-line frames of all 6 line colours, across tiles /
plain / stripes / bricks backgrounds.  It is exported as a small numpy-only
artifact (no PyTorch needed for inference) with metrics:

  models/vision/color_head_36x24.npz
  models/vision/color_head_36x24_metrics.json

Run from the repo root:
  python tools/train_color_head.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nya.bench import rgb_to_yuv  # noqa: E402
from nya.multiline import multiline_config  # noqa: E402
from nya.pool_sim import (  # noqa: E402
    BACKGROUND_STYLES,
    PoolConfig,
    PoolSim,
    default_line_path,
    pool_lines,
    s_curve_path,
)
from nya.vision import FRAME_H, FRAME_W, LINE_COLOR_COUNT, LINE_COLORS  # noqa: E402

MODEL_NAME = "color_head_36x24"
ROWS_START = 20
ROWS_END = 23  # exclusive: rows 20, 21, 22
TAU = 2.0
HIDDEN = 32


def _path_length(path) -> float:
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))


def _sample_pose(sim: PoolSim, path, rng: np.random.Generator) -> None:
    """Places the robot near/along `path` with lateral and yaw perturbations."""
    length = _path_length(path)
    if length < 0.2:
        sim.reset()
        return
    s = float(rng.uniform(0.2, max(0.3, length - 0.7)))
    sim.place_on_line(s)
    yaw = math.radians(float(sim.yaw_deg))
    # right-hand normal to the path heading
    nx, ny = math.cos(yaw), -math.sin(yaw)
    lat = float(rng.uniform(-0.45, 0.45))
    sim.x += nx * lat
    sim.y += ny * lat
    sim.yaw_deg += float(rng.uniform(-25.0, 25.0))
    sim._clamp_robot()


def _labels(cfg: PoolConfig, sim: PoolSim) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.full(LINE_COLOR_COUNT, 0.5, dtype=np.float32)
    mask = np.zeros(LINE_COLOR_COUNT, dtype=np.float32)
    for ln in pool_lines(cfg):
        cand = sim._line_candidate(ln)
        if cand[0] > 0.5 and 0 <= cand[2] < LINE_COLOR_COUNT:
            ci = int(cand[2])
            offsets[ci] = float((cand[1] + 1.0) * 0.5)
            mask[ci] = 1.0
    return offsets, mask


def _make_sample(
    rng: np.random.Generator, *, multi_line_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Returns (x [3,24,36] float32, offsets [6] encoded, mask [6], domain).

    domain: 0 = multi-line, 1 = single-line.
    """
    use_multi = bool(rng.uniform() < float(multi_line_fraction))
    if use_multi:
        count = 3 if rng.uniform() < 0.65 else 2
        choices = ("yellow", "red", "blue") if count == 3 else ("yellow", "red")
        target = str(choices[int(rng.integers(0, len(choices)))])
        bg = str(BACKGROUND_STYLES[int(rng.integers(0, len(BACKGROUND_STYLES)))])
        cfg = multiline_config(
            target, count=count, background_style=bg,
            pattern_contrast=float(rng.uniform(0.75, 1.0)),
        )
        domain = 0
    else:
        color = str(LINE_COLORS[int(rng.integers(0, LINE_COLOR_COUNT))])
        bg = str(BACKGROUND_STYLES[int(rng.integers(0, len(BACKGROUND_STYLES)))])
        line_path = None
        if rng.uniform() < 0.35:
            line_path = s_curve_path(
                5.0, 7.0,
                amplitude=float(rng.uniform(0.45, 0.9)),
                wavelength=float(rng.uniform(4.8, 6.2)),
            )
        cfg = PoolConfig(
            line_color_name=color,
            line_path=line_path,
            background_style=bg,
            pattern_contrast=float(rng.uniform(0.75, 1.0)),
            markers=(),
        )
        domain = 1
    sim = PoolSim(cfg, seed=1)
    _sample_pose(sim, default_line_path(cfg), rng)
    img = sim.step(0.0)
    yuv = rgb_to_yuv(img, FRAME_W, FRAME_H).astype(np.float32) / 255.0
    yuv[..., 1:] -= 0.5
    offsets, mask = _labels(cfg, sim)
    return yuv.transpose(2, 0, 1), offsets, mask, domain


def generate_dataset(
    n: int, seed: int, *, multi_line_fraction: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.empty((n, 3, FRAME_H, FRAME_W), dtype=np.float32)
    offsets = np.empty((n, LINE_COLOR_COUNT), dtype=np.float32)
    masks = np.empty((n, LINE_COLOR_COUNT), dtype=np.float32)
    domains = np.empty(n, dtype=np.int8)
    for i in range(n):
        xi, oi, mi, di = _make_sample(
            rng, multi_line_fraction=multi_line_fraction
        )
        x[i] = xi
        offsets[i] = oi
        masks[i] = mi
        domains[i] = di
    return x, offsets, masks, domains


def _make_torch_model(hidden: int):
    import torch
    import torch.nn as nn

    class ColorHeadTorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, hidden, 1)
            self.att = nn.Conv2d(hidden, LINE_COLOR_COUNT, 1)
            self.pres_w = nn.Parameter(torch.zeros(LINE_COLOR_COUNT, hidden))
            self.pres_b = nn.Parameter(torch.zeros(LINE_COLOR_COUNT))
            nn.init.normal_(self.pres_w, std=0.1)
            self.tau = TAU

        def forward(self, x: "torch.Tensor"):
            a = torch.relu(self.c1(x[:, :, ROWS_START:ROWS_END, :]))
            col = a.max(dim=2, keepdim=True).values
            logits = self.att(col)[:, :, 0, :]
            width = logits.shape[-1]
            att = torch.softmax(logits * self.tau, dim=2)
            xs = ((torch.arange(width, dtype=logits.dtype) + 0.5) / width)
            xs = xs.view(1, 1, width)
            offset = (att * xs).sum(dim=2) * 2.0 - 1.0
            pooled = torch.einsum("ncw,nhw->nch", att, col[:, :, 0, :])
            plog = (pooled * self.pres_w.unsqueeze(0)).sum(dim=2) + self.pres_b
            return offset, plog

    return ColorHeadTorch()


def _metrics(offsets: np.ndarray, probs: np.ndarray, targets: np.ndarray,
             masks: np.ndarray, domains: np.ndarray) -> dict:
    raw = offsets.astype(np.float64)
    tgt = targets.astype(np.float64) * 2.0 - 1.0
    pred = probs >= 0.5
    m = masks > 0.5

    def subset(sel) -> dict:
        mm = m[sel]
        if mm.size == 0 or not np.any(mm):
            return {"offset_mae": 0.0, "presence_acc": 0.0,
                    "presence_precision": 0.0, "presence_recall": 0.0,
                    "color_acc_single": 0.0}
        mae = float(np.abs(raw[sel][mm] - tgt[sel][mm]).mean())
        tp = float((pred[sel] & mm).sum())
        fp = float((pred[sel] & ~mm).sum())
        fn = float((~pred[sel] & mm).sum())
        tn = float((~pred[sel] & ~mm).sum())
        acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        # single-line frames: exactly one true line -> argmax colour accuracy
        single = np.sum(mm, axis=1) == 1
        if np.any(single):
            true_col = np.argmax(mm[single], axis=1)
            pred_col = np.argmax(probs[sel][single], axis=1)
            color_acc = float((true_col == pred_col).mean())
        else:
            color_acc = 0.0
        return {
            "offset_mae": mae,
            "presence_acc": float(acc),
            "presence_precision": float(prec),
            "presence_recall": float(rec),
            "color_acc_single": color_acc,
        }

    all_sel = np.ones(len(offsets), dtype=bool)
    out = subset(all_sel)
    out["single_line"] = subset(domains == 1)
    out["multi_line"] = subset(domains == 0)
    return out


def train(args) -> dict:
    import torch
    import torch.nn.functional as F

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(int(args.seed))
    t0 = time.time()
    print(f"generating {args.train_samples} train / {args.val_samples} val ...")
    x_tr, o_tr, m_tr, d_tr = generate_dataset(
        args.train_samples, args.seed + 11,
        multi_line_fraction=args.multi_line_fraction,
    )
    x_va, o_va, m_va, d_va = generate_dataset(
        args.val_samples, args.seed + 101,
        multi_line_fraction=args.multi_line_fraction,
    )
    print(f"dataset ready in {time.time() - t0:.1f}s")

    xtr = torch.from_numpy(x_tr).to(device)
    otr = torch.from_numpy(o_tr).to(device)
    mtr = torch.from_numpy(m_tr).to(device)
    xva = torch.from_numpy(x_va).to(device)

    model = _make_torch_model(int(args.hidden)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=int(args.steps), eta_min=float(args.lr) * 0.2
    )
    gen = torch.Generator().manual_seed(int(args.seed) + 7)
    n = len(xtr)
    bs = min(int(args.batch_size), n)
    for step in range(int(args.steps)):
        idx = torch.randint(0, n, (bs,), generator=gen).to(device)
        off, plog = model(xtr[idx])
        tgt = otr[idx] * 2.0 - 1.0
        mask = mtr[idx]
        loss_off = (((off - tgt) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
        pos_weight = torch.tensor(
            float(args.pos_weight), dtype=plog.dtype, device=plog.device
        )
        loss = loss_off * 4.0 + F.binary_cross_entropy_with_logits(
            plog, mask, pos_weight=pos_weight
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, int(args.steps) // 5) == 0:
            print(f"  step {step + 1}/{args.steps} loss={float(loss):.4f}")

    with torch.no_grad():
        off_va, plog_va = model(xva)
        raw = off_va.cpu().numpy()
        probs = torch.sigmoid(plog_va).cpu().numpy()
    mets = _metrics(raw, probs, o_va, m_va, d_va)
    print(
        "val: offset_mae={:.3f} presence_acc={:.2f} (P {:.2f}/R {:.2f}) "
        "single={} multi={}".format(
            mets["offset_mae"], mets["presence_acc"],
            mets["presence_precision"], mets["presence_recall"],
            {k: round(v, 3) if isinstance(v, float) else v
             for k, v in mets["single_line"].items()},
            {k: round(v, 3) if isinstance(v, float) else v
             for k, v in mets["multi_line"].items()},
        )
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {
        "c1_w": model.c1.weight.detach().cpu().numpy()[:, :, 0, 0].astype(np.float32),
        "c1_b": model.c1.bias.detach().cpu().numpy().astype(np.float32),
        "att_w": model.att.weight.detach().cpu().numpy()[:, :, 0, 0].astype(np.float32),
        "att_b": model.att.bias.detach().cpu().numpy().astype(np.float32),
        "pres_w": model.pres_w.detach().cpu().numpy().astype(np.float32),
        "pres_b": model.pres_b.detach().cpu().numpy().astype(np.float32),
        "rows_start": np.array(ROWS_START, dtype=np.int32),
        "rows_end": np.array(ROWS_END, dtype=np.int32),
        "tau": np.array(TAU, dtype=np.float32),
        "frame_h": np.array(FRAME_H, dtype=np.int32),
        "frame_w": np.array(FRAME_W, dtype=np.int32),
        "colors": np.array(LINE_COLORS),
    }
    weights_path = out_dir / f"{MODEL_NAME}.npz"
    np.savez(weights_path, **weights)
    macs = int(
        3 * args.hidden * (ROWS_END - ROWS_START) * FRAME_W
        + args.hidden * LINE_COLOR_COUNT * FRAME_W * 2
        + args.hidden * LINE_COLOR_COUNT
    )
    metrics = {
        "name": MODEL_NAME,
        "input": [FRAME_H, FRAME_W, 3],
        "rows": [ROWS_START, ROWS_END],
        "hidden": int(args.hidden),
        "tau": TAU,
        "params": int(sum(p.numel() for p in model.parameters())),
        "macs": macs,
        "train_samples": int(args.train_samples),
        "val_samples": int(args.val_samples),
        "multi_line_fraction": float(args.multi_line_fraction),
        "metrics": mets,
        "artifacts": {
            "weights": weights_path.name,
        },
    }
    metrics_path = out_dir / f"{MODEL_NAME}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {weights_path}")
    print(f"wrote {metrics_path}")
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-3)
    p.add_argument("--train-samples", type=int, default=1000)
    p.add_argument("--val-samples", type=int, default=250)
    p.add_argument("--multi-line-fraction", type=float, default=0.5)
    p.add_argument("--pos-weight", type=float, default=1.0,
                   help="BCE positive weight for line presence")
    p.add_argument("--hidden", type=int, default=HIDDEN)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "models" / "vision"))
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
