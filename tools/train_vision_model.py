#!/usr/bin/env python3
"""Trains the 36x24 YUV vision model (line + 3x3 zone heads) with QAT.

Architecture (Nya graph ops), NHWC tensors, 138k MAC budget ~125k:
  input [24, 36, 3] u8 (Y, Cb, Cr)
  conv2d 3x3 s2   3->12  SAME pad (0,1,0,1) + relu
  depthwise 3x3 s2 12    SAME pad (0,1,0,1) + relu
  conv2d 1x1     12->16  + relu                        (stride-4 map 6x9x16)
  depthwise 3x3 s1 16    SAME pad (1,1,1,1) + relu
  conv2d 1x1     16->16  + relu                        (stride-4 refined map)
  zone head: avg_pool2d 2x3 s2x3 -> 3x3x16
             conv2d 1x1 16->2 (interest,size logits) -> sigmoid -> reshape 18
  line head (stride-2 conv1 features 12x18x12):
             conv2d 12x1 12->12 valid -> relu -> reshape 216
             dense 216->24 -> relu -> dense 24->8
             (offset, present, 6 colour scores) -> sigmoid
  concat(line[8], zones[18]) -> output [26] u8

Outputs (see nya/vision.py): line offset encoded 0..1, presence, 6 colour
scores, 9x(interest, size) interleaved.

Training uses a mixture of synthetic 2D scenes (nya/scenes.py: stickers, LEDs,
lines on plain backgrounds) and 3D underwater pool frames (nya/pool_dataset.py:
varied depth, wall/floor/water colours, clarity, noise/blur, camera pitch,
line colour/width/orientation, markers): float pretraining, calibration of
per-tensor activation grids and per-channel weight scales, then QAT with
straight-through fake quantization. `--pool-fraction` selects the pool share
(0 = the original 2D scenes only). Artifacts:
  <out>/vision_36x24_spec.npz  (graph model spec, numpy only)
  <out>/vision_36x24.c/.h      (generated C model)
  <out>/metrics.json           (overall + per-domain metrics: scenes / pool)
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
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nya import (  # noqa: E402
    AffineQuant,
    GraphModelBuilder,
    compile_graph,
    save_graph_model,
    write_c_model,
)
from nya.compiler import conv_pads  # noqa: E402
from nya.pool_dataset import sample_pool_frame  # noqa: E402
from nya.scenes import sample_random_scene  # noqa: E402
from nya.vision import (  # noqa: E402
    FRAME_H,
    FRAME_W,
    LINE_COLOR_COUNT,
    OUTPUT_LINE_COLOR_START,
    OUTPUT_LINE_OFFSET,
    OUTPUT_LINE_PRESENT,
    OUTPUT_RING_DX,
    OUTPUT_RING_DY,
    OUTPUT_RING_PRESENT,
    OUTPUT_RING_RADIUS,
    OUTPUT_RING_START,
    OUTPUT_ZONES_START,
    RING_OUTPUT_COUNT,
    VISION_OUTPUT_COUNT,
    ZONE_COUNT,
    labels_to_targets,
)

MODEL_NAME = "vision_36x24"
INPUT_SCALE = 1.0 / 255.0
HIDDEN_CAP = 8.0
LOGIT_CAP = 6.0

# Channel widths of the architecture.
C_CONV1 = 12
C_PW1 = 16
C_PW2 = 16
C_LINE = 12
C_LINE_HIDDEN = 24
LINE_COLS = FRAME_W // 2   # 18 columns at stride 2
LINE_ROWS = FRAME_H // 2   # 12 rows at stride 2
LINE_FLAT = LINE_COLS * C_LINE  # 216
C_RING_FEAT = 4
C_RING_HIDDEN = 16
RING_COL_FLAT = LINE_COLS * C_RING_FEAT  # 18 columns x 4 = 72
RING_ROW_FLAT = LINE_ROWS * C_RING_FEAT  # 12 rows x 4 = 48
RING_FLAT = RING_COL_FLAT + RING_ROW_FLAT  # 120
ZONE_K_H = (FRAME_H // 4) // 3  # 2 for 24x36, 4 for 48x72
ZONE_K_W = (FRAME_W // 4) // 3  # 3 for 24x36, 6 for 48x72


def _q(dtype: str, scale: float, zp: int = 0) -> AffineQuant:
    return AffineQuant(dtype, float(scale), zp)


def _round_half_away_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, np.floor(x + 0.5), -np.floor(-x + 0.5)).astype(np.int64)


def generate_dataset(n: int, seed: int, pool_fraction: float = 0.0,
                     *, width: int | None = None, height: int | None = None,
                     render_w: int = 120, render_h: int = 90,
                     multi_line_prob: float = 0.0):
    """Builds n samples: a `pool_fraction` share from the 3D pool simulator,
    the rest from the 2D synthetic sticker/line scenes.

    Returns (frames NCHW, labels, targets, domains) with domains 1=pool, 0=2D.
    """
    width = FRAME_W if width is None else int(width)
    height = FRAME_H if height is None else int(height)
    rng = np.random.default_rng(seed)
    frames = np.empty((n, 3, height, width), dtype=np.uint8)
    labels = []
    targets = np.empty((n, VISION_OUTPUT_COUNT), dtype=np.float32)
    domains = np.zeros(n, dtype=np.int8)
    n_pool = int(round(n * max(0.0, min(1.0, float(pool_fraction)))))
    if n_pool > 0:
        split = np.random.default_rng(seed + 7919)
        domains[split.choice(n, size=min(n, n_pool), replace=False)] = 1
    for i in range(n):
        if domains[i] == 1:
            frame_nhwc, lab = sample_pool_frame(
                rng, render_w, render_h, width=width, height=height,
                multi_line_prob=multi_line_prob,
            )
        else:
            frame_nhwc, lab = sample_random_scene(
                rng, augment=True, height=height, width=width
            )
        frames[i] = frame_nhwc.transpose(2, 0, 1)
        labels.append(lab)
        targets[i] = labels_to_targets(lab)
    return frames, labels, targets, domains


def _eval_metrics(preds: np.ndarray, eval_y: np.ndarray) -> dict:
    """Prediction metrics for decoded probabilities (N, 30) vs targets."""
    line_present_true = eval_y[:, OUTPUT_LINE_PRESENT] > 0.5
    line_present_pred = preds[:, OUTPUT_LINE_PRESENT] >= 0.5
    present_acc = float(np.mean(line_present_true == line_present_pred))

    tgt_cols = eval_y[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    pred_cols = preds[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
    color_acc = (
        float(np.mean(np.argmax(pred_cols[line_present_true], axis=1) == np.argmax(tgt_cols[line_present_true], axis=1)))
        if np.any(line_present_true)
        else 0.0
    )
    tgt_offset = 2.0 * eval_y[:, OUTPUT_LINE_OFFSET] - 1.0
    pred_offset = 2.0 * preds[:, OUTPUT_LINE_OFFSET] - 1.0
    offset_mae = (
        float(np.mean(np.abs(pred_offset[line_present_true] - tgt_offset[line_present_true])))
        if np.any(line_present_true)
        else 0.0
    )

    tz = eval_y[:, OUTPUT_ZONES_START:OUTPUT_RING_START].reshape(-1, ZONE_COUNT, 2)
    pz = preds[:, OUTPUT_ZONES_START:OUTPUT_RING_START].reshape(-1, ZONE_COUNT, 2)
    tgt_int = tz[:, :, 0]
    pred_int = pz[:, :, 0]
    int_acc = float(np.mean((pred_int >= 0.5) == (tgt_int >= 0.5)))
    tp = float(np.sum((pred_int >= 0.5) & (tgt_int >= 0.5)))
    fp = float(np.sum((pred_int >= 0.5) & (tgt_int < 0.5)))
    fn = float(np.sum((pred_int < 0.5) & (tgt_int >= 0.5)))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    size_mae = float(np.mean(np.abs(pz[:, :, 1] - tz[:, :, 1])))
    overall_mae = float(np.mean(np.abs(preds - eval_y)))

    ring_true = eval_y[:, OUTPUT_RING_PRESENT] > 0.5
    ring_pred = preds[:, OUTPUT_RING_PRESENT] >= 0.5
    ring_present_acc = float(np.mean(ring_true == ring_pred))
    if np.any(ring_true):
        pdx = 2.0 * preds[ring_true, OUTPUT_RING_DX] - 1.0
        tdx = 2.0 * eval_y[ring_true, OUTPUT_RING_DX] - 1.0
        pdy = 2.0 * preds[ring_true, OUTPUT_RING_DY] - 1.0
        tdy = 2.0 * eval_y[ring_true, OUTPUT_RING_DY] - 1.0
        ring_dx_mae = float(np.mean(np.abs(pdx - tdx)))
        ring_dy_mae = float(np.mean(np.abs(pdy - tdy)))
        ring_radius_mae = float(
            np.mean(np.abs(
                preds[ring_true, OUTPUT_RING_RADIUS]
                - eval_y[ring_true, OUTPUT_RING_RADIUS]
            ))
        )
    else:
        ring_dx_mae = ring_dy_mae = ring_radius_mae = 0.0
    return {
        "line_present_acc": present_acc,
        "line_color_acc": color_acc,
        "line_offset_mae": offset_mae,
        "zone_interest_acc": int_acc,
        "zone_interest_precision": precision,
        "zone_interest_recall": recall,
        "zone_size_mae": size_mae,
        "ring_present_acc": ring_present_acc,
        "ring_dx_mae": ring_dx_mae,
        "ring_dy_mae": ring_dy_mae,
        "ring_radius_mae": ring_radius_mae,
        "overall_mae": overall_mae,
    }


def _same_pad4(in_h, in_w, kh, kw, sh, sw):
    oh = (in_h + sh - 1) // sh
    ow = (in_w + sw - 1) // sw
    pad_top, pad_left = conv_pads(in_h, in_w, kh, kw, sh, sw, oh, ow, "same")
    pad_h_total = max((oh - 1) * sh + kh - in_h, 0)
    pad_w_total = max((ow - 1) * sw + kw - in_w, 0)
    pad_bottom = pad_h_total - pad_top
    pad_right = pad_w_total - pad_left
    # PyTorch F.pad order for NCHW: (left, right, top, bottom)
    return (pad_left, pad_right, pad_top, pad_bottom)


def _load_init_from_spec(spec_path, W, B, device):
    """Warm-starts PyTorch parameters from an exported quantized graph spec.

    Supports the 9-layer base spec (stage 1: backbone + line + zones), the
    previous 13-layer ring-head spec (per-column/row features + dense 16->4
    output: presence/radius rows are reused) and the current 16-layer spec
    (all layers).  Weights are dequantized with their per-output-channel
    scales, biases with weight_scale * input_activation_scale.
    """
    import torch

    z = np.load(spec_path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    tensors = {t["name"]: t for t in meta["tensors"]}
    base_kinds = [
        "conv2d", "depthwise_conv2d", "conv2d", "depthwise_conv2d", "conv2d",
        "conv2d", "conv2d", "dense", "dense",
    ]
    old_ring_kinds = ["conv2d", "conv2d", "dense", "dense"]
    weighted = [op for op in meta["ops"] if op.get("weights") is not None]
    kinds = [op["kind"] for op in weighted]
    if len(kinds) < len(base_kinds) or kinds[: len(base_kinds)] != base_kinds:
        raise ValueError(f"{spec_path}: unsupported graph ops for warm start")
    if len(W) < len(base_kinds):
        raise ValueError("warm start layout mismatch")

    def layer_weights(l, op):
        prefix = str(op["weights"])[: -len("_weights")]
        wq = z[f"{prefix}_weights"].astype(np.float64)
        scales = z[f"{prefix}_weight_scales"].astype(np.float64)
        bq = z[f"{prefix}_bias"].astype(np.float64)
        in_name = op["inputs"][0]
        in_scale = float(tensors[in_name]["q"][1])
        shape = [scales.shape[0]] + [1] * (wq.ndim - 1)
        wf = wq * scales.reshape(*shape)
        bf = bq * scales * in_scale
        if tuple(wf.shape) != tuple(W[l].shape):
            raise ValueError(f"warm start layer {l}: shape {wf.shape} != {tuple(W[l].shape)}")
        if tuple(bf.shape) != tuple(B[l].shape):
            raise ValueError(f"warm start layer {l}: bias shape mismatch")
        return wf, bf

    def copy_layer(l, wf, bf):
        with torch.no_grad():
            W[l].data.copy_(torch.as_tensor(wf, dtype=torch.float32, device=device))
            B[l].data.copy_(torch.as_tensor(bf, dtype=torch.float32, device=device))

    if len(weighted) >= len(base_kinds):
        for l, op in enumerate(weighted[: len(W)]):
            try:
                wf, bf = layer_weights(l, op)
            except ValueError:
                continue
            copy_layer(l, wf, bf)
    else:
        for l, op in enumerate(weighted[: min(len(W), len(base_kinds))]):
            wf, bf = layer_weights(l, op)
            copy_layer(l, wf, bf)


def train(args) -> dict:
    import torch
    import torch.nn.functional as F

    global FRAME_H, FRAME_W, MODEL_NAME
    global LINE_COLS, LINE_ROWS, LINE_FLAT
    global RING_COL_FLAT, RING_ROW_FLAT, RING_FLAT, ZONE_K_H, ZONE_K_W
    FRAME_W = int(getattr(args, "width", 36))
    FRAME_H = int(getattr(args, "height", 24))
    if FRAME_W % 12 or FRAME_H % 12 or FRAME_W < 12 or FRAME_H < 12:
        raise ValueError("width and height must be positive multiples of 12")
    MODEL_NAME = str(getattr(args, "name", "") or f"vision_{FRAME_W}x{FRAME_H}")
    LINE_COLS = FRAME_W // 2
    LINE_ROWS = FRAME_H // 2
    LINE_FLAT = LINE_COLS * C_LINE
    RING_COL_FLAT = LINE_COLS * C_RING_FEAT
    RING_ROW_FLAT = LINE_ROWS * C_RING_FEAT
    RING_FLAT = RING_COL_FLAT + RING_ROW_FLAT
    ZONE_K_H = (FRAME_H // 4) // 3
    ZONE_K_W = (FRAME_W // 4) // 3
    render_w = int(getattr(args, "render_width", 120))
    render_h = int(getattr(args, "render_height", 90))
    multi_line_prob = float(getattr(args, "multi_line_prob", 0.0))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # ---- dataset -----------------------------------------------------------
    t0 = time.time()
    train_frames, _, train_targets, train_dom = generate_dataset(
        args.train_samples, args.seed, args.pool_fraction,
        width=FRAME_W, height=FRAME_H, render_w=render_w, render_h=render_h,
        multi_line_prob=multi_line_prob,
    )
    val_frames, val_labels, val_targets, val_dom = generate_dataset(
        args.val_samples, args.seed + 1, args.pool_fraction,
        width=FRAME_W, height=FRAME_H, render_w=render_w, render_h=render_h,
        multi_line_prob=multi_line_prob,
    )
    print(
        f"dataset: train={len(train_frames)} (pool {int(train_dom.sum())}) "
        f"val={len(val_frames)} (pool {int(val_dom.sum())}) ({time.time() - t0:.1f}s)"
    )

    x_tr_full = torch.tensor(train_frames, dtype=torch.float32, device=device) / 255.0
    y_tr_full = torch.tensor(train_targets, dtype=torch.float32, device=device)
    x_va_full = torch.tensor(val_frames, dtype=torch.float32, device=device) / 255.0
    y_va_full = torch.tensor(val_targets, dtype=torch.float32, device=device)

    pads1 = _same_pad4(FRAME_H, FRAME_W, 3, 3, 2, 2)          # conv1: 24x36 -> 12x18
    pads2 = _same_pad4(FRAME_H // 2, FRAME_W // 2, 3, 3, 2, 2)  # dw1: 12x18 -> 6x9
    pads3 = _same_pad4(FRAME_H // 4, FRAME_W // 4, 3, 3, 1, 1)  # dw2: 6x9 -> 6x9

    # ---- parameters (C order: conv [out,kh,kw,in], dw [C,kh,kw], dense [out,in])
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 2)

    def init_w(shape, fan_in, last=False):
        t = torch.randn(*shape, generator=gen, dtype=torch.float32)
        k = math.sqrt(2.0 / fan_in) if not last else 0.35
        return torch.nn.Parameter((t * k).to(device))

    W = [
        init_w((C_CONV1, 3, 3, 3), 3 * 9),          # 0 conv1
        init_w((C_CONV1, 3, 3), 9),                 # 1 dw1
        init_w((C_PW1, 1, 1, C_CONV1), C_CONV1),    # 2 pw1
        init_w((C_PW1, 3, 3), 9),                   # 3 dw2
        init_w((C_PW2, 1, 1, C_PW1), C_PW1),        # 4 pw2
        init_w((2, 1, 1, C_PW2), C_PW2, True),      # 5 zone logits
        init_w((C_LINE, LINE_ROWS, 1, C_CONV1), LINE_ROWS * C_CONV1),  # 6 line conv
        init_w((C_LINE_HIDDEN, LINE_FLAT), LINE_FLAT),  # 7 line hidden
        init_w((8, C_LINE_HIDDEN), C_LINE_HIDDEN, True),  # 8 line dense
        init_w((C_RING_FEAT, LINE_ROWS, 1, C_CONV1), LINE_ROWS * C_CONV1),  # 9 ring col conv
        init_w((C_RING_FEAT, 1, LINE_COLS, C_CONV1), LINE_COLS * C_CONV1),  # 10 ring row conv
        init_w((C_RING_HIDDEN, RING_FLAT), RING_FLAT),                      # 11 ring hidden
        init_w((RING_OUTPUT_COUNT, C_RING_HIDDEN), C_RING_HIDDEN, True),    # 12 ring out
    ]
    B = [
        torch.nn.Parameter(torch.zeros(n, device=device))
        for n in (C_CONV1, C_CONV1, C_PW1, C_PW1, C_PW2, 2, C_LINE, C_LINE_HIDDEN, 8,
                  C_RING_FEAT, C_RING_FEAT, C_RING_HIDDEN, RING_OUTPUT_COUNT)
    ]
    params = [*W, *B]
    init_from = getattr(args, "init_from", None)
    if init_from in (None, "", "none", "None"):
        init_from = None
    elif init_from == "auto":
        default_init = (
            TOOLS_DIR.parent / "models" / "vision" / "vision_36x24_stage1_spec.npz"
        )
        if FRAME_H == 24 and FRAME_W == 36 and default_init.exists():
            init_from = str(default_init)
        else:
            print("warm start: auto is only available for 36x24; training from scratch")
            init_from = None
    if init_from:
        _load_init_from_spec(init_from, W, B, device)
        print(f"warm start: initialized from {init_from}")
    else:
        print("training from scratch (scratch init)")

    def forward_float(x, with_parts=False):
        p1 = F.conv2d(F.pad(x, pads1), W[0].permute(0, 3, 1, 2), B[0], stride=2)
        a1 = F.relu(p1)
        p2 = F.conv2d(
            F.pad(a1, pads2), W[1].unsqueeze(1), B[1], stride=2, groups=C_CONV1
        )
        a2 = F.relu(p2)
        p3 = F.conv2d(a2, W[2].permute(0, 3, 1, 2), B[2], stride=1)
        a3 = F.relu(p3)
        p4 = F.conv2d(
            F.pad(a3, pads3), W[3].unsqueeze(1), B[3], stride=1, groups=C_PW1
        )
        a4 = F.relu(p4)
        p5 = F.conv2d(a4, W[4].permute(0, 3, 1, 2), B[4], stride=1)
        a5 = F.relu(p5)
        pool = F.avg_pool2d(a5, kernel_size=(ZONE_K_H, ZONE_K_W),
                            stride=(ZONE_K_H, ZONE_K_W))
        pz = F.conv2d(pool, W[5].permute(0, 3, 1, 2), B[5])
        zone = torch.sigmoid(pz)
        pl = F.conv2d(a1, W[6].permute(0, 3, 1, 2), B[6])
        al = F.relu(pl)
        feat = al.permute(0, 2, 3, 1).reshape(-1, LINE_FLAT)
        ph = F.linear(feat, W[7], B[7])
        ah = F.relu(ph)
        pln = F.linear(ah, W[8], B[8])
        line = torch.sigmoid(pln)
        zone_flat = zone.permute(0, 2, 3, 1).reshape(-1, 2 * ZONE_COUNT)
        prc = F.conv2d(a1, W[9].permute(0, 3, 1, 2), B[9], stride=1)
        arc = F.relu(prc)                                   # (N, 4, 1, 18) per-column
        prr = F.conv2d(a1, W[10].permute(0, 3, 1, 2), B[10], stride=1)
        arr = F.relu(prr)                                   # (N, 4, 12, 1) per-row
        ring_flat = torch.cat([
            arc.permute(0, 2, 3, 1).reshape(-1, RING_COL_FLAT),
            arr.permute(0, 2, 3, 1).reshape(-1, RING_ROW_FLAT),
        ], dim=1)
        prh = F.linear(ring_flat, W[11], B[11])
        arh = F.relu(prh)
        prl = F.linear(arh, W[12], B[12])
        ring = torch.sigmoid(prl)
        out = torch.cat([line, zone_flat, ring], dim=1)
        if with_parts:
            return out, [p1, p2, p3, p4, p5, pz, pl, ph, pln, prc, prr, prh, prl]
        return out

    def compute_loss(out, targets):
        pred_off = out[:, OUTPUT_LINE_OFFSET]
        pred_pres = out[:, OUTPUT_LINE_PRESENT]
        pred_col = out[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
        zones = out[:, OUTPUT_ZONES_START:OUTPUT_RING_START].reshape(-1, ZONE_COUNT, 2)
        pred_int = zones[:, :, 0]
        pred_size = zones[:, :, 1]

        tgt_off = targets[:, OUTPUT_LINE_OFFSET]
        tgt_pres = targets[:, OUTPUT_LINE_PRESENT]
        tgt_col = targets[:, OUTPUT_LINE_COLOR_START : OUTPUT_LINE_COLOR_START + LINE_COLOR_COUNT]
        tz = targets[:, OUTPUT_ZONES_START:OUTPUT_RING_START].reshape(-1, ZONE_COUNT, 2)
        tgt_int = tz[:, :, 0]
        tgt_size = tz[:, :, 1]
        ring_out = out[:, OUTPUT_RING_START:OUTPUT_RING_START + RING_OUTPUT_COUNT]
        ring_tgt = targets[:, OUTPUT_RING_START:OUTPUT_RING_START + RING_OUTPUT_COUNT]
        pred_rpres = ring_out[:, 0]
        tgt_rpres = ring_tgt[:, 0]
        pred_rgeo = ring_out[:, 1:4]
        tgt_rgeo = ring_tgt[:, 1:4]

        eps = 1e-4

        def bce(p, t, pos_weight=1.0, sample_mask=None):
            p = p.clamp(eps, 1.0 - eps)
            per = -(pos_weight * t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p))
            if sample_mask is not None:
                per = per[sample_mask]
            return per.mean()

        mask = tgt_pres > 0.5
        loss_pres = bce(pred_pres, tgt_pres)
        if mask.any():
            loss_col = bce(pred_col[mask], tgt_col[mask]) + 0.5 * bce(pred_col, tgt_col)
        else:
            loss_col = 0.5 * bce(pred_col, tgt_col)
        loss_int = bce(pred_int, tgt_int, pos_weight=2.0)
        loss_size = torch.mean((pred_size - tgt_size) ** 2)
        loss_off = torch.sum(((pred_off - tgt_off) ** 2) * tgt_pres) / tgt_pres.sum().clamp(min=1.0)
        loss_rpres = bce(pred_rpres, tgt_rpres, pos_weight=2.5)
        rmask = tgt_rpres > 0.5
        if rmask.any():
            loss_rgeo = torch.mean((pred_rgeo[rmask] - tgt_rgeo[rmask]) ** 2)
        else:
            loss_rgeo = pred_rgeo.sum() * 0.0
        return (
            2.0 * loss_pres
            + args.color_weight * loss_col
            + 1.5 * loss_int
            + 1.5 * loss_size
            + 2.0 * loss_off
            + 2.5 * loss_rpres
            + args.ring_weight * loss_rgeo
        )

    def batches(x, y, batch_size, shuffle):
        n = x.shape[0]
        if shuffle:
            perm = torch.randperm(n, device=x.device)
        else:
            perm = torch.arange(n, device=x.device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            yield x[idx], y[idx]

    def eval_loss(forward):
        total = 0.0
        count = 0
        with torch.no_grad():
            for xb, yb in batches(x_va_full, y_va_full, args.batch_size, False):
                loss = compute_loss(forward(xb), yb)
                total += float(loss.item()) * xb.shape[0]
                count += xb.shape[0]
        return total / max(count, 1)

    # ---- 1. float pretraining ----------------------------------------------
    opt = torch.optim.Adam(params, lr=args.lr_float)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs_float), eta_min=args.lr_float * 0.05
    )
    best_val = eval_loss(forward_float)
    best_state = [p.detach().clone() for p in params]
    t0 = time.time()
    for epoch in range(args.epochs_float):
        for xb, yb in batches(x_tr_full, y_tr_full, args.batch_size, True):
            opt.zero_grad()
            loss = compute_loss(forward_float(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        val = eval_loss(forward_float)
        if val < best_val:
            best_val = val
            best_state = [p.detach().clone() for p in params]
        if (epoch + 1) % max(1, args.epochs_float // 5) == 0 or epoch == args.epochs_float - 1:
            print(f"float epoch {epoch + 1}/{args.epochs_float}: val loss {val:.4f} (best {best_val:.4f})")
    for p, s in zip(params, best_state):
        p.data.copy_(s)
    float_val_loss = best_val
    print(f"float model: best val loss {float_val_loss:.4f} ({time.time() - t0:.1f}s)")

    # ---- 2. calibration ----------------------------------------------------
    hidden_count = 9  # a1..a5 grids + line feat/hidden + ring col/row relu + ring hidden
    hidden_max = [0.0] * 9
    ring_feat_max = 0.0
    max_abs = [0.0, 0.0, 0.0]  # zone logits, line logits, ring logits
    with torch.no_grad():
        n_cal = min(1500, x_tr_full.shape[0])
        for xb, _ in batches(x_tr_full[:n_cal], y_tr_full[:n_cal], args.batch_size, False):
            _, parts = forward_float(xb, with_parts=True)
            p1, p2, p3, p4, p5, pz, pl, ph, pln, prc, prr, prh, prl = parts
            for k, t in enumerate((p1, p2, p3, p4, p5, pl, ph, prh)):
                hidden_max[k if k < 7 else 8] = max(
                    hidden_max[k if k < 7 else 8], float(torch.relu(t).max().item())
                )
            ring_feat_max = max(
                ring_feat_max,
                float(torch.relu(prc).max().item()),
                float(torch.relu(prr).max().item()),
            )
            max_abs[0] = max(max_abs[0], float(pz.abs().max().item()))
            max_abs[1] = max(max_abs[1], float(pln.abs().max().item()))
            max_abs[2] = max(max_abs[2], float(prl.abs().max().item()))

    hidden_max[7] = ring_feat_max
    hidden_scales = []
    for k in range(hidden_count):
        span = min(max(hidden_max[k] * 1.10, 0.02), HIDDEN_CAP)
        hidden_scales.append(float(span / 255.0))
    zone_logit_scale = float(min(max(max_abs[0] * 1.10, 0.5), LOGIT_CAP) / 127.0)
    line_logit_scale = float(min(max(max_abs[1] * 1.10, 0.5), LOGIT_CAP) / 127.0)
    ring_logit_scale = float(min(max(max_abs[2] * 1.10, 0.5), LOGIT_CAP) / 127.0)
    h1, h2, h3, h4, h5, h6, h7, h8, h9 = hidden_scales
    print(
        f"calibration: hidden_scales={[round(s, 5) for s in hidden_scales]} "
        f"zone_logit_scale={zone_logit_scale:.5f} line_logit_scale={line_logit_scale:.5f} "
        f"ring_logit_scale={ring_logit_scale:.5f}"
    )

    # scale index map for layers 0..12
    # (line/ring convs take conv1_relu -> h1; ring col/row share h8)
    in_scales = [INPUT_SCALE, h1, h2, h3, h4, h5, h1, h6, h7, h1, h1, h8, h9]
    out_scales = [h1, h2, h3, h4, h5, zone_logit_scale, h6, h7, line_logit_scale,
                  h8, h8, h9, ring_logit_scale]
    w_scales: list[np.ndarray] = []
    b_scales: list[np.ndarray] = []
    for l in range(len(W)):
        w_cpu = W[l].detach().cpu().numpy().astype(np.float64)
        flat = w_cpu.reshape(w_cpu.shape[0], -1)
        ws = np.maximum(np.abs(flat).max(axis=1) / 127.0, 1e-6).astype(np.float64)
        w_scales.append(ws)
        b_scales.append((ws * float(in_scales[l])).astype(np.float64))

    def _ws_t(l):
        return torch.tensor(w_scales[l], dtype=torch.float32, device=device)

    def _bs_t(l):
        return torch.tensor(b_scales[l], dtype=torch.float32, device=device)

    out_scale_t = [torch.tensor(float(s), dtype=torch.float32, device=device) for s in out_scales]
    prob_scale_t = torch.tensor(1.0 / 255.0, dtype=torch.float32, device=device)

    def fq(x, scale, zp, lo, hi):
        dq = (torch.clamp(torch.round(x / scale + zp), lo, hi) - zp) * scale
        return x + (dq - x).detach()

    def fq_w(w, ws_t):
        shape = [ws_t.shape[0]] + [1] * (w.dim() - 1)
        sc = ws_t.view(*shape)
        dq = torch.clamp(torch.round(w / sc), -127.0, 127.0) * sc
        return w + (dq - w).detach()

    def fq_b(b, bs_t):
        dq = torch.round(b / bs_t) * bs_t
        return b + (dq - b).detach()

    def forward_qat(x):
        p1 = F.conv2d(
            F.pad(x, pads1),
            fq_w(W[0], _ws_t(0)).permute(0, 3, 1, 2),
            fq_b(B[0], _bs_t(0)),
            stride=2,
        )
        a1 = fq(p1, out_scale_t[0], 0.0, 0.0, 255.0)
        p2 = F.conv2d(
            F.pad(a1, pads2),
            fq_w(W[1], _ws_t(1)).unsqueeze(1),
            fq_b(B[1], _bs_t(1)),
            stride=2,
            groups=C_CONV1,
        )
        a2 = fq(p2, out_scale_t[1], 0.0, 0.0, 255.0)
        p3 = F.conv2d(a2, fq_w(W[2], _ws_t(2)).permute(0, 3, 1, 2), fq_b(B[2], _bs_t(2)))
        a3 = fq(p3, out_scale_t[2], 0.0, 0.0, 255.0)
        p4 = F.conv2d(
            F.pad(a3, pads3),
            fq_w(W[3], _ws_t(3)).unsqueeze(1),
            fq_b(B[3], _bs_t(3)),
            stride=1,
            groups=C_PW1,
        )
        a4 = fq(p4, out_scale_t[3], 0.0, 0.0, 255.0)
        p5 = F.conv2d(a4, fq_w(W[4], _ws_t(4)).permute(0, 3, 1, 2), fq_b(B[4], _bs_t(4)))
        a5 = fq(p5, out_scale_t[4], 0.0, 0.0, 255.0)

        pool = F.avg_pool2d(a5, kernel_size=(ZONE_K_H, ZONE_K_W),
                            stride=(ZONE_K_H, ZONE_K_W))
        pool = fq(pool, out_scale_t[4], 0.0, 0.0, 255.0)
        pz = F.conv2d(
            pool, fq_w(W[5], _ws_t(5)).permute(0, 3, 1, 2), fq_b(B[5], _bs_t(5))
        )
        pzq = fq(pz, out_scale_t[5], 0.0, -128.0, 127.0)
        zone = fq(torch.sigmoid(pzq), prob_scale_t, 0.0, 0.0, 255.0)

        pl = F.conv2d(
            a1, fq_w(W[6], _ws_t(6)).permute(0, 3, 1, 2), fq_b(B[6], _bs_t(6))
        )
        al = fq(pl, out_scale_t[6], 0.0, 0.0, 255.0)
        feat = al.permute(0, 2, 3, 1).reshape(-1, LINE_FLAT)
        ph = F.linear(feat, fq_w(W[7], _ws_t(7)), fq_b(B[7], _bs_t(7)))
        ah = fq(ph, out_scale_t[7], 0.0, 0.0, 255.0)
        pln = F.linear(ah, fq_w(W[8], _ws_t(8)), fq_b(B[8], _bs_t(8)))
        plnq = fq(pln, out_scale_t[8], 0.0, -128.0, 127.0)
        line = fq(torch.sigmoid(plnq), prob_scale_t, 0.0, 0.0, 255.0)
        zone_flat = zone.permute(0, 2, 3, 1).reshape(-1, 2 * ZONE_COUNT)
        prc = F.conv2d(
            a1, fq_w(W[9], _ws_t(9)).permute(0, 3, 1, 2), fq_b(B[9], _bs_t(9)), stride=1
        )
        arc = fq(prc, out_scale_t[9], 0.0, 0.0, 255.0)
        prr = F.conv2d(
            a1, fq_w(W[10], _ws_t(10)).permute(0, 3, 1, 2), fq_b(B[10], _bs_t(10)), stride=1
        )
        arr = fq(prr, out_scale_t[10], 0.0, 0.0, 255.0)
        ring_flat = torch.cat([
            arc.permute(0, 2, 3, 1).reshape(-1, RING_COL_FLAT),
            arr.permute(0, 2, 3, 1).reshape(-1, RING_ROW_FLAT),
        ], dim=1)
        prh = F.linear(ring_flat, fq_w(W[11], _ws_t(11)), fq_b(B[11], _bs_t(11)))
        arh = fq(prh, out_scale_t[11], 0.0, 0.0, 255.0)
        prl = F.linear(arh, fq_w(W[12], _ws_t(12)), fq_b(B[12], _bs_t(12)))
        prlq = fq(prl, out_scale_t[12], 0.0, -128.0, 127.0)
        ring = fq(torch.sigmoid(prlq), prob_scale_t, 0.0, 0.0, 255.0)
        return torch.cat([line, zone_flat, ring], dim=1)

    # ---- 3. QAT fine-tuning ------------------------------------------------
    qat_start = eval_loss(forward_qat)
    print(f"QAT start val loss = {qat_start:.4f}")
    opt = torch.optim.Adam(params, lr=args.lr_qat)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs_qat), eta_min=args.lr_qat * 0.05
    )
    best_val = qat_start
    best_state = [p.detach().clone() for p in params]
    t0 = time.time()
    for epoch in range(args.epochs_qat):
        for xb, yb in batches(x_tr_full, y_tr_full, args.batch_size, True):
            opt.zero_grad()
            loss = compute_loss(forward_qat(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        val = eval_loss(forward_qat)
        if val < best_val:
            best_val = val
            best_state = [p.detach().clone() for p in params]
        if (epoch + 1) % max(1, args.epochs_qat // 5) == 0 or epoch == args.epochs_qat - 1:
            print(f"QAT epoch {epoch + 1}/{args.epochs_qat}: val loss {val:.4f} (best {best_val:.4f})")
    for p, s in zip(params, best_state):
        p.data.copy_(s)
    qat_val_loss = best_val
    print(f"QAT: best val loss {qat_val_loss:.4f} ({time.time() - t0:.1f}s)")

    # ---- 4. quantize parameters -> GraphModelBuilder ----------------------
    w_q: list[np.ndarray] = []
    b_q: list[np.ndarray] = []
    for l in range(len(W)):
        Wnp = W[l].detach().cpu().numpy().astype(np.float64)
        Bnp = B[l].detach().cpu().numpy().astype(np.float64)
        ws = w_scales[l]
        shape = [ws.shape[0]] + [1] * (Wnp.ndim - 1)
        Wqi = np.clip(_round_half_away_np(Wnp / ws.reshape(*shape)), -127, 127).astype(np.int8)
        bqi = _round_half_away_np(Bnp / b_scales[l])
        if bqi.min() < -(2**31) or bqi.max() > 2**31 - 1:
            raise RuntimeError(f"layer {l}: bias does not fit int32")
        w_q.append(Wqi)
        b_q.append(bqi.astype(np.int32))

    q_in = _q("u8", INPUT_SCALE)
    q_h1, q_h2, q_h3, q_h4, q_h5, q_h6, q_h7, q_h8, q_h9 = (_q("u8", s) for s in hidden_scales)
    q_zlogit = _q("s8", zone_logit_scale)
    q_llogit = _q("s8", line_logit_scale)
    q_rlogit = _q("s8", ring_logit_scale)
    q_prob = _q("u8", 1.0 / 255.0)

    b = GraphModelBuilder(MODEL_NAME, (FRAME_H, FRAME_W, 3), q_in)
    b.conv2d("input", "conv1", w_q[0], w_scales[0], q_h1, stride=2, padding="same", bias=b_q[0])
    b.activation("conv1", "conv1_relu", "relu")
    b.depthwise_conv2d("conv1_relu", "dw1", w_q[1], w_scales[1], q_h2, stride=2, padding="same",
                       bias=b_q[1])
    b.activation("dw1", "dw1_relu", "relu")
    b.conv2d("dw1_relu", "pw1", w_q[2], w_scales[2], q_h3, stride=1, padding="valid", bias=b_q[2])
    b.activation("pw1", "pw1_relu", "relu")
    b.depthwise_conv2d("pw1_relu", "dw2", w_q[3], w_scales[3], q_h4, stride=1, padding="same",
                       bias=b_q[3])
    b.activation("dw2", "dw2_relu", "relu")
    b.conv2d("dw2_relu", "pw2", w_q[4], w_scales[4], q_h5, stride=1, padding="valid", bias=b_q[4])
    b.activation("pw2", "pw2_relu", "relu")
    # zone head
    b.avg_pool2d("pw2_relu", "zone_pool", kernel=(ZONE_K_H, ZONE_K_W),
                 stride=(ZONE_K_H, ZONE_K_W), padding="valid")
    b.conv2d("zone_pool", "zone_logits", w_q[5], w_scales[5], q_zlogit, stride=1, padding="valid",
             bias=b_q[5])
    b.activation("zone_logits", "zone_prob", "sigmoid", q_prob)
    b.reshape("zone_prob", "zone_flat", (2 * ZONE_COUNT,))
    # line head (from stride-2 conv1 features: 12 rows x 18 cols)
    b.conv2d("conv1_relu", "line_feat", w_q[6], w_scales[6], q_h6, stride=1, padding="valid",
             bias=b_q[6])
    b.activation("line_feat", "line_relu", "relu")
    b.reshape("line_relu", "line_flat", (LINE_FLAT,))
    b.dense("line_flat", "line_hidden", w_q[7], w_scales[7], q_h7, bias=b_q[7])
    b.activation("line_hidden", "line_hidden_relu", "relu")
    b.dense("line_hidden_relu", "line_logits", w_q[8], w_scales[8], q_llogit, bias=b_q[8])
    b.activation("line_logits", "line_out", "sigmoid", q_prob)
    # ring/gate head: per-column and per-row spatial features at stride 2
    b.conv2d("conv1_relu", "ring_col", w_q[9], w_scales[9], q_h8, stride=1, padding="valid",
             bias=b_q[9])
    b.activation("ring_col", "ring_col_relu", "relu")
    b.conv2d("conv1_relu", "ring_row", w_q[10], w_scales[10], q_h8, stride=1, padding="valid",
             bias=b_q[10])
    b.activation("ring_row", "ring_row_relu", "relu")
    b.reshape("ring_col_relu", "ring_col_flat", (RING_COL_FLAT,))
    b.reshape("ring_row_relu", "ring_row_flat", (RING_ROW_FLAT,))
    b.concat(["ring_col_flat", "ring_row_flat"], "ring_flat")
    b.dense("ring_flat", "ring_hidden", w_q[11], w_scales[11], q_h9, bias=b_q[11])
    b.activation("ring_hidden", "ring_hidden_relu", "relu")
    b.dense("ring_hidden_relu", "ring_logits", w_q[12], w_scales[12], q_rlogit, bias=b_q[12])
    b.activation("ring_logits", "ring_out", "sigmoid", q_prob)
    b.concat(["line_out", "zone_flat"], "line_zones_out")
    b.concat(["line_zones_out", "ring_out"], "out")
    compiled = compile_graph(b)

    # ---- 5. evaluate the bit-exact compiled model -------------------------
    # Stratified evaluation subset: keep the pool share of the validation set.
    n_eval = min(args.eval_samples, x_va_full.shape[0])
    pool_idx = np.nonzero(val_dom == 1)[0]
    scene_idx = np.nonzero(val_dom == 0)[0]
    n_pool_eval = min(len(pool_idx), int(round(n_eval * args.pool_fraction)))
    n_scene_eval = min(len(scene_idx), n_eval - n_pool_eval)
    rng_eval = np.random.default_rng(args.seed + 101)
    eval_idx = np.concatenate([
        rng_eval.choice(scene_idx, size=n_scene_eval, replace=False),
        rng_eval.choice(pool_idx, size=n_pool_eval, replace=False),
    ]) if len(pool_idx) and len(scene_idx) else np.arange(n_eval)
    eval_x_nhwc = np.ascontiguousarray(val_frames[eval_idx].transpose(0, 2, 3, 1))
    eval_y = val_targets[eval_idx]
    eval_dom = val_dom[eval_idx]
    t0 = time.time()
    preds_u8 = np.stack([compiled.simulate(frame) for frame in eval_x_nhwc])
    preds = preds_u8.astype(np.float32) / 255.0
    t_sim = time.time() - t0

    eval_metrics = _eval_metrics(preds, eval_y)
    domain_metrics = {}
    for name, flag in (("scenes", 0), ("pool", 1)):
        mask = eval_dom == flag
        if np.any(mask):
            m = _eval_metrics(preds[mask], eval_y[mask])
            m["samples"] = int(mask.sum())
            domain_metrics[name] = m

    metrics = {
        "model": MODEL_NAME,
        "architecture": {
            "input": [FRAME_H, FRAME_W, 3],
            "conv1": f"3x3 s2 3->{C_CONV1} same+relu",
            "dw1": f"3x3 s2 {C_CONV1} depthwise same+relu",
            "pw1": f"1x1 {C_CONV1}->{C_PW1} +relu",
            "dw2": f"3x3 s1 {C_PW1} depthwise same+relu",
            "pw2": f"1x1 {C_PW1}->{C_PW2} +relu",
            "zone_head": (
                f"avgpool {ZONE_K_H}x{ZONE_K_W} s{ZONE_K_H}x{ZONE_K_W} -> "
                f"1x1 {C_PW2}->2 -> sigmoid -> reshape {2 * ZONE_COUNT}"
            ),
            "line_head": (
                f"conv 12x1 {C_CONV1}->{C_LINE} -> relu -> reshape {LINE_FLAT} -> "
                f"dense {LINE_FLAT}->{C_LINE_HIDDEN} -> relu -> dense {C_LINE_HIDDEN}->8 -> sigmoid"
            ),
            "ring_head": (
                f"conv {LINE_ROWS}x1 {C_CONV1}->{C_RING_FEAT} + conv 1x{LINE_COLS} "
                f"{C_CONV1}->{C_RING_FEAT} (valid, stride 2 features) -> relu -> "
                f"reshape {RING_COL_FLAT}+{RING_ROW_FLAT} -> dense {RING_FLAT}->{C_RING_HIDDEN} "
                f"-> relu -> dense {C_RING_HIDDEN}->{RING_OUTPUT_COUNT} -> sigmoid"
            ),
            "output": "concat(line[8], zones[18], ring[4]) = 30",
        },
        "samples": {
            "train": int(args.train_samples),
            "train_pool": int(train_dom.sum()),
            "val": int(args.val_samples),
            "eval": int(n_eval),
            "eval_pool": int(eval_dom.sum()),
            "pool_fraction": float(args.pool_fraction),
        },
        "seed": int(args.seed),
        "device": str(device),
        "epochs": {"float": int(args.epochs_float), "qat": int(args.epochs_qat)},
        "float_val_loss": float(float_val_loss),
        "qat_val_loss": float(qat_val_loss),
        "metrics": {**eval_metrics, "eval_sim_seconds": float(t_sim)},
        "domains": domain_metrics,
        "scales": {
            "input": INPUT_SCALE,
            "hidden_u8": hidden_scales,
            "zone_logit_s8": zone_logit_scale,
            "line_logit_s8": line_logit_scale,
            "ring_logit_s8": ring_logit_scale,
            "output_prob_u8": 1.0 / 255.0,
        },
        "macs": int(compiled.macs),
        "arena_bytes": int(compiled.arena_bytes),
        "weight_params": int(sum(a.size for a in w_q) + sum(a.size for a in b_q)),
    }
    print("compiled model vs labels:")
    for k in (
        "line_present_acc",
        "line_color_acc",
        "line_offset_mae",
        "zone_interest_acc",
        "zone_interest_precision",
        "zone_interest_recall",
        "zone_size_mae",
        "ring_present_acc",
        "ring_dx_mae",
        "ring_dy_mae",
        "ring_radius_mae",
        "overall_mae",
    ):
        line = f"  {k:26s} {metrics['metrics'][k]:.4f}"
        for name, mm in domain_metrics.items():
            line += f"   {name}={mm[k]:.4f}"
        print(line)
    print(
        f"model: macs={compiled.macs} arena_bytes={compiled.arena_bytes} "
        f"weights={metrics['weight_params']} eval_sim={t_sim:.1f}s for {n_eval} frames"
    )

    # ---- 6. write artifacts ------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_graph_model(b, out_dir / f"{MODEL_NAME}_spec.npz")
    write_c_model(compiled, out_dir)
    metrics_path = out_dir / (
        "metrics.json" if MODEL_NAME == "vision_36x24" else f"{MODEL_NAME}_metrics.json"
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out_dir / f'{MODEL_NAME}_spec.npz'}")
    print(f"wrote {out_dir / MODEL_NAME}.c")
    print(f"wrote {out_dir / MODEL_NAME}.h")
    print(f"wrote {metrics_path}")
    return metrics


def parse_args(argv=None):
    default_out = TOOLS_DIR.parent / "models" / "vision"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(default_out))
    p.add_argument("--device", default="cpu", help="cpu (or cuda if your torch build supports it)")
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--width", type=int, default=36,
                   help="model input width (multiple of 12; ESP32-CAM uses 36)")
    # --width/--height multiple-of-12 requirement is enforced in train()
    p.add_argument("--height", type=int, default=24,
                   help="model input height (multiple of 12; ESP32-CAM uses 24)")
    p.add_argument("--name", default="",
                   help="model name (default vision_<width>x<height>)")
    p.add_argument("--render-width", type=int, default=120,
                   help="3D pool renderer width before downsampling")
    p.add_argument("--render-height", type=int, default=90,
                   help="3D pool renderer height before downsampling")
    p.add_argument("--multi-line-prob", type=float, default=0.0,
                   help="probability that a pool frame has 2-3 crossing floor lines "
                        "(labels follow the line closest to frame centre)")
    p.add_argument("--train-samples", type=int, default=12000)
    p.add_argument("--val-samples", type=int, default=1200)
    p.add_argument("--pool-fraction", type=float, default=0.4,
                   help="share of 3D pool simulator frames (0 = old scenes only)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs-float", type=int, default=60)
    p.add_argument("--epochs-qat", type=int, default=8)
    p.add_argument("--lr-float", type=float, default=8e-4)
    p.add_argument("--lr-qat", type=float, default=1e-4)
    p.add_argument("--color-weight", type=float, default=3.0,
                   help="weight of the line-colour BCE loss term (raised from 1.5 "
                        "so colours stay well calibrated on curved lines)")
    p.add_argument("--ring-weight", type=float, default=4.0,
                   help="weight of the ring head offset/radius MSE loss")
    p.add_argument("--init-from", default="auto",
                   help="warm-start weights from an exported vision_36x24_spec.npz; "
                        "'auto' uses models/vision/vision_36x24_stage1_spec.npz "
                        "when present, 'none' trains from scratch")
    p.add_argument("--eval-samples", type=int, default=360)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
