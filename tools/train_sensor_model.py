#!/usr/bin/env python3
"""Trains sensor_affect (14 -> 16 -> 12 -> 5) with quantization-aware training.

Pipeline:
  1. Generate synthetic data from the teacher rules (sensor_teacher.py).
  2. Train a float MLP (MSE to teacher).
  3. Calibrate activation grids and symmetric per-channel weight scales.
  4. QAT fine-tune with straight-through fake quantization of inputs, weights,
     biases and activations (grids/scales are fixed at this point).
  5. Quantize to int8/int32, build a ModelSpec, evaluate the bit-exact compiled
     simulator, and write:
       <out>/sensor_affect_spec.npz  - quantized spec (numpy only)
       <out>/sensor_affect.c/.h      - generated C model
       <out>/metrics.json            - accuracy vs teacher + metadata

Requires PyTorch. The generated artifacts are the source of truth for tests and
the simulator; re-running training regenerates them (use --seed for determinism
on a given device).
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
    ActivationLayer,
    AffineQuant,
    DenseLayer,
    ModelSpec,
    compile_model,
    dequantize,
    quantize,
    write_c_model,
)
from nya.model_io import save_model_spec  # noqa: E402
from nya.quant import round_half_away  # noqa: E402
from nya.sensor_teacher import (  # noqa: E402
    SENSOR_INPUT_SCALE,
    SENSOR_INPUT_COUNT,
    SENSOR_OUTPUT_COUNT,
    SENSOR_OUTPUTS,
    SENSOR_SLOT_COUNT,
    pack_inputs,
    teacher,
)

DIMS = (SENSOR_INPUT_COUNT, 24, 16, SENSOR_OUTPUT_COUNT)

# Hidden pre-activations are kept within a bounded range during float training
# so that 8-bit per-tensor hidden grids stay fine. The final layer is linear
# followed by the u8 output grid saturation [0, 1] (clamp), which matches the
# piecewise-linear teacher targets exactly at the extremes 0 and 1.
HIDDEN_MAX_CAP = 8.0


def _make_split(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    values = rng.uniform(0.0, 1.0, size=(n, SENSOR_SLOT_COUNT))
    # Realistic-ish binary signals: upside_down ~30%, freefall ~15%.
    values[:, 3] = (rng.uniform(size=n) < 0.30).astype(np.float64)
    values[:, 6] = (rng.uniform(size=n) < 0.15).astype(np.float64)
    # Grid/corner samples so extreme combinations (e.g. freezing + empty
    # battery) are covered well, not just the center of the distribution.
    n_grid = min(1024, max(16, n // 10))
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    for col in (0, 1, 2, 4, 5):
        values[:n_grid, col] = rng.choice(levels, size=n_grid)
    values[:n_grid, 3] = (rng.uniform(size=n_grid) < 0.5).astype(np.float64)
    values[:n_grid, 6] = (rng.uniform(size=n_grid) < 0.5).astype(np.float64)
    masks = rng.uniform(size=(n, SENSOR_SLOT_COUNT)) >= 0.20
    # Cover every sensor-availability pattern explicitly (all 2^7 masks, each
    # repeated several times), so combinations like "only battery missing" or
    # "everything missing" are not left to chance in random sampling.
    if n >= 2048:
        patterns = ((np.arange(128)[:, None] >> np.arange(SENSOR_SLOT_COUNT)) & 1).astype(bool)
        rows = min(n // 8, 128 * 6)
        reps = (rows + 127) // 128
        reps = max(1, reps)
        pattern_rows = np.repeat(patterns, reps, axis=0)[:rows]
        masks[:rows, :] = pattern_rows
        values[:rows, :] = rng.uniform(0.0, 1.0, size=(rows, SENSOR_SLOT_COUNT))
        values[:rows, 3] = (rng.uniform(size=rows) < 0.5).astype(np.float64)
        values[:rows, 6] = (rng.uniform(size=rows) < 0.5).astype(np.float64)
    # Deterministic edge cases: all sensors present, no sensors at all.
    masks[0, :] = True
    masks[1, :] = False
    values[1, :] = 0.0
    x = pack_inputs(values, masks, zero_missing=True)
    y = teacher(values, masks)
    return x.astype(np.float32), y.astype(np.float32)


def _round_half_away_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, np.floor(x + 0.5), -np.floor(-x + 0.5)).astype(np.int64)


def train(args) -> dict:
    import torch

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rng_train = np.random.default_rng(args.seed)
    rng_val = np.random.default_rng(args.seed + 1)
    x_train, y_train = _make_split(rng_train, args.train_samples)
    x_val, y_val = _make_split(rng_val, args.val_samples)

    x_tr = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_train, dtype=torch.float32, device=device)
    x_va = torch.tensor(x_val, dtype=torch.float32, device=device)
    y_va = torch.tensor(y_val, dtype=torch.float32, device=device)

    gen = torch.Generator(device="cpu").manual_seed(args.seed + 2)
    W = []
    B = []
    for l in range(3):
        fan_in = DIMS[l]
        w = torch.randn(DIMS[l + 1], fan_in, generator=gen, dtype=torch.float32)
        w = w * math.sqrt(2.0 / fan_in) if l < 2 else w * 0.5
        W.append(torch.nn.Parameter(w.to(device)))
        B.append(torch.nn.Parameter(torch.zeros(DIMS[l + 1], dtype=torch.float32, device=device)))

    PENALTY_LIMIT = 4.5

    def forward_float_parts(x):
        a = x
        zs = []
        for l in range(2):
            z = a @ W[l].t() + B[l]
            zs.append(z)
            a = torch.relu(z)
        z = a @ W[2].t() + B[2]
        y = torch.clamp(z, 0.0, 1.0)
        # Straight-through clamp: forward is clamped to [0, 1], gradient flows
        # to z even outside the range (otherwise wrong-sign saturated units
        # would get zero gradient and never recover).
        return z + (y - z).detach(), zs

    def forward_float(x):
        return forward_float_parts(x)[0]

    def mse(pred, target):
        return torch.mean((pred - target) ** 2)

    # ---- 1. float training -------------------------------------------------
    # Penalty on large pre-activations keeps the 8-bit activation grids fine
    # and makes the network saturate via sigmoid instead of huge logits.
    opt = torch.optim.Adam([*W, *B], lr=args.lr_float)
    best_val = float("inf")
    best_state = None
    t0 = time.time()
    for epoch in range(args.epochs_float):
        opt.zero_grad()
        pred, zs = forward_float_parts(x_tr)
        loss = mse(pred, y_tr)
        if args.penalty > 0.0:
            pen = torch.mean(torch.relu(zs[0] - PENALTY_LIMIT) ** 2) + torch.mean(
                torch.relu(zs[1] - PENALTY_LIMIT) ** 2
            )
            loss = loss + args.penalty * pen
        loss.backward()
        opt.step()
        if (epoch + 1) % 20 == 0 or epoch == args.epochs_float - 1:
            with torch.no_grad():
                v = float(mse(forward_float(x_va), y_va).item())
            if v < best_val:
                best_val = v
                best_state = [p.detach().clone() for p in (*W, *B)]
    for p, s in zip((*W, *B), best_state):
        p.data.copy_(s)
    float_best_val = best_val
    print(f"float model: best val MSE = {float_best_val:.6f} ({time.time() - t0:.1f}s)")

    # ---- 2. calibration of scales/grids -----------------------------------
    with torch.no_grad():
        a = x_tr[: min(10000, x_tr.shape[0])]
        preacts = []
        for l in range(2):
            z = a @ W[l].t() + B[l]
            preacts.append(z.cpu().numpy().astype(np.float64))
            a = torch.relu(z)

    hidden_scales: list[float] = []
    for l in range(2):
        pos_max = float(preacts[l].max())
        span = min(max(pos_max * 1.10, 1e-2), HIDDEN_MAX_CAP)
        scale = span / 255.0
        hidden_scales.append(float(scale))

    w_scales: list[np.ndarray] = []
    for l in range(3):
        w_cpu = W[l].detach().cpu().numpy().astype(np.float64)
        s = np.abs(w_cpu).max(axis=1) / 127.0
        s = np.maximum(s, 1e-6).astype(np.float64)
        w_scales.append(s)

    in_scales = [SENSOR_INPUT_SCALE, hidden_scales[0], hidden_scales[1]]
    b_scales = [
        np.asarray(w_scales[l], dtype=np.float64) * float(in_scales[l]) for l in range(3)
    ]

    hidden_scale_t = [
        torch.tensor(s, dtype=torch.float32, device=device) for s in hidden_scales
    ]
    out_scale_t = torch.tensor(1.0 / 255.0, dtype=torch.float32, device=device)
    input_scale_t = torch.tensor(SENSOR_INPUT_SCALE, dtype=torch.float32, device=device)
    w_scales_t = [
        torch.tensor(s, dtype=torch.float32, device=device).view(-1, 1) for s in w_scales
    ]
    b_scales_t = [
        torch.tensor(s, dtype=torch.float32, device=device) for s in b_scales
    ]

    # ---- 3. QAT helpers and fine-tuning -----------------------------------
    def fake_quant(x, scale, zp, lo, hi):
        dq = (torch.clamp(torch.round(x / scale + zp), lo, hi) - zp) * scale
        return x + (dq - x).detach()

    def fake_quant_sym(w, scale_col):
        dq = torch.clamp(torch.round(w / scale_col), -127.0, 127.0) * scale_col
        return w + (dq - w).detach()

    def fake_quant_bias(b, scale):
        dq = torch.round(b / scale) * scale
        return b + (dq - b).detach()

    def forward_qat(x):
        a = fake_quant(x, input_scale_t, 0.0, 0.0, 255.0)
        for l in range(2):
            wq = fake_quant_sym(W[l], w_scales_t[l])
            bq = fake_quant_bias(B[l], b_scales_t[l])
            z = a @ wq.t() + bq
            a = fake_quant(z, hidden_scale_t[l], 0.0, 0.0, 255.0)
        wq = fake_quant_sym(W[2], w_scales_t[2])
        bq = fake_quant_bias(B[2], b_scales_t[2])
        z = a @ wq.t() + bq
        return fake_quant(z, out_scale_t, 0.0, 0.0, 255.0)

    opt = torch.optim.Adam([*W, *B], lr=args.lr_qat)
    with torch.no_grad():
        best_val = float(mse(forward_qat(x_va), y_va).item())
        best_state = [p.detach().clone() for p in (*W, *B)]
        print(f"QAT start val MSE = {best_val:.6f}")
    t0 = time.time()
    for epoch in range(args.epochs_qat):
        opt.zero_grad()
        loss = mse(forward_qat(x_tr), y_tr)
        loss.backward()
        opt.step()
        if (epoch + 1) % 5 == 0 or epoch == args.epochs_qat - 1:
            with torch.no_grad():
                v = float(mse(forward_qat(x_va), y_va).item())
            if v < best_val:
                best_val = v
                best_state = [p.detach().clone() for p in (*W, *B)]
    for p, s in zip((*W, *B), best_state):
        p.data.copy_(s)
    print(f"QAT: best val MSE = {best_val:.6f} ({time.time() - t0:.1f}s)")

    # ---- 4. quantize weights/bias and build ModelSpec ---------------------
    W_np = [W[l].detach().cpu().numpy().astype(np.float64) for l in range(3)]
    B_np = [B[l].detach().cpu().numpy().astype(np.float64) for l in range(3)]

    w_q_list: list[np.ndarray] = []
    b_q_list: list[np.ndarray] = []
    for l in range(3):
        wq = _round_half_away_np(W_np[l] / w_scales[l][:, None])
        wq = np.clip(wq, -127, 127).astype(np.int8)
        bq = _round_half_away_np(B_np[l] / b_scales[l])
        if bq.min() < -(2**31) or bq.max() > 2**31 - 1:
            raise RuntimeError(f"layer {l}: bias does not fit int32")
        w_q_list.append(wq)
        b_q_list.append(bq.astype(np.int32))

    in_q = AffineQuant("u8", SENSOR_INPUT_SCALE, 0)
    q_h0 = AffineQuant("u8", hidden_scales[0], 0)
    q_h1 = AffineQuant("u8", hidden_scales[1], 0)
    q_out = AffineQuant("u8", 1.0 / 255.0, 0)

    layers = [
        DenseLayer(w_q_list[0], w_scales[0], q_h0, bias=b_q_list[0]),
        ActivationLayer("relu", q_h0),
        DenseLayer(w_q_list[1], w_scales[1], q_h1, bias=b_q_list[1]),
        ActivationLayer("relu", q_h1),
        DenseLayer(w_q_list[2], w_scales[2], q_out, bias=b_q_list[2]),
    ]
    spec = ModelSpec("sensor_affect", in_q, layers)
    compiled = compile_model(spec)

    # ---- 5. evaluate the bit-exact quantized model -------------------------
    eval_x = x_val[: min(4000, x_val.shape[0])]
    eval_y = y_val[: eval_x.shape[0]]
    x_q = quantize(eval_x, spec.input_q)
    pred = np.stack(
        [dequantize(compiled.simulate(row), compiled.output_q) for row in x_q]
    ).astype(np.float64)
    err = np.abs(pred - eval_y)
    mae = {name: float(err[:, i].mean()) for i, name in enumerate(SENSOR_OUTPUTS)}
    max_abs = {name: float(err[:, i].max()) for i, name in enumerate(SENSOR_OUTPUTS)}
    rmse = {
        name: float(np.sqrt(((pred[:, i] - eval_y[:, i]) ** 2).mean()))
        for i, name in enumerate(SENSOR_OUTPUTS)
    }
    print("quantized vs teacher:")
    for name in SENSOR_OUTPUTS:
        print(f"  {name:10s} MAE={mae[name]:.4f} max={max_abs[name]:.4f}")
    print(f"model: macs={compiled.macs} arena_bytes={compiled.arena_bytes}")

    metrics = {
        "model": "sensor_affect",
        "format": compiled.name,
        "architecture": list(DIMS),
        "samples": {"train": int(args.train_samples), "val": int(args.val_samples)},
        "seed": int(args.seed),
        "device": str(device),
        "float_val_mse": float_best_val,
        "qat_val_mse": best_val,
        "quantized_vs_teacher": {
            "mae": mae,
            "rmse": rmse,
            "max_abs": max_abs,
            "overall_mae": float(err.mean()),
            "overall_max_abs": float(err.max()),
        },
        "scales": {
            "input": SENSOR_INPUT_SCALE,
            "hidden_u8": hidden_scales,
            "output_u8": 1.0 / 255.0,
        },
        "macs": int(compiled.macs),
        "arena_bytes": int(compiled.arena_bytes),
    }

    # ---- 6. write artifacts ------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model_spec(spec, out_dir / "sensor_affect_spec.npz")
    write_c_model(compiled, out_dir)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out_dir / 'sensor_affect_spec.npz'}")
    print(f"wrote {out_dir / 'sensor_affect.c'}")
    print(f"wrote {out_dir / 'sensor_affect.h'}")
    print(f"wrote {out_dir / 'metrics.json'}")
    return metrics


def parse_args(argv=None):
    default_out = TOOLS_DIR.parent / "models" / "sensor"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(default_out))
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0 ...")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--train-samples", type=int, default=12000)
    parser.add_argument("--val-samples", type=int, default=4000)
    parser.add_argument("--epochs-float", type=int, default=4000)
    parser.add_argument("--epochs-qat", type=int, default=200)
    parser.add_argument("--lr-float", type=float, default=1e-2)
    parser.add_argument("--lr-qat", type=float, default=1e-3)
    parser.add_argument("--penalty", type=float, default=1e-2)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
