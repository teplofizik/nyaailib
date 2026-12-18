"""NyaPsyche: builder, compiler, presets and f32 simulator.

A psyche graph is a sequence of blocks over named f32 channels:
  - external input channels (declared first; filled by the application),
  - trait channels ("trait.<name>"; character sliders, default from trait spec),
  - output channels created by blocks (each block writes a new channel).

Blocks are evaluated in the order they were added, so an input must already
exist when a block is added. Stateful blocks keep their state in a flat float
array; state layout is assigned at compile time. The C engine
(src/psyche/psyche.c) has the same semantics as the simulator here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

import numpy as np

from .compiler import CompiledModel
from .errors import ModelError, NyaError
from .quant import dequantize, dtype_range, quantize_float32

ARENA_ALIGNMENT = 16
MAX_BLOCK_INPUTS = 8
MAX_BLOCK_OUTPUTS = 8
MAX_CURVE_POINTS = 8
MAX_NN_IO = 32
PSYCHE_VERSION = 1

BLOCK_TYPES = (
    "linear",
    "clamp",
    "abs",
    "min",
    "max",
    "product",
    "curve",
    "threshold",
    "leaky",
    "derivative",
    "habituation",
    "nn",
    "custom",
)

_SIMPLE_SINGLE_INPUT = ("clamp", "abs", "curve", "threshold", "leaky", "derivative", "habituation")
_MULTI_INPUT = ("min", "max", "product", "custom")

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _finite_float(value, what: str) -> float:
    if not _is_number(value):
        raise ModelError(f"{what} must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ModelError(f"{what} must be finite")
    return v


def _positive_float(value, what: str) -> float:
    v = _finite_float(value, what)
    if not (v > 0.0):
        raise ModelError(f"{what} must be > 0")
    return v


def channel_macro(name: str) -> str:
    return name.upper().replace(".", "_")


@dataclass(frozen=True)
class Trait:
    name: str
    channel: int
    channel_name: str
    default: float
    minimum: float = 0.0
    maximum: float = 1.0


@dataclass
class CompiledBlock:
    type: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    weights: np.ndarray | None = None
    p0: float = 0.0
    p1: float = 0.0
    curve: np.ndarray | None = None  # shape (n, 2): x, y
    state_offset: int = 0
    state_size: int = 0
    model: CompiledModel | None = None
    c_fn: str | None = None
    sim_fn: Callable | None = None


class PsycheBuilder:
    """Sequential builder of a psyche graph."""

    def __init__(
        self,
        name: str,
        inputs: Sequence[str] = (),
        traits: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(name, str) or not _IDENT_RE.match(name):
            raise ModelError("psyche name must be a valid C identifier")
        self.name = name
        self._channels: list[str] = []
        self._channel_ids: dict[str, int] = {}
        self._inputs: list[str] = []
        self._traits: list[Trait] = []
        self._blocks: list[CompiledBlock] = []

        for ch in inputs:
            self._declare_channel(ch, "input")
            self._inputs.append(ch)
        if len(self._inputs) != len(set(self._inputs)):
            raise ModelError("duplicate input channel")

        if traits:
            for tname, default in traits.items():
                if not isinstance(tname, str) or not _IDENT_RE.match(tname):
                    raise ModelError(f"invalid trait name {tname!r}")
                if not _is_number(default) or not (0.0 <= float(default) <= 1.0):
                    raise ModelError(f"trait {tname!r}: default value must be in [0, 1]")
                channel_name = f"trait.{tname}"
                channel = self._declare_channel(channel_name, "trait")
                self._traits.append(
                    Trait(
                        name=tname,
                        channel=channel,
                        channel_name=channel_name,
                        default=float(default),
                    )
                )

        self._macro_channels: dict[str, str] = {}
        for ch in self._channels:
            macro = channel_macro(ch)
            if macro in self._macro_channels:
                raise ModelError(
                    f"channel names {self._macro_channels[macro]!r} and {ch!r} "
                    "collide in generated macro names"
                )
            self._macro_channels[macro] = ch

    # -- channel bookkeeping ------------------------------------------------
    def _declare_channel(self, name: str, role: str) -> int:
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ModelError(f"invalid {role} channel name {name!r}")
        if name in self._channel_ids:
            raise ModelError(f"channel {name!r} already exists")
        cid = len(self._channels)
        self._channels.append(name)
        self._channel_ids[name] = cid
        return cid

    def _resolve_inputs(
        self, inputs: Sequence[str], *, allow_zero: bool = False
    ) -> tuple[int, ...]:
        if isinstance(inputs, str):
            raise ModelError("inputs must be a sequence of channel names, not a single string")
        names = list(inputs)
        if not names and not allow_zero:
            raise ModelError("block requires at least one input")
        if len(names) > MAX_BLOCK_INPUTS:
            raise ModelError(f"too many inputs: {len(names)} > {MAX_BLOCK_INPUTS}")
        ids = []
        for name in names:
            if name not in self._channel_ids:
                raise ModelError(f"unknown input channel {name!r}")
            ids.append(self._channel_ids[name])
        return tuple(ids)

    def _add_output(self, output: str) -> int:
        if not isinstance(output, str):
            raise ModelError("output channel name must be a string")
        return self._declare_channel(output, "output")

    def _append(self, block: CompiledBlock) -> None:
        self._blocks.append(block)

    # -- helper accessors ---------------------------------------------------
    @property
    def channel_count(self) -> int:
        return len(self._channels)

    # -- block methods ------------------------------------------------------
    def linear(
        self,
        output: str,
        inputs: Sequence[str] = (),
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
    ) -> str:
        ids = self._resolve_inputs(inputs, allow_zero=True)
        n = len(ids)
        if weights is None:
            w = [1.0] * n
        else:
            w = [_finite_float(v, "linear weight") for v in weights]
            if len(w) != n:
                raise ModelError(f"linear: expected {n} weights, got {len(w)}")
        b = _finite_float(bias, "linear bias")
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="linear",
                inputs=ids,
                outputs=(out,),
                weights=np.asarray(w, dtype=np.float64),
                p0=b,
            )
        )
        return output

    def const(self, output: str, value: float) -> str:
        return self.linear(output, (), [], value)

    def clamp(self, output: str, input: str, lo: float = 0.0, hi: float = 1.0) -> str:
        ids = self._resolve_inputs([input])
        lo_f = _finite_float(lo, "clamp lo")
        hi_f = _finite_float(hi, "clamp hi")
        if lo_f > hi_f:
            raise ModelError("clamp: lo must be <= hi")
        out = self._add_output(output)
        self._append(
            CompiledBlock(type="clamp", inputs=ids, outputs=(out,), p0=lo_f, p1=hi_f)
        )
        return output

    def clamp01(self, output: str, input: str) -> str:
        return self.clamp(output, input, 0.0, 1.0)

    def abs(self, output: str, input: str) -> str:
        ids = self._resolve_inputs([input])
        out = self._add_output(output)
        self._append(CompiledBlock(type="abs", inputs=ids, outputs=(out,)))
        return output

    def min(self, output: str, inputs: Sequence[str]) -> str:
        ids = self._resolve_inputs(inputs)
        out = self._add_output(output)
        self._append(CompiledBlock(type="min", inputs=ids, outputs=(out,)))
        return output

    def max(self, output: str, inputs: Sequence[str]) -> str:
        ids = self._resolve_inputs(inputs)
        out = self._add_output(output)
        self._append(CompiledBlock(type="max", inputs=ids, outputs=(out,)))
        return output

    def product(self, output: str, inputs: Sequence[str]) -> str:
        ids = self._resolve_inputs(inputs)
        out = self._add_output(output)
        self._append(CompiledBlock(type="product", inputs=ids, outputs=(out,)))
        return output

    def curve(self, output: str, input: str, points: Sequence[Sequence[float]]) -> str:
        ids = self._resolve_inputs([input])
        pts = []
        for pt in points:
            if len(pt) != 2:
                raise ModelError("curve points must be (x, y) pairs")
            pts.append((_finite_float(pt[0], "curve x"), _finite_float(pt[1], "curve y")))
        if not (2 <= len(pts) <= MAX_CURVE_POINTS):
            raise ModelError(f"curve needs 2..{MAX_CURVE_POINTS} points, got {len(pts)}")
        xs = [p[0] for p in pts]
        if any(xs[i + 1] <= xs[i] for i in range(len(xs) - 1)):
            raise ModelError("curve x values must be strictly increasing")
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="curve",
                inputs=ids,
                outputs=(out,),
                curve=np.asarray(pts, dtype=np.float64),
            )
        )
        return output

    def threshold(self, output: str, input: str, center: float, width: float) -> str:
        ids = self._resolve_inputs([input])
        c = _finite_float(center, "threshold center")
        w = _positive_float(width, "threshold width")
        out = self._add_output(output)
        self._append(
            CompiledBlock(type="threshold", inputs=ids, outputs=(out,), p0=c, p1=w)
        )
        return output

    def leaky(
        self, output: str, input: str, tau_rise: float, tau_fall: float | None = None
    ) -> str:
        ids = self._resolve_inputs([input])
        tr = _positive_float(tau_rise, "leaky tau_rise")
        tf = _positive_float(tau_rise if tau_fall is None else tau_fall, "leaky tau_fall")
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="leaky",
                inputs=ids,
                outputs=(out,),
                p0=tr,
                p1=tf,
                state_size=1,
            )
        )
        return output

    def derivative(self, output: str, input: str, tau: float) -> str:
        ids = self._resolve_inputs([input])
        t = _positive_float(tau, "derivative tau")
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="derivative",
                inputs=ids,
                outputs=(out,),
                p0=t,
                state_size=2,
            )
        )
        return output

    def habituation(
        self, output: str, input: str, tau_adapt: float, tau_recover: float
    ) -> str:
        ids = self._resolve_inputs([input])
        ta = _positive_float(tau_adapt, "habituation tau_adapt")
        tr = _positive_float(tau_recover, "habituation tau_recover")
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="habituation",
                inputs=ids,
                outputs=(out,),
                p0=ta,
                p1=tr,
                state_size=1,
            )
        )
        return output

    def reduce_max(self, output: str, inputs: Sequence[str]) -> str:
        """max() over any number of inputs, inserting chunk blocks if needed."""
        names = list(inputs)
        if not names:
            raise ModelError("reduce_max requires inputs")
        level = 0
        while len(names) > MAX_BLOCK_INPUTS:
            nxt: list[str] = []
            for i in range(0, len(names), MAX_BLOCK_INPUTS):
                chunk = names[i : i + MAX_BLOCK_INPUTS]
                if len(chunk) == 1:
                    nxt.append(chunk[0])
                else:
                    part = f"{output}.p{level}_{i}"
                    self.max(part, chunk)
                    nxt.append(part)
            names = nxt
            level += 1
        return self.max(output, names)

    def nn(self, outputs: Sequence[str], model: CompiledModel, inputs: Sequence[str]) -> list[str]:
        if not isinstance(model, CompiledModel):
            raise ModelError("nn block requires a CompiledModel")
        ins = list(inputs)
        outs = list(outputs)
        if len(ins) != model.input_count:
            raise ModelError(
                f"nn block: model expects {model.input_count} inputs, got {len(ins)}"
            )
        if len(outs) != model.output_count:
            raise ModelError(
                f"nn block: model produces {model.output_count} outputs, got {len(outs)}"
            )
        if not (1 <= len(ins) <= MAX_NN_IO) or not (1 <= len(outs) <= MAX_NN_IO):
            raise ModelError(f"nn block supports 1..{MAX_NN_IO} inputs and outputs")
        in_ids = self._resolve_inputs(ins)
        out_ids = tuple(self._add_output(name) for name in outs)
        self._append(
            CompiledBlock(
                type="nn",
                inputs=in_ids,
                outputs=out_ids,
                model=model,
            )
        )
        return outs

    def custom(
        self,
        output: str,
        inputs: Sequence[str],
        *,
        fn: Callable | None = None,
        c_fn: str | None = None,
        state_size: int = 0,
    ) -> str:
        """Custom block: Python callback for simulation, C function for export.

        Python callback: fn(inputs, state, dt) -> float; state is a writable
        view into the block state slice (length state_size).
        C function: nya_custom_block_fn, referenced as c_fn in generated code.
        """
        if fn is not None and not callable(fn):
            raise ModelError("custom block: fn must be callable")
        if c_fn is not None and (not isinstance(c_fn, str) or not _IDENT_RE.match(c_fn)):
            raise ModelError("custom block: c_fn must be a valid C identifier")
        if isinstance(state_size, bool) or not isinstance(state_size, (int, np.integer)) or state_size < 0:
            raise ModelError("custom block: state_size must be a non-negative integer")
        ids = self._resolve_inputs(inputs)
        out = self._add_output(output)
        self._append(
            CompiledBlock(
                type="custom",
                inputs=ids,
                outputs=(out,),
                state_size=int(state_size),
                sim_fn=fn,
                c_fn=c_fn,
            )
        )
        return output


@dataclass
class CompiledPsyche:
    name: str
    inputs: tuple[str, ...]
    channels: tuple[str, ...]
    traits: tuple[Trait, ...]
    blocks: tuple[CompiledBlock, ...]
    state_size: int
    nn_arena_bytes: int
    presets: dict[str, np.ndarray] = field(default_factory=dict)
    _channel_ids: dict[str, int] = field(default_factory=dict, repr=False)

    # -- lookups ------------------------------------------------------------
    def channel_id(self, name: str) -> int:
        try:
            return self._channel_ids[name]
        except KeyError:
            raise ModelError(f"unknown channel {name!r}") from None

    @property
    def channel_count(self) -> int:
        return len(self.channels)

    @property
    def trait_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.traits)

    def trait_index(self, name: str) -> int:
        for i, t in enumerate(self.traits):
            if t.name == name:
                return i
        raise ModelError(f"unknown trait {name!r}")

    # -- channels / traits / presets ---------------------------------------
    def init_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        state = np.zeros(self.state_size, dtype=np.float32)
        channels = np.zeros(self.channel_count, dtype=np.float32)
        for t in self.traits:
            channels[t.channel] = np.float32(t.default)
        return state, channels

    def set_trait(self, channels: np.ndarray, trait: int | str, value: float) -> None:
        idx = self.trait_index(trait) if isinstance(trait, str) else int(trait)
        if not (0 <= idx < len(self.traits)):
            raise ModelError(f"trait index out of range: {idx}")
        tr = self.traits[idx]
        channels[tr.channel] = np.float32(min(max(float(value), tr.minimum), tr.maximum))

    def apply_preset(self, channels: np.ndarray, preset: str) -> None:
        if preset not in self.presets:
            raise ModelError(f"unknown preset {preset!r}")
        values = self.presets[preset]
        for i, tr in enumerate(self.traits):
            channels[tr.channel] = np.float32(
                min(max(float(values[i]), tr.minimum), tr.maximum)
            )

    # -- simulation ---------------------------------------------------------
    def _eval_block(self, block: CompiledBlock, x: list[float], st: np.ndarray, dt: float) -> list[float]:
        t = block.type
        if t == "linear":
            acc = float(block.p0)
            for i, xi in enumerate(x):
                acc += float(block.weights[i]) * xi
            return [acc]
        if t == "clamp":
            if block.p0 > block.p1:
                raise NyaError("malformed clamp block")
            return [min(max(x[0], block.p0), block.p1)]
        if t == "abs":
            return [x[0] if x[0] >= 0.0 else -x[0]]
        if t == "min":
            return [min(x)]
        if t == "max":
            return [max(x)]
        if t == "product":
            acc = 1.0
            for xi in x:
                acc *= xi
            return [acc]
        if t == "curve":
            return [float(np.interp(x[0], block.curve[:, 0], block.curve[:, 1]))]
        if t == "threshold":
            if not (block.p1 > 0.0):
                raise NyaError("malformed threshold block")
            return [min(max((x[0] - block.p0) / block.p1 + 0.5, 0.0), 1.0)]
        if t == "leaky":
            s = float(st[0])
            tau = block.p0 if x[0] > s else block.p1
            k = dt / (tau + dt)
            s = s + (x[0] - s) * k
            st[0] = np.float32(s)
            return [s]
        if t == "derivative":
            prev_x = float(st[0])
            prev_y = float(st[1])
            k = dt / (block.p0 + dt)
            y = prev_y + ((x[0] - prev_x) / dt - prev_y) * k
            st[0] = np.float32(x[0])
            st[1] = np.float32(y)
            return [y]
        if t == "habituation":
            h = float(st[0])
            tau = block.p0 if x[0] > h else block.p1
            k = dt / (tau + dt)
            h = h + (x[0] - h) * k
            st[0] = np.float32(h)
            v = x[0] - h
            return [v if v > 0.0 else 0.0]
        if t == "nn":
            model = block.model
            if model is None:
                raise NyaError("malformed nn block")
            q_in = quantize_float32(np.asarray(x, dtype=np.float32), model.input_q)
            q_out = model.simulate(q_in)
            return [float(v) for v in dequantize(q_out, model.output_q)]
        if t == "custom":
            if block.sim_fn is None:
                raise ModelError("custom block has no Python callback for simulation")
            out = block.sim_fn(list(x), st, dt)
            return [float(out)]
        raise NyaError(f"unknown block type {t!r}")

    def step(self, state: np.ndarray, channels: np.ndarray, dt: float) -> None:
        """Executes one tick in place. Mirrors nya_psyche_step()."""
        if not isinstance(state, np.ndarray) or state.shape != (self.state_size,):
            raise ModelError(f"state must be a numpy array of shape ({self.state_size},)")
        if not isinstance(channels, np.ndarray) or channels.shape != (self.channel_count,):
            raise ModelError(f"channels must be a numpy array of shape ({self.channel_count},)")
        if not _is_number(dt) or not math.isfinite(float(dt)) or not (float(dt) > 0.0):
            raise ModelError("dt must be finite and > 0")
        dt = float(dt)
        for block in self.blocks:
            x = [float(channels[i]) for i in block.inputs]
            st = state[block.state_offset : block.state_offset + block.state_size]
            y = self._eval_block(block, x, st, dt)
            for j, out_id in enumerate(block.outputs):
                channels[out_id] = np.float32(y[j])

    def simulate(
        self,
        inputs: Mapping[str, Sequence[float]] | np.ndarray,
        dt: float,
        *,
        preset: str | None = None,
        record: Sequence[str] | None = None,
        raw_channels: Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, np.ndarray]:
        """Runs a time series of external inputs through the graph.

        inputs: 2-D array [steps, input_count] in self.inputs order, or a dict
        channel name -> 1-D series (omitted input channels are zero).
        raw_channels: optional dict of output/intermediate channel names ->
        1-D series; used to inject values before each tick (e.g. already
        formatted perception channels for tests). Values are overwritten by
        block outputs during the tick.
        Returns recorded channel traces (post-tick values).
        """
        n_inputs = len(self.inputs)
        if isinstance(inputs, np.ndarray):
            mat = np.asarray(inputs, dtype=np.float32)
            if mat.ndim != 2 or mat.shape[1] != n_inputs:
                raise ModelError(f"inputs array must have shape [steps, {n_inputs}]")
            steps = int(mat.shape[0])
        elif isinstance(inputs, Mapping):
            cols: dict[int, np.ndarray] = {}
            steps = None
            for name, series in inputs.items():
                if name not in self.inputs:
                    raise ModelError(f"unknown input channel {name!r}")
                arr = np.asarray(series, dtype=np.float32)
                if arr.ndim != 1:
                    raise ModelError(f"input series {name!r} must be 1-D")
                if steps is None:
                    steps = int(arr.shape[0])
                elif int(arr.shape[0]) != steps:
                    raise ModelError("all input series must have the same length")
                cols[self.channel_id(name)] = arr
            if steps is None:
                raise ModelError("inputs mapping is empty")
            mat = np.zeros((steps, n_inputs), dtype=np.float32)
            input_ids = [self.channel_id(n) for n in self.inputs]
            id_to_col = {cid: col for cid, col in enumerate(input_ids)}
            for cid, arr in cols.items():
                mat[:, id_to_col[cid]] = arr
        else:
            raise ModelError("inputs must be an array or a mapping")

        if not _is_number(dt) or not math.isfinite(float(dt)) or not (float(dt) > 0.0):
            raise ModelError("dt must be finite and > 0")
        if steps <= 0:
            raise ModelError("simulation needs at least one step")

        record_names = list(self.channels) if record is None else list(record)
        record_ids: list[int] = [self.channel_id(n) for n in record_names]
        raw_series: dict[int, np.ndarray] = {}
        if raw_channels:
            for name, series in raw_channels.items():
                cid = self.channel_id(name)
                arr = np.asarray(series, dtype=np.float32)
                if arr.ndim != 1 or int(arr.shape[0]) != steps:
                    raise ModelError(f"raw channel {name!r} must be a 1-D series of length {steps}")
                raw_series[cid] = arr

        state, channels = self.init_arrays()
        if preset is not None:
            self.apply_preset(channels, preset)
        input_ids = [self.channel_id(n) for n in self.inputs]
        traces = {name: np.zeros(steps, dtype=np.float32) for name in record_names}
        for t in range(steps):
            for col, cid in enumerate(input_ids):
                channels[cid] = mat[t, col]
            for cid, arr in raw_series.items():
                channels[cid] = arr[t]
            self.step(state, channels, float(dt))
            for name, cid in zip(record_names, record_ids):
                traces[name][t] = channels[cid]
        return traces


def compile_psyche(
    builder: PsycheBuilder, presets: Mapping[str, Mapping[str, float]] | None = None
) -> CompiledPsyche:
    if not isinstance(builder, PsycheBuilder):
        raise ModelError("expected PsycheBuilder")
    trait_names = {t.name for t in builder._traits}

    preset_map: dict[str, np.ndarray] = {}
    for pname, pvals in (presets or {}).items():
        if not isinstance(pname, str) or not _IDENT_RE.match(pname):
            raise ModelError(f"preset name {pname!r} must be a valid C identifier")
        if not isinstance(pvals, Mapping):
            raise ModelError(f"preset {pname!r}: expected a mapping of trait values")
        if not builder._traits:
            raise ModelError(f"preset {pname!r}: psyche has no traits")
        for key in pvals:
            if key not in trait_names:
                raise ModelError(f"preset {pname!r}: unknown trait {key!r}")
        values = np.empty(len(builder._traits), dtype=np.float64)
        for i, tr in enumerate(builder._traits):
            v = pvals.get(tr.name, tr.default)
            if not _is_number(v) or not math.isfinite(float(v)) or not (0.0 <= float(v) <= 1.0):
                raise ModelError(f"preset {pname!r}: trait {tr.name!r} must be in [0, 1]")
            values[i] = float(v)
        preset_map[pname] = values

    # Assign state offsets.
    blocks: list[CompiledBlock] = []
    offset = 0
    for block in builder._blocks:
        blocks.append(replace(block, state_offset=offset, state_size=block.state_size))
        offset += block.state_size
    if offset > 0xFFFF:
        raise ModelError("psyche state is too large")

    nn_arena_bytes = 0
    for block in blocks:
        if block.type == "nn" and block.model is not None:
            nn_arena_bytes = max(nn_arena_bytes, block.model.arena_bytes)
    if nn_arena_bytes > 0xFFFFFFFF:
        raise ModelError("nn arena is too large")

    compiled = CompiledPsyche(
        name=builder.name,
        inputs=tuple(builder._inputs),
        channels=tuple(builder._channels),
        traits=tuple(builder._traits),
        blocks=tuple(blocks),
        state_size=offset,
        nn_arena_bytes=nn_arena_bytes,
        presets=preset_map,
        _channel_ids=dict(builder._channel_ids),
    )

    # Validate block channel references once more (catches hand-built builders).
    n = compiled.channel_count
    for bi, block in enumerate(compiled.blocks):
        if block.type not in BLOCK_TYPES:
            raise ModelError(f"block {bi}: unknown type {block.type!r}")
        if len(block.inputs) > MAX_BLOCK_INPUTS:
            raise ModelError(f"block {bi}: too many inputs")
        if not (1 <= len(block.outputs) <= MAX_BLOCK_OUTPUTS):
            raise ModelError(f"block {bi}: bad output count")
        if block.type != "nn" and len(block.outputs) != 1:
            raise ModelError(f"block {bi}: only nn blocks may have several outputs")
        for cid in block.inputs + block.outputs:
            if not (0 <= int(cid) < n):
                raise ModelError(f"block {bi}: channel id out of range")
    return compiled
