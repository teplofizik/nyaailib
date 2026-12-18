"""C code generator for compiled psyche graphs.

Emits <name>.h and <name>.c with block/trait/preset tables and the exported
nya_psyche_<name> descriptor. State itself is owned by the caller: the header
provides STATE_COUNT / CHANNEL_COUNT macros and channel/trait id macros.
"""

from __future__ import annotations

import re
from pathlib import Path

from .errors import ModelError
from .export_c import c_float_literal
from .psyche import (
    CompiledBlock,
    CompiledPsyche,
    MAX_BLOCK_INPUTS,
    MAX_BLOCK_OUTPUTS,
    MAX_CURVE_POINTS,
    channel_macro,
)

BLOCK_C = {
    "linear": "NYA_BLOCK_LINEAR",
    "clamp": "NYA_BLOCK_CLAMP",
    "abs": "NYA_BLOCK_ABS",
    "min": "NYA_BLOCK_MIN",
    "max": "NYA_BLOCK_MAX",
    "product": "NYA_BLOCK_PRODUCT",
    "curve": "NYA_BLOCK_CURVE",
    "threshold": "NYA_BLOCK_THRESHOLD",
    "leaky": "NYA_BLOCK_LEAKY",
    "derivative": "NYA_BLOCK_DERIVATIVE",
    "habituation": "NYA_BLOCK_HABITUATION",
    "nn": "NYA_BLOCK_NN",
    "custom": "NYA_BLOCK_CUSTOM",
}

_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _f(x: float) -> str:
    return c_float_literal(float(x))


def _ch_u16(cid: int) -> str:
    if not (0 <= int(cid) <= 0xFFFF):
        raise ModelError(f"channel id out of range: {cid}")
    return f"{int(cid)}u"


def _initializer_list(cid: tuple[int, ...]) -> str:
    return "{ " + ", ".join(_ch_u16(c) for c in cid) + " }"


def _block_init(block: CompiledBlock) -> str:
    if block.type not in BLOCK_C:
        raise ModelError(f"unknown block type {block.type!r}")
    fields: list[str] = [f".type = {BLOCK_C[block.type]}"]
    fields.append(f".input_count = {len(block.inputs)}u")
    if block.inputs:
        fields.append(f".inputs = {_initializer_list(block.inputs)}")
    fields.append(f".output_count = {len(block.outputs)}u")
    fields.append(f".outputs = {_initializer_list(block.outputs)}")

    if block.type == "linear":
        if block.weights is not None and len(block.weights) > 0:
            fields.append(
                ".weights = { " + ", ".join(_f(v) for v in block.weights) + " }"
            )
        fields.append(f".p0 = {_f(block.p0)}")
    elif block.type == "clamp":
        fields.append(f".p0 = {_f(block.p0)}")
        fields.append(f".p1 = {_f(block.p1)}")
    elif block.type in ("min", "max", "product", "abs"):
        pass
    elif block.type == "curve":
        pts = block.curve
        if pts is None or pts.ndim != 2 or pts.shape[1] != 2 or not (2 <= pts.shape[0] <= MAX_CURVE_POINTS):
            raise ModelError("curve block has invalid points")
        fields.append(f".curve_points = {int(pts.shape[0])}u")
        fields.append(".curve_x = { " + ", ".join(_f(v) for v in pts[:, 0]) + " }")
        fields.append(".curve_y = { " + ", ".join(_f(v) for v in pts[:, 1]) + " }")
    elif block.type == "threshold":
        fields.append(f".p0 = {_f(block.p0)}")
        fields.append(f".p1 = {_f(block.p1)}")
    elif block.type == "leaky":
        fields.append(f".p0 = {_f(block.p0)}")
        fields.append(f".p1 = {_f(block.p1)}")
    elif block.type == "derivative":
        fields.append(f".p0 = {_f(block.p0)}")
    elif block.type == "habituation":
        fields.append(f".p0 = {_f(block.p0)}")
        fields.append(f".p1 = {_f(block.p1)}")
    elif block.type == "nn":
        if block.model is None or not _C_IDENT_RE.match(block.model.name):
            raise ModelError("nn block has no valid model")
        fields.append(f".model = &nya_model_{block.model.name}")
    elif block.type == "custom":
        if block.c_fn is None or not _C_IDENT_RE.match(block.c_fn):
            raise ModelError(
                "custom block requires c_fn (a valid C identifier) for C export"
            )
        fields.append(f".custom_fn = {block.c_fn}")

    if block.state_size > 0:
        fields.append(f".state_offset = {int(block.state_offset)}u")
        fields.append(f".state_size = {int(block.state_size)}u")
    return "    { " + ", ".join(fields) + " }"


def emit_c_psyche(psyche: CompiledPsyche) -> tuple[str, str]:
    """Returns (header_text, source_text)."""
    if not _C_IDENT_RE.match(psyche.name):
        raise ModelError("psyche name must be a valid C identifier")
    p = psyche.name
    up = p.upper()
    guard = f"NYA_PSYCHE_{up}_H"

    # ---- header -----------------------------------------------------------
    h: list[str] = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        '#include "nya/psyche.h"',
        "",
        f"extern const nya_psyche_t nya_psyche_{p};",
        "",
        f"#define NYA_PSYCHE_{up}_CHANNEL_COUNT {psyche.channel_count}u",
        f"#define NYA_PSYCHE_{up}_STATE_COUNT {psyche.state_size}u",
        f"#define NYA_PSYCHE_{up}_TRAIT_COUNT {len(psyche.traits)}u",
        f"#define NYA_PSYCHE_{up}_NN_ARENA_BYTES {psyche.nn_arena_bytes}u",
        f"#define NYA_PSYCHE_{up}_PRESET_COUNT {len(psyche.presets)}u",
        "",
        "/* channel ids */",
    ]
    seen_macros: dict[str, str] = {}
    for cid, name in enumerate(psyche.channels):
        macro = channel_macro(name)
        if macro in seen_macros:
            raise ModelError(f"channel macro collision: {seen_macros[macro]!r} and {name!r}")
        seen_macros[macro] = name
        h.append(f"#define NYA_PSYCHE_{up}_CH_{macro} {cid}u")
    h.append("")
    if psyche.traits:
        h.append("/* trait indices */")
        seen_traits: set[str] = set()
        for i, tr in enumerate(psyche.traits):
            tmacro = tr.name.upper()
            if tmacro in seen_traits:
                raise ModelError(f"trait name collision: {tr.name!r}")
            seen_traits.add(tmacro)
            h.append(f"#define NYA_PSYCHE_{up}_TRAIT_{tmacro} {i}u")
        h.append("")
    if psyche.presets:
        h.append("/* preset indices */")
        for i, pname in enumerate(psyche.presets):
            if not _C_IDENT_RE.match(pname):
                raise ModelError(f"preset name {pname!r} must be a valid C identifier")
            h.append(f"#define NYA_PSYCHE_{up}_PRESET_{pname.upper()} {i}u")
        h.append("")
        h.append(
            f"extern const nya_preset_t nya_psyche_{p}_presets"
            f"[NYA_PSYCHE_{up}_PRESET_COUNT];"
        )
        h.append("")
    h.append(f"#endif /* {guard} */")
    header = "\n".join(h) + "\n"

    # ---- source -----------------------------------------------------------
    includes: list[str] = [
        "#include <stdint.h>",
        "",
        '#include "nya/psyche.h"',
        f'#include "{p}.h"',
    ]
    model_headers: list[str] = []
    for block in psyche.blocks:
        if block.type == "nn" and block.model is not None:
            inc = f'#include "{block.model.name}.h"'
            if inc not in model_headers:
                model_headers.append(inc)
    if model_headers:
        includes.append("")
        includes.extend(model_headers)

    custom_prototypes: list[str] = []
    for block in psyche.blocks:
        if block.type == "custom" and block.c_fn is not None:
            proto = (
                f"extern void {block.c_fn}(const nya_block_t *block, const float *inputs, "
                "float *outputs, float *state, float dt);"
            )
            if proto not in custom_prototypes:
                custom_prototypes.append(proto)
    if custom_prototypes:
        includes.append("")
        includes.extend(custom_prototypes)

    s: list[str] = ["\n".join(includes), ""]

    # traits
    if psyche.traits:
        s.append(f"static const nya_trait_t {p}_traits[{len(psyche.traits)}] = {{")
        rows = []
        for tr in psyche.traits:
            rows.append(
                f'    {{ .name = "{tr.name}", .channel = {tr.channel}u, '
                f".default_value = {_f(tr.default)}, .min_value = {_f(tr.minimum)}, "
                f".max_value = {_f(tr.maximum)} }}"
            )
        s.append(",\n".join(rows))
        s.append("};")
        s.append("")

    # presets
    if psyche.presets:
        for pname, values in psyche.presets.items():
            arr = ", ".join(_f(float(v)) for v in values)
            s.append(
                f"static const float {p}_preset_{pname}[{len(psyche.traits)}] = {{ {arr} }};"
            )
        s.append(
            f"const nya_preset_t nya_psyche_{p}_presets"
            f"[NYA_PSYCHE_{up}_PRESET_COUNT] = {{"
        )
        rows = []
        for pname in psyche.presets:
            rows.append(f'    {{ .name = "{pname}", .values = {p}_preset_{pname} }}')
        s.append(",\n".join(rows))
        s.append("};")
        s.append("")

    # blocks
    s.append(f"static const nya_block_t {p}_blocks[{len(psyche.blocks)}] = {{")
    rows = [_block_init(block) for block in psyche.blocks]
    s.append(",\n".join(rows))
    s.append("};")
    s.append("")

    # descriptor
    traits_ref = f"{p}_traits" if psyche.traits else "NULL"
    s.append(
        f"const nya_psyche_t nya_psyche_{p} = {{\n"
        f'    .name = "{p}",\n'
        f"    .version = NYA_PSYCHE_VERSION,\n"
        f"    .channel_count = {psyche.channel_count}u,\n"
        f"    .trait_count = {len(psyche.traits)}u,\n"
        f"    .traits = {traits_ref},\n"
        f"    .block_count = {len(psyche.blocks)}u,\n"
        f"    .blocks = {p}_blocks,\n"
        f"    .state_size = {psyche.state_size}u,\n"
        f"    .nn_arena_bytes = {psyche.nn_arena_bytes}u,\n"
        f"}};"
    )
    source = "\n".join(s) + "\n"
    return header, source


def write_c_psyche(psyche: CompiledPsyche, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    header, source = emit_c_psyche(psyche)
    header_path = out / f"{psyche.name}.h"
    source_path = out / f"{psyche.name}.c"
    header_path.write_text(header, encoding="utf-8", newline="\n")
    source_path.write_text(source, encoding="utf-8", newline="\n")
    return header_path, source_path
