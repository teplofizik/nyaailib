"""C code generator for compiled models.

Emits <name>.h and <name>.c with static const weights, tensor descriptors,
node descriptors and the exported nya_model_<name> descriptor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .compiler import ARENA_ALIGNMENT, CompiledModel, CompiledNode
from .quant import DTYPES

ARENA_EXTERNAL = 0xFFFFFFFF
ARENA_ALIGNMENT_C = ARENA_ALIGNMENT

ACTIVATION_C = {
    "relu": "NYA_ACT_RELU",
    "relu6": "NYA_ACT_RELU6",
    "sigmoid": "NYA_ACT_SIGMOID",
    "tanh": "NYA_ACT_TANH",
}

PADDING_C = {
    "valid": "NYA_PADDING_VALID",
    "same": "NYA_PADDING_SAME",
}


def c_float_literal(value: float) -> str:
    """Round-tripping C float literal (float32)."""
    f = np.float32(value)
    if not np.isfinite(f):
        raise ValueError(f"non-finite float literal: {value!r}")
    s = format(float(f), ".9g")
    if "e" not in s and "E" not in s and "." not in s:
        s += ".0"
    return s + "f"


def _c_i32(value: int) -> str:
    v = int(value)
    if v == -(1 << 31):
        return "(-2147483647 - 1)"
    return str(v)


def _format_values(values: list, fmt, per_line: int = 16) -> str:
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(fmt(v) for v in values[i : i + per_line]) + ",")
    return "\n".join(lines)


def _c_array(ctype: str, name: str, values: list, fmt, per_line: int = 16) -> str:
    body = _format_values(values, fmt, per_line)
    return f"static const {ctype} {name}[{len(values)}] = {{\n{body}\n}};\n"


def emit_c_model(model: CompiledModel) -> tuple[str, str]:
    """Returns (header_text, source_text)."""
    p = model.name
    up = p.upper()
    guard = f"NYA_MODEL_{up}_H"

    # --- header -----------------------------------------------------------
    header = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n"
        "\n"
        '#include "nya/model.h"\n'
        "\n"
        f"extern const nya_model_t nya_model_{p};\n"
        "\n"
        f"#define NYA_MODEL_{up}_INPUT_COUNT {model.input_count}u\n"
        f"#define NYA_MODEL_{up}_OUTPUT_COUNT {model.output_count}u\n"
        f"#define NYA_MODEL_{up}_ARENA_BYTES {model.arena_bytes}u\n"
        f"#define NYA_MODEL_{up}_MACS {model.macs}u\n"
        "\n"
        f"#endif /* {guard} */\n"
    )

    # --- per-node arrays --------------------------------------------------
    sections: list[str] = []
    for ni, node in enumerate(model.nodes):
        if node.weights is not None:
            if node.weight_scales is None:
                raise ModelError(f"node {ni}: weights without scales")
            sections.append(
                _c_array(
                    "int8_t", f"{p}_n{ni}_weights", node.weights.ravel().tolist(), str, 16
                )
            )
            sections.append(
                _c_array(
                    "float",
                    f"{p}_n{ni}_wscales",
                    [float(v) for v in node.weight_scales],
                    c_float_literal,
                    6,
                )
            )
            if node.weight_zero_points is not None:
                sections.append(
                    _c_array(
                        "int32_t",
                        f"{p}_n{ni}_wzp",
                        node.weight_zero_points.tolist(),
                        _c_i32,
                        12,
                    )
                )
            if node.bias is not None:
                sections.append(
                    _c_array("int32_t", f"{p}_n{ni}_bias", node.bias.tolist(), _c_i32, 12)
                )
                bias_scales = (
                    np.float32(node.input_q.scale) * node.weight_scales.astype(np.float32)
                ).astype(np.float32)
                sections.append(
                    _c_array(
                        "float",
                        f"{p}_n{ni}_bscales",
                        [float(v) for v in bias_scales],
                        c_float_literal,
                        6,
                    )
                )
            sections.append(
                _c_array(
                    "int32_t", f"{p}_n{ni}_mult", node.multipliers.tolist(), _c_i32, 12
                )
            )
            sections.append(
                _c_array("int8_t", f"{p}_n{ni}_shift", node.shifts.tolist(), str, 16)
            )
        else:
            if node.lut is not None:
                ctype = "uint8_t" if node.output_q.dtype == "u8" else "int8_t"
                sections.append(
                    _c_array(ctype, f"{p}_n{ni}_lut", node.lut.tolist(), str, 16)
                )

    # --- tensor table -----------------------------------------------------
    node_by_weights = {
        node.weights_tensor: (ni, node)
        for ni, node in enumerate(model.nodes)
        if node.weights_tensor is not None
    }
    node_by_bias = {
        node.bias_tensor: (ni, node)
        for ni, node in enumerate(model.nodes)
        if node.bias_tensor is not None
    }

    tensor_lines: list[str] = []
    for t in model.tensors:
        dtype_c = DTYPES[t.dtype].c_name
        shape_c = ", ".join(f"{int(d)}u" for d in t.shape)
        channel_scales = "NULL"
        channel_zero_points = "NULL"
        if t.role == "weights":
            ni, node = node_by_weights[t.index]
            data_c = f"{p}_n{ni}_weights"
            offset_c = "0u"
            channel_scales = f"{p}_n{ni}_wscales"
            if node.weight_zero_points is not None:
                channel_zero_points = f"{p}_n{ni}_wzp"
        elif t.role == "bias":
            ni, _node = node_by_bias[t.index]
            data_c = f"{p}_n{ni}_bias"
            offset_c = "0u"
            channel_scales = f"{p}_n{ni}_bscales"
        else:
            data_c = "NULL"
            if t.role in ("input", "output"):
                offset_c = "NYA_ARENA_EXTERNAL"
            else:
                offset_c = f"{int(t.arena_offset)}u"

        quant_c = (
            f"{{ .scale = {c_float_literal(t.quant.scale)}, "
            f".zero_point = {_c_i32(t.quant.zero_point)} }}"
        )
        tensor_lines.append(
            f"    {{ .dtype = {dtype_c}, .rank = {int(t.rank)}u, "
            f".shape = {{ {shape_c} }}, .data = {data_c}, "
            f".arena_offset = {offset_c}, .quant = {quant_c}, "
            f".channel_scales = {channel_scales}, "
            f".channel_zero_points = {channel_zero_points} }}"
        )

    # --- node table -------------------------------------------------------
    node_lines: list[str] = []
    for ni, node in enumerate(model.nodes):
        io = f".input = {int(node.input_tensor)}u, .output = {int(node.output_tensor)}u"
        if node.kind == "dense":
            bias_c = (
                f"{int(node.bias_tensor)}u"
                if node.bias_tensor is not None
                else "NYA_TENSOR_NONE"
            )
            node_lines.append(
                f"    {{ .type = NYA_OP_DENSE, {io}, "
                f".weights = {int(node.weights_tensor)}u, .bias = {bias_c}, "
                f".requant_multipliers = {p}_n{ni}_mult, "
                f".requant_shifts = {p}_n{ni}_shift, "
                f".activation = NYA_ACT_NONE, .lut = NULL, "
                f".clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE }}"
            )
        elif node.kind == "activation":
            lut_c = f"{p}_n{ni}_lut" if node.lut is not None else "NULL"
            node_lines.append(
                f"    {{ .type = NYA_OP_ACTIVATION, {io}, "
                f".weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, "
                f".requant_multipliers = NULL, .requant_shifts = NULL, "
                f".activation = {ACTIVATION_C[node.activation]}, .lut = {lut_c}, "
                f".clamp_min = {_c_i32(node.clamp_min)}, "
                f".clamp_max = {_c_i32(node.clamp_max)}, "
                f".input2 = NYA_TENSOR_NONE }}"
            )
        elif node.kind in ("conv2d", "depthwise_conv2d"):
            op_c = "NYA_OP_CONV2D" if node.kind == "conv2d" else "NYA_OP_DEPTHWISE_CONV2D"
            if node.kernel is None or node.stride is None or node.padding not in PADDING_C:
                raise ModelError(f"node {ni}: incomplete conv parameters")
            if node.weights_tensor is None:
                raise ModelError(f"node {ni}: conv without weights tensor")
            bias_c = (
                f"{int(node.bias_tensor)}u"
                if node.bias_tensor is not None
                else "NYA_TENSOR_NONE"
            )
            node_lines.append(
                f"    {{ .type = {op_c}, {io}, "
                f".weights = {int(node.weights_tensor)}u, .bias = {bias_c}, "
                f".requant_multipliers = {p}_n{ni}_mult, "
                f".requant_shifts = {p}_n{ni}_shift, "
                f".activation = NYA_ACT_NONE, .lut = NULL, "
                f".clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE, "
                f".kernel_h = {int(node.kernel[0])}u, .kernel_w = {int(node.kernel[1])}u, "
                f".stride_h = {int(node.stride[0])}u, .stride_w = {int(node.stride[1])}u, "
                f".padding = {PADDING_C[node.padding]} }}"
            )
        elif node.kind == "avg_pool2d":
            if node.kernel is None or node.stride is None or node.padding not in PADDING_C:
                raise ModelError(f"node {ni}: incomplete pool parameters")
            node_lines.append(
                f"    {{ .type = NYA_OP_AVG_POOL2D, {io}, "
                f".weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, "
                f".requant_multipliers = NULL, .requant_shifts = NULL, "
                f".activation = NYA_ACT_NONE, .lut = NULL, "
                f".clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE, "
                f".kernel_h = {int(node.kernel[0])}u, .kernel_w = {int(node.kernel[1])}u, "
                f".stride_h = {int(node.stride[0])}u, .stride_w = {int(node.stride[1])}u, "
                f".padding = {PADDING_C[node.padding]} }}"
            )
        elif node.kind == "reshape":
            node_lines.append(
                f"    {{ .type = NYA_OP_RESHAPE, {io}, "
                f".weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, "
                f".requant_multipliers = NULL, .requant_shifts = NULL, "
                f".activation = NYA_ACT_NONE, .lut = NULL, "
                f".clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE }}"
            )
        elif node.kind == "concat":
            if node.input2_tensor is None:
                raise ModelError(f"node {ni}: concat without second input")
            node_lines.append(
                f"    {{ .type = NYA_OP_CONCAT, {io}, "
                f".input2 = {int(node.input2_tensor)}u, "
                f".weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, "
                f".requant_multipliers = NULL, .requant_shifts = NULL, "
                f".activation = NYA_ACT_NONE, .lut = NULL, "
                f".clamp_min = 0, .clamp_max = 0 }}"
            )
        else:
            raise ModelError(f"node {ni}: unsupported node kind {node.kind!r}")

    # --- source -----------------------------------------------------------
    source_parts: list[str] = []
    source_parts.append(
        "#include <stdint.h>\n\n"
        '#include "nya/model.h"\n'
        f'#include "{p}.h"\n'
    )
    source_parts.extend(sections)

    source_parts.append(
        f"static const nya_tensor_t {p}_tensors[{len(model.tensors)}] = {{\n"
        + ",\n".join(tensor_lines)
        + "\n};\n"
    )
    source_parts.append(
        f"static const nya_node_t {p}_nodes[{len(model.nodes)}] = {{\n"
        + ",\n".join(node_lines)
        + "\n};\n"
    )
    source_parts.append(
        f"const nya_model_t nya_model_{p} = {{\n"
        f'    .name = "{p}",\n'
        f"    .version = NYA_MODEL_VERSION,\n"
        f"    .tensor_count = {len(model.tensors)}u,\n"
        f"    .tensors = {p}_tensors,\n"
        f"    .node_count = {len(model.nodes)}u,\n"
        f"    .nodes = {p}_nodes,\n"
        f"    .input = {int(model.input_tensor)}u,\n"
        f"    .output = {int(model.output_tensor)}u,\n"
        f"    .arena_bytes = {model.arena_bytes}u,\n"
        f"}};\n"
    )

    source = "\n".join(source_parts)
    return header, source


def write_c_model(model: CompiledModel, out_dir: str | Path) -> tuple[Path, Path]:
    """Writes <out_dir>/<name>.h and <out_dir>/<name>.c."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    header, source = emit_c_model(model)
    header_path = out / f"{model.name}.h"
    source_path = out / f"{model.name}.c"
    header_path.write_text(header, encoding="utf-8", newline="\n")
    source_path.write_text(source, encoding="utf-8", newline="\n")
    return header_path, source_path
