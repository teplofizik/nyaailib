#ifndef NYA_MODEL_H
#define NYA_MODEL_H

#include <stdint.h>

#include "nya/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NYA_MODEL_VERSION 1u

typedef enum nya_activation {
    NYA_ACT_NONE = 0,
    NYA_ACT_RELU,
    NYA_ACT_RELU6,
    NYA_ACT_SIGMOID,
    NYA_ACT_TANH
} nya_activation_t;

typedef enum nya_op_type {
    NYA_OP_DENSE = 0,
    NYA_OP_ACTIVATION,
    NYA_OP_CONV2D,
    NYA_OP_DEPTHWISE_CONV2D,
    NYA_OP_AVG_POOL2D,
    NYA_OP_RESHAPE,
    NYA_OP_CONCAT
} nya_op_type_t;

typedef enum nya_padding {
    NYA_PADDING_VALID = 0,
    NYA_PADDING_SAME = 1
} nya_padding_t;

/*
 * Node of a static model graph.
 *
 * NYA_OP_DENSE:
 *   input/output - 1-D activation tensors, weights - [out, in] s8 tensor with
 *   per-channel scales, bias - optional [out] s32 tensor.
 *   requant_multipliers/requant_shifts - per output channel requantization.
 *   activation must be NYA_ACT_NONE.
 *
 * NYA_OP_ACTIVATION:
 *   input/output - activation tensors of equal shape, activation - kind.
 *   RELU/RELU6: requires the same quantization grid on input and output (and
 *   usually the same dtype); clamps to [clamp_min, clamp_max].
 *   SIGMOID/TANH: lut is a 256-entry table indexed by (q - dtype_min), holding
 *   output values in output tensor dtype.
 *
 * NYA_OP_CONV2D:
 *   input [H, W, C], output [OH, OW, O] (NHWC), weights [O, kh, kw, C] s8 with
 *   per-output-channel scales, bias optional [O] s32, kernel_h/w, stride_h/w,
 *   padding (VALID/SAME), per-output-channel requantization. activation NONE.
 *
 * NYA_OP_DEPTHWISE_CONV2D:
 *   input [H, W, C], output [OH, OW, C], weights [C, kh, kw] s8 with
 *   per-channel scales, bias optional [C] s32, kernel_h/w, stride_h/w, padding.
 *
 * NYA_OP_AVG_POOL2D:
 *   input/output [H, W, C] with the same dtype and quantization grid;
 *   kernel_h/w, stride_h/w, padding; SAME pads with VALID-count averaging.
 *
 * NYA_OP_RESHAPE:
 *   input/output with the same dtype, quantization grid and element count.
 *
 * NYA_OP_CONCAT:
 *   two 1-D tensors (input, input2) of the same dtype/quantization grid
 *   concatenated into output; output count = a.count + b.count.
 */
typedef struct nya_node {
    nya_op_type_t type;
    uint16_t input;
    uint16_t output;
    uint16_t weights;
    uint16_t bias;
    const int32_t *requant_multipliers;
    const int8_t *requant_shifts;
    nya_activation_t activation;
    const void *lut;
    int32_t clamp_min;
    int32_t clamp_max;
    uint16_t input2;      /* CONCAT: second input tensor; NYA_TENSOR_NONE otherwise */
    uint8_t kernel_h;     /* CONV2D / DEPTHWISE_CONV2D / AVG_POOL2D */
    uint8_t kernel_w;
    uint8_t stride_h;
    uint8_t stride_w;
    uint8_t padding;      /* nya_padding_t */
} nya_node_t;

typedef struct nya_model {
    const char *name;
    uint32_t version;
    uint16_t tensor_count;
    const nya_tensor_t *tensors;
    uint16_t node_count;
    const nya_node_t *nodes;
    uint16_t input;
    uint16_t output;
    uint32_t arena_bytes;
} nya_model_t;

#ifdef __cplusplus
}
#endif

#endif /* NYA_MODEL_H */
