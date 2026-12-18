#include "nya_internal.h"

/*
 * Reference DENSE kernel over the reference path.
 *
 * Integer contract (must match nya/quant.py and nya/compiler.py bit for bit):
 *   acc = bias[k] + sum_i (in_q[i] - in_zp) * (w_q[k][i] - w_zp[k])   (int32)
 *   prod = acc * multiplier[k]
 *   q = round_half_away(prod / 2^(31 - shift[k])) + out_zp
 *   q = saturate(q, output dtype)
 */

static int32_t saturate_to_dtype(int64_t value, nya_dtype_t dtype)
{
    int32_t lo;
    int32_t hi;

    switch (dtype) {
    case NYA_DTYPE_U8:
        lo = 0;
        hi = 255;
        break;
    case NYA_DTYPE_S8:
        lo = -128;
        hi = 127;
        break;
    default:
        lo = 0;
        hi = 0;
        break;
    }
    if (value < (int64_t)lo) {
        return lo;
    }
    if (value > (int64_t)hi) {
        return hi;
    }
    return (int32_t)value;
}

static int32_t requantize(int32_t acc, int32_t multiplier, int8_t shift,
                          int32_t out_zp, nya_dtype_t out_dtype)
{
    const int rshift = 31 - (int)shift;
    const int64_t prod = (int64_t)acc * (int64_t)multiplier;
    const int64_t mag = prod >= 0 ? prod : -prod;
    const int64_t rounded = (mag + ((int64_t)1 << (rshift - 1))) >> rshift;
    const int64_t q = (prod >= 0 ? rounded : -rounded) + (int64_t)out_zp;

    return saturate_to_dtype(q, out_dtype);
}

static void store_q(void *data, nya_dtype_t dtype, uint32_t index, int32_t value)
{
    if (dtype == NYA_DTYPE_U8) {
        ((uint8_t *)data)[index] = (uint8_t)value;
    } else {
        ((int8_t *)data)[index] = (int8_t)value;
    }
}

nya_status_t nya_ref_dense(const nya_node_t *node,
                           const nya_tensor_t *input_t, const void *input_data,
                           const nya_tensor_t *weights_t, const void *weights_data,
                           const nya_tensor_t *bias_t, const void *bias_data,
                           const nya_tensor_t *output_t, void *output_data)
{
    uint32_t in_features;
    uint32_t out_features;
    const int32_t *bias;
    const int32_t *multipliers;
    const int8_t *shifts;
    const int32_t *wzp;
    int32_t in_zp;
    int32_t out_zp;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        weights_t == NULL || weights_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_DENSE || node->activation != NYA_ACT_NONE) {
        return NYA_ERR_MODEL;
    }
    if (node->requant_multipliers == NULL || node->requant_shifts == NULL) {
        return NYA_ERR_MODEL;
    }
    if (input_t->dtype != NYA_DTYPE_U8 && input_t->dtype != NYA_DTYPE_S8) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (output_t->dtype != NYA_DTYPE_U8 && output_t->dtype != NYA_DTYPE_S8) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->dtype != NYA_DTYPE_S8) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->channel_scales == NULL) {
        return NYA_ERR_MODEL;
    }
    if (input_t->rank != 1u || output_t->rank != 1u || weights_t->rank != 2u) {
        return NYA_ERR_SHAPE;
    }
    in_features = input_t->shape[0];
    out_features = output_t->shape[0];
    if (weights_t->shape[0] != out_features || weights_t->shape[1] != in_features) {
        return NYA_ERR_SHAPE;
    }
    if (in_features == 0u || out_features == 0u) {
        return NYA_ERR_SHAPE;
    }
    if (bias_t != NULL) {
        if (bias_data == NULL) {
            return NYA_ERR_ARG;
        }
        if (bias_t->dtype != NYA_DTYPE_S32) {
            return NYA_ERR_UNSUPPORTED;
        }
        if (bias_t->rank != 1u || bias_t->shape[0] != out_features) {
            return NYA_ERR_SHAPE;
        }
    } else if (bias_data != NULL) {
        return NYA_ERR_ARG;
    }

    multipliers = node->requant_multipliers;
    shifts = node->requant_shifts;
    for (uint32_t k = 0u; k < out_features; ++k) {
        if (multipliers[k] <= 0) {
            return NYA_ERR_MODEL;
        }
        if ((int)shifts[k] < -30 || (int)shifts[k] > 30) {
            return NYA_ERR_MODEL;
        }
    }

    bias = (const int32_t *)bias_data;
    wzp = weights_t->channel_zero_points;
    in_zp = input_t->quant.zero_point;
    out_zp = output_t->quant.zero_point;

#define NYA_DENSE_LOOP(IN_TYPE)                                                        \
    do {                                                                               \
        const IN_TYPE *x = (const IN_TYPE *)input_data;                                \
        for (uint32_t k = 0u; k < out_features; ++k) {                                 \
            const int8_t *wk = (const int8_t *)weights_data +                           \
                               (size_t)k * (size_t)in_features;                        \
            const int32_t w_zp = wzp != NULL ? (int32_t)wzp[k] : 0;                     \
            int32_t acc = bias != NULL ? bias[k] : 0;                                   \
            for (uint32_t i = 0u; i < in_features; ++i) {                              \
                acc += ((int32_t)x[i] - in_zp) * ((int32_t)wk[i] - w_zp);              \
            }                                                                          \
            store_q(output_data, output_t->dtype, k,                                    \
                    requantize(acc, multipliers[k], shifts[k], out_zp, output_t->dtype)); \
        }                                                                              \
    } while (0)

    if (input_t->dtype == NYA_DTYPE_U8) {
        NYA_DENSE_LOOP(uint8_t);
    } else {
        NYA_DENSE_LOOP(int8_t);
    }
#undef NYA_DENSE_LOOP

    return NYA_OK;
}
