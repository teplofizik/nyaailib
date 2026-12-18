#ifndef NYA_REF_COMMON_H
#define NYA_REF_COMMON_H

#include "nya/model.h"

static inline int32_t nya_ref_saturate(int64_t value, nya_dtype_t dtype)
{
    const int32_t lo = dtype == NYA_DTYPE_S8 ? -128 : 0;
    const int32_t hi = dtype == NYA_DTYPE_S8 ? 127 : 255;

    if (value < (int64_t)lo) {
        return lo;
    }
    if (value > (int64_t)hi) {
        return hi;
    }
    return (int32_t)value;
}

/* Round half away from zero: acc * multiplier * 2^(shift - 31). */
static inline int32_t nya_ref_requantize(int32_t acc, int32_t multiplier, int8_t shift,
                                  int32_t out_zp, nya_dtype_t out_dtype)
{
    const int rshift = 31 - (int)shift;
    const int64_t prod = (int64_t)acc * (int64_t)multiplier;
    const int64_t mag = prod >= 0 ? prod : -prod;
    const int64_t rounded = (mag + ((int64_t)1 << (rshift - 1))) >> rshift;
    const int64_t q = (prod >= 0 ? rounded : -rounded) + (int64_t)out_zp;

    return nya_ref_saturate(q, out_dtype);
}

static inline int32_t nya_ref_load_q(const void *data, nya_dtype_t dtype, size_t index)
{
    if (dtype == NYA_DTYPE_U8) {
        return (int32_t)((const uint8_t *)data)[index];
    }
    return (int32_t)((const int8_t *)data)[index];
}

static inline void nya_ref_store_q(void *data, nya_dtype_t dtype, size_t index, int32_t value)
{
    if (dtype == NYA_DTYPE_U8) {
        ((uint8_t *)data)[index] = (uint8_t)value;
    } else {
        ((int8_t *)data)[index] = (int8_t)value;
    }
}

static inline uint32_t nya_ref_conv_out_dim(uint32_t in, uint32_t k, uint32_t stride,
                                     int same_padding)
{
    if (same_padding) {
        return (in + stride - 1u) / stride;
    }
    if (in < k) {
        return 0u;
    }
    return (in - k) / stride + 1u;
}

static inline uint32_t nya_ref_conv_pad_total(uint32_t in, uint32_t k, uint32_t stride,
                                       uint32_t out)
{
    const int64_t total = (int64_t)(out - 1u) * (int64_t)stride + (int64_t)k - (int64_t)in;
    return total > 0 ? (uint32_t)total : 0u;
}

static inline int nya_ref_validate_quant_params(const nya_node_t *node, uint32_t channels)
{
    if (node->requant_multipliers == NULL || node->requant_shifts == NULL) {
        return 0;
    }
    for (uint32_t k = 0u; k < channels; ++k) {
        if (node->requant_multipliers[k] <= 0) {
            return 0;
        }
        if ((int)node->requant_shifts[k] < -30 || (int)node->requant_shifts[k] > 30) {
            return 0;
        }
    }
    return 1;
}

#endif /* NYA_REF_COMMON_H */
