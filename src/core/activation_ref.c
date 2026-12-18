#include "nya_internal.h"

static int32_t dtype_min(nya_dtype_t dtype)
{
    return dtype == NYA_DTYPE_S8 ? -128 : 0;
}

static int32_t dtype_max(nya_dtype_t dtype)
{
    return dtype == NYA_DTYPE_S8 ? 127 : 255;
}

static int32_t load_q(const void *data, nya_dtype_t dtype, uint32_t index)
{
    if (dtype == NYA_DTYPE_U8) {
        return (int32_t)((const uint8_t *)data)[index];
    }
    return (int32_t)((const int8_t *)data)[index];
}

static void store_q(void *data, nya_dtype_t dtype, uint32_t index, int32_t value)
{
    if (dtype == NYA_DTYPE_U8) {
        ((uint8_t *)data)[index] = (uint8_t)value;
    } else {
        ((int8_t *)data)[index] = (int8_t)value;
    }
}

static nya_status_t same_grid(const nya_tensor_t *a, const nya_tensor_t *b)
{
    if (a->dtype != b->dtype) {
        return NYA_ERR_MODEL;
    }
    if (a->quant.zero_point != b->quant.zero_point) {
        return NYA_ERR_MODEL;
    }
    if (a->quant.scale != b->quant.scale) {
        return NYA_ERR_MODEL;
    }
    return NYA_OK;
}

nya_status_t nya_ref_activation(const nya_node_t *node,
                                const nya_tensor_t *input_t, const void *input_data,
                                const nya_tensor_t *output_t, void *output_data)
{
    uint32_t count;
    nya_status_t st;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_ACTIVATION) {
        return NYA_ERR_MODEL;
    }
    if ((input_t->dtype != NYA_DTYPE_U8 && input_t->dtype != NYA_DTYPE_S8) ||
        (output_t->dtype != NYA_DTYPE_U8 && output_t->dtype != NYA_DTYPE_S8)) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (input_t->rank != output_t->rank || input_t->rank == 0u) {
        return NYA_ERR_SHAPE;
    }
    for (uint8_t d = 0u; d < input_t->rank; ++d) {
        if (input_t->shape[d] != output_t->shape[d]) {
            return NYA_ERR_SHAPE;
        }
    }
    st = nya_tensor_numel(input_t, &count);
    if (st != NYA_OK) {
        return st;
    }

    switch (node->activation) {
    case NYA_ACT_RELU:
    case NYA_ACT_RELU6: {
        int32_t lo = node->clamp_min;
        int32_t hi = node->clamp_max;

        st = same_grid(input_t, output_t);
        if (st != NYA_OK) {
            return st;
        }
        if (lo < dtype_min(input_t->dtype) || hi > dtype_max(input_t->dtype) || lo > hi) {
            return NYA_ERR_MODEL;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            int32_t q = load_q(input_data, input_t->dtype, i);
            if (q < lo) {
                q = lo;
            } else if (q > hi) {
                q = hi;
            }
            store_q(output_data, output_t->dtype, i, q);
        }
        return NYA_OK;
    }
    case NYA_ACT_SIGMOID:
    case NYA_ACT_TANH: {
        const int32_t in_min = dtype_min(input_t->dtype);
        const int32_t idx_span = dtype_max(input_t->dtype) - in_min + 1;

        if (node->lut == NULL) {
            return NYA_ERR_MODEL;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t q = load_q(input_data, input_t->dtype, i);
            const int32_t idx = q - in_min;
            int32_t out_q;

            if (idx < 0 || idx >= idx_span) {
                return NYA_ERR_MODEL;
            }
            if (output_t->dtype == NYA_DTYPE_U8) {
                out_q = (int32_t)((const uint8_t *)node->lut)[idx];
            } else {
                out_q = (int32_t)((const int8_t *)node->lut)[idx];
            }
            store_q(output_data, output_t->dtype, i, out_q);
        }
        return NYA_OK;
    }
    default:
        return NYA_ERR_MODEL;
    }
}
