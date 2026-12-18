#include "nya/tensor.h"

#include <string.h>

uint32_t nya_dtype_size(nya_dtype_t dtype)
{
    switch (dtype) {
    case NYA_DTYPE_U8:
    case NYA_DTYPE_S8:
        return 1u;
    case NYA_DTYPE_U16:
    case NYA_DTYPE_S16:
        return 2u;
    case NYA_DTYPE_U32:
    case NYA_DTYPE_S32:
    case NYA_DTYPE_F32:
        return 4u;
    default:
        return 0u;
    }
}

nya_status_t nya_tensor_numel(const nya_tensor_t *tensor, uint32_t *out_numel)
{
    uint64_t numel;

    if (tensor == NULL || out_numel == NULL) {
        return NYA_ERR_ARG;
    }
    if (tensor->rank == 0u || tensor->rank > NYA_MAX_RANK) {
        return NYA_ERR_SHAPE;
    }
    numel = 1u;
    for (uint8_t i = 0u; i < tensor->rank; ++i) {
        if (tensor->shape[i] == 0u) {
            return NYA_ERR_SHAPE;
        }
        numel *= (uint64_t)tensor->shape[i];
        if (numel > (uint64_t)UINT32_MAX) {
            return NYA_ERR_RANGE;
        }
    }
    *out_numel = (uint32_t)numel;
    return NYA_OK;
}

nya_status_t nya_dequantize(const nya_tensor_t *tensor, const void *data,
                            size_t count, float *out)
{
    const float scale = tensor != NULL ? tensor->quant.scale : 0.0f;
    const int32_t zp = tensor != NULL ? tensor->quant.zero_point : 0;

    if (tensor == NULL || data == NULL || out == NULL) {
        return NYA_ERR_ARG;
    }
    if (nya_dtype_size(tensor->dtype) == 0u) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (tensor->dtype == NYA_DTYPE_F32) {
        if (count > 0u) {
            memcpy(out, data, count * sizeof(float));
        }
        return NYA_OK;
    }

    for (size_t i = 0u; i < count; ++i) {
        switch (tensor->dtype) {
        case NYA_DTYPE_U8:
            out[i] = scale * (float)((int32_t)((const uint8_t *)data)[i] - zp);
            break;
        case NYA_DTYPE_S8:
            out[i] = scale * (float)((int32_t)((const int8_t *)data)[i] - zp);
            break;
        case NYA_DTYPE_U16:
            out[i] = scale * (float)((int32_t)((const uint16_t *)data)[i] - zp);
            break;
        case NYA_DTYPE_S16:
            out[i] = scale * (float)((int32_t)((const int16_t *)data)[i] - zp);
            break;
        case NYA_DTYPE_S32:
            out[i] = scale * (float)((int64_t)((const int32_t *)data)[i] - (int64_t)zp);
            break;
        case NYA_DTYPE_U32:
            out[i] = (float)((double)scale *
                             (double)((int64_t)((const uint32_t *)data)[i] - (int64_t)zp));
            break;
        default:
            return NYA_ERR_UNSUPPORTED;
        }
    }
    return NYA_OK;
}
