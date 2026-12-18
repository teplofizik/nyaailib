#include "nya_internal.h"
#include "ref_common.h"

#include <string.h>

nya_status_t nya_ref_reshape(const nya_node_t *node,
                             const nya_tensor_t *input_t, const void *input_data,
                             const nya_tensor_t *output_t, void *output_data)
{
    uint32_t in_numel;
    uint32_t out_numel;
    uint32_t esize;
    nya_status_t st;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_RESHAPE) {
        return NYA_ERR_MODEL;
    }
    if (input_t->dtype != output_t->dtype ||
        input_t->quant.scale != output_t->quant.scale ||
        input_t->quant.zero_point != output_t->quant.zero_point) {
        return NYA_ERR_MODEL;
    }
    esize = nya_dtype_size(input_t->dtype);
    if (esize == 0u) {
        return NYA_ERR_UNSUPPORTED;
    }
    st = nya_tensor_numel(input_t, &in_numel);
    if (st != NYA_OK) {
        return st;
    }
    st = nya_tensor_numel(output_t, &out_numel);
    if (st != NYA_OK) {
        return st;
    }
    if (in_numel != out_numel) {
        return NYA_ERR_SHAPE;
    }
    if (in_numel > 0u) {
        memcpy(output_data, input_data, (size_t)in_numel * (size_t)esize);
    }
    return NYA_OK;
}

nya_status_t nya_ref_concat(const nya_node_t *node,
                            const nya_tensor_t *a_t, const void *a_data,
                            const nya_tensor_t *b_t, const void *b_data,
                            const nya_tensor_t *output_t, void *output_data)
{
    uint32_t esize;

    if (node == NULL || a_t == NULL || a_data == NULL || b_t == NULL || b_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_CONCAT) {
        return NYA_ERR_MODEL;
    }
    if (a_t->rank != 1u || b_t->rank != 1u || output_t->rank != 1u) {
        return NYA_ERR_SHAPE;
    }
    if (a_t->dtype != b_t->dtype || a_t->dtype != output_t->dtype) {
        return NYA_ERR_MODEL;
    }
    if (a_t->quant.scale != b_t->quant.scale ||
        a_t->quant.scale != output_t->quant.scale ||
        a_t->quant.zero_point != b_t->quant.zero_point ||
        a_t->quant.zero_point != output_t->quant.zero_point) {
        return NYA_ERR_MODEL;
    }
    if (output_t->shape[0] != a_t->shape[0] + b_t->shape[0]) {
        return NYA_ERR_SHAPE;
    }
    esize = nya_dtype_size(a_t->dtype);
    if (esize == 0u) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (a_t->shape[0] > 0u) {
        memcpy(output_data, a_data, (size_t)a_t->shape[0] * (size_t)esize);
    }
    if (b_t->shape[0] > 0u) {
        memcpy((uint8_t *)output_data + (size_t)a_t->shape[0] * (size_t)esize,
               b_data, (size_t)b_t->shape[0] * (size_t)esize);
    }
    return NYA_OK;
}
