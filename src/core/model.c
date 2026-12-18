#include "nya/backend.h"
#include "nya_internal.h"

#include <stddef.h>

static nya_status_t tensor_ptr(const nya_model_t *model, uint16_t index,
                               void *arena, uint32_t arena_bytes,
                               const void *input, void *output,
                               void **out_ptr)
{
    const nya_tensor_t *t;
    uint32_t numel;
    uint64_t bytes;
    nya_status_t st;

    if (index >= model->tensor_count) {
        return NYA_ERR_MODEL;
    }
    t = &model->tensors[index];
    if (index == model->input) {
        *out_ptr = (void *)input;
        return NYA_OK;
    }
    if (index == model->output) {
        *out_ptr = output;
        return NYA_OK;
    }
    if (t->data != NULL || t->arena_offset == NYA_ARENA_EXTERNAL) {
        return NYA_ERR_MODEL;
    }
    st = nya_tensor_numel(t, &numel);
    if (st != NYA_OK) {
        return st;
    }
    bytes = (uint64_t)numel * (uint64_t)nya_dtype_size(t->dtype);
    if ((uint64_t)t->arena_offset + bytes > (uint64_t)arena_bytes) {
        return NYA_ERR_MODEL;
    }
    *out_ptr = (void *)((uint8_t *)arena + t->arena_offset);
    return NYA_OK;
}

nya_status_t nya_model_run(const nya_model_t *model,
                           const nya_backend_t *backend,
                           void *arena, uint32_t arena_bytes,
                           const void *input, void *output)
{
    const nya_backend_t *be;

    if (model == NULL || input == NULL || output == NULL) {
        return NYA_ERR_ARG;
    }
    if (model->version != NYA_MODEL_VERSION) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (model->tensors == NULL || model->nodes == NULL ||
        model->tensor_count == 0u || model->node_count == 0u) {
        return NYA_ERR_MODEL;
    }
    if (model->input >= model->tensor_count || model->output >= model->tensor_count ||
        model->input == model->output) {
        return NYA_ERR_MODEL;
    }
    if (model->arena_bytes > 0u) {
        if (arena == NULL) {
            return NYA_ERR_ARG;
        }
        if (((uintptr_t)arena & (uintptr_t)(NYA_ARENA_ALIGNMENT - 1u)) != 0u) {
            return NYA_ERR_ARENA_ALIGN;
        }
    }
    if (arena_bytes < model->arena_bytes) {
        return NYA_ERR_ARENA_TOO_SMALL;
    }

    be = backend != NULL ? backend : nya_backend_reference();

    for (uint16_t n = 0u; n < model->node_count; ++n) {
        const nya_node_t *node = &model->nodes[n];
        const nya_tensor_t *in_t;
        const nya_tensor_t *out_t;
        void *in_ptr = NULL;
        void *out_ptr = NULL;
        nya_status_t st;

        if (node->input >= model->tensor_count || node->output >= model->tensor_count) {
            return NYA_ERR_MODEL;
        }
        in_t = &model->tensors[node->input];
        out_t = &model->tensors[node->output];

        st = tensor_ptr(model, node->input, arena, arena_bytes, input, output, &in_ptr);
        if (st != NYA_OK) {
            return st;
        }
        st = tensor_ptr(model, node->output, arena, arena_bytes, input, output, &out_ptr);
        if (st != NYA_OK) {
            return st;
        }

        switch (node->type) {
        case NYA_OP_DENSE: {
            const nya_tensor_t *w_t;
            const nya_tensor_t *b_t = NULL;
            const void *b_data = NULL;
            nya_dense_kernel_fn fn;

            if (node->weights >= model->tensor_count) {
                return NYA_ERR_MODEL;
            }
            w_t = &model->tensors[node->weights];
            if (w_t->data == NULL) {
                return NYA_ERR_MODEL;
            }
            if (node->bias != NYA_TENSOR_NONE) {
                if (node->bias >= model->tensor_count) {
                    return NYA_ERR_MODEL;
                }
                b_t = &model->tensors[node->bias];
                if (b_t->data == NULL) {
                    return NYA_ERR_MODEL;
                }
                b_data = b_t->data;
            }
            fn = be->dense != NULL ? be->dense : nya_ref_dense;
            st = fn(node, in_t, in_ptr, w_t, w_t->data, b_t, b_data, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        case NYA_OP_ACTIVATION: {
            nya_activation_kernel_fn fn =
                be->activation != NULL ? be->activation : nya_ref_activation;
            st = fn(node, in_t, in_ptr, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        case NYA_OP_CONV2D:
        case NYA_OP_DEPTHWISE_CONV2D: {
            const nya_tensor_t *w_t;
            const nya_tensor_t *b_t = NULL;
            const void *b_data = NULL;
            nya_conv_kernel_fn fn;

            if (node->weights >= model->tensor_count) {
                return NYA_ERR_MODEL;
            }
            w_t = &model->tensors[node->weights];
            if (w_t->data == NULL) {
                return NYA_ERR_MODEL;
            }
            if (node->bias != NYA_TENSOR_NONE) {
                if (node->bias >= model->tensor_count) {
                    return NYA_ERR_MODEL;
                }
                b_t = &model->tensors[node->bias];
                if (b_t->data == NULL) {
                    return NYA_ERR_MODEL;
                }
                b_data = b_t->data;
            }
            if (node->type == NYA_OP_CONV2D) {
                fn = be->conv2d != NULL ? be->conv2d : nya_ref_conv2d;
            } else {
                fn = be->depthwise_conv2d != NULL ? be->depthwise_conv2d
                                                  : nya_ref_depthwise_conv2d;
            }
            st = fn(node, in_t, in_ptr, w_t, w_t->data, b_t, b_data, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        case NYA_OP_AVG_POOL2D: {
            nya_pool_kernel_fn fn =
                be->avg_pool2d != NULL ? be->avg_pool2d : nya_ref_avg_pool2d;
            st = fn(node, in_t, in_ptr, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        case NYA_OP_RESHAPE: {
            nya_reshape_kernel_fn fn =
                be->reshape != NULL ? be->reshape : nya_ref_reshape;
            st = fn(node, in_t, in_ptr, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        case NYA_OP_CONCAT: {
            const nya_tensor_t *b_t;
            void *b_ptr = NULL;
            nya_concat_kernel_fn fn =
                be->concat != NULL ? be->concat : nya_ref_concat;

            if (node->input2 == NYA_TENSOR_NONE || node->input2 >= model->tensor_count) {
                return NYA_ERR_MODEL;
            }
            b_t = &model->tensors[node->input2];
            st = tensor_ptr(model, node->input2, arena, arena_bytes, input, output, &b_ptr);
            if (st != NYA_OK) {
                return st;
            }
            st = fn(node, in_t, in_ptr, b_t, b_ptr, out_t, out_ptr);
            if (st != NYA_OK) {
                return st;
            }
            break;
        }
        default:
            return NYA_ERR_UNSUPPORTED;
        }
    }

    return NYA_OK;
}
