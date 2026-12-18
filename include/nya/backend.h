#ifndef NYA_BACKEND_H
#define NYA_BACKEND_H

#include "nya/model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef nya_status_t (*nya_dense_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *input_t, const void *input_data,
    const nya_tensor_t *weights_t, const void *weights_data,
    const nya_tensor_t *bias_t, const void *bias_data,
    const nya_tensor_t *output_t, void *output_data);

typedef nya_status_t (*nya_activation_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *input_t, const void *input_data,
    const nya_tensor_t *output_t, void *output_data);

typedef nya_status_t (*nya_conv_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *input_t, const void *input_data,
    const nya_tensor_t *weights_t, const void *weights_data,
    const nya_tensor_t *bias_t, const void *bias_data,
    const nya_tensor_t *output_t, void *output_data);

typedef nya_status_t (*nya_pool_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *input_t, const void *input_data,
    const nya_tensor_t *output_t, void *output_data);

typedef nya_status_t (*nya_reshape_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *input_t, const void *input_data,
    const nya_tensor_t *output_t, void *output_data);

typedef nya_status_t (*nya_concat_kernel_fn)(
    const nya_node_t *node,
    const nya_tensor_t *a_t, const void *a_data,
    const nya_tensor_t *b_t, const void *b_data,
    const nya_tensor_t *output_t, void *output_data);

/* A NULL kernel in the table falls back to the reference implementation. */
typedef struct nya_backend {
    const char *name;
    nya_dense_kernel_fn dense;
    nya_activation_kernel_fn activation;
    nya_conv_kernel_fn conv2d;
    nya_conv_kernel_fn depthwise_conv2d;
    nya_pool_kernel_fn avg_pool2d;
    nya_reshape_kernel_fn reshape;
    nya_concat_kernel_fn concat;
} nya_backend_t;

const nya_backend_t *nya_backend_reference(void);

/*
 * Runs the model on one input.
 *  - backend == NULL selects the reference backend.
 *  - arena may be NULL only when model->arena_bytes == 0; otherwise it must be
 *    aligned to NYA_ARENA_ALIGNMENT and at least arena_bytes long.
 *  - input/output are caller buffers of the input/output tensor dtype;
 *    they must not overlap.
 */
nya_status_t nya_model_run(const nya_model_t *model,
                           const nya_backend_t *backend,
                           void *arena, uint32_t arena_bytes,
                           const void *input, void *output);

#ifdef __cplusplus
}
#endif

#endif /* NYA_BACKEND_H */
