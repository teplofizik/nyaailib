#ifndef NYA_INTERNAL_H
#define NYA_INTERNAL_H

#include "nya/backend.h"

nya_status_t nya_ref_dense(const nya_node_t *node,
                           const nya_tensor_t *input_t, const void *input_data,
                           const nya_tensor_t *weights_t, const void *weights_data,
                           const nya_tensor_t *bias_t, const void *bias_data,
                           const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_activation(const nya_node_t *node,
                                const nya_tensor_t *input_t, const void *input_data,
                                const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_conv2d(const nya_node_t *node,
                            const nya_tensor_t *input_t, const void *input_data,
                            const nya_tensor_t *weights_t, const void *weights_data,
                            const nya_tensor_t *bias_t, const void *bias_data,
                            const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_depthwise_conv2d(const nya_node_t *node,
                                      const nya_tensor_t *input_t, const void *input_data,
                                      const nya_tensor_t *weights_t, const void *weights_data,
                                      const nya_tensor_t *bias_t, const void *bias_data,
                                      const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_avg_pool2d(const nya_node_t *node,
                                const nya_tensor_t *input_t, const void *input_data,
                                const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_reshape(const nya_node_t *node,
                             const nya_tensor_t *input_t, const void *input_data,
                             const nya_tensor_t *output_t, void *output_data);

nya_status_t nya_ref_concat(const nya_node_t *node,
                            const nya_tensor_t *a_t, const void *a_data,
                            const nya_tensor_t *b_t, const void *b_data,
                            const nya_tensor_t *output_t, void *output_data);

#endif /* NYA_INTERNAL_H */
