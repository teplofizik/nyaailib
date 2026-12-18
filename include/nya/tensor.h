#ifndef NYA_TENSOR_H
#define NYA_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include "nya/status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NYA_MAX_RANK 4u
#define NYA_ARENA_EXTERNAL 0xFFFFFFFFu
#define NYA_ARENA_ALIGNMENT 16u
#define NYA_TENSOR_NONE 0xFFFFu

typedef enum nya_dtype {
    NYA_DTYPE_U8 = 0,
    NYA_DTYPE_S8,
    NYA_DTYPE_U16,
    NYA_DTYPE_S16,
    NYA_DTYPE_U32,
    NYA_DTYPE_S32,
    NYA_DTYPE_F32
} nya_dtype_t;

typedef struct nya_quant {
    float scale;
    int32_t zero_point;
} nya_quant_t;

/*
 * Tensor descriptor.
 *  - Weights/constants: data != NULL (points to static data), arena_offset is 0.
 *  - Activations: data == NULL, arena_offset is the byte offset in the arena,
 *    or NYA_ARENA_EXTERNAL for the model input/output (supplied by the caller).
 *  - Per-channel quantization (axis 0) is active when channel_scales != NULL.
 *    channel_zero_points == NULL means zero for every channel.
 */
typedef struct nya_tensor {
    nya_dtype_t dtype;
    uint8_t rank;
    uint32_t shape[NYA_MAX_RANK];
    const void *data;
    uint32_t arena_offset;
    nya_quant_t quant;
    const float *channel_scales;
    const int32_t *channel_zero_points;
} nya_tensor_t;

uint32_t nya_dtype_size(nya_dtype_t dtype);

nya_status_t nya_tensor_numel(const nya_tensor_t *tensor, uint32_t *out_numel);

/* Per-tensor affine dequantization: out[i] = scale * (q[i] - zero_point). */
nya_status_t nya_dequantize(const nya_tensor_t *tensor, const void *data,
                            size_t count, float *out);

#ifdef __cplusplus
}
#endif

#endif /* NYA_TENSOR_H */
