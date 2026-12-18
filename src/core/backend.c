#include "nya/backend.h"
#include "nya_internal.h"

static const nya_backend_t g_reference_backend = {
    "reference",
    nya_ref_dense,
    nya_ref_activation,
    nya_ref_conv2d,
    nya_ref_depthwise_conv2d,
    nya_ref_avg_pool2d,
    nya_ref_reshape,
    nya_ref_concat
};

const nya_backend_t *nya_backend_reference(void)
{
    return &g_reference_backend;
}
