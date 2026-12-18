#include <stdio.h>
#include <string.h>

#include "nya/nya.h"

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

static void test_dtype_size(void)
{
    CHECK(nya_dtype_size(NYA_DTYPE_U8) == 1u);
    CHECK(nya_dtype_size(NYA_DTYPE_S8) == 1u);
    CHECK(nya_dtype_size(NYA_DTYPE_U16) == 2u);
    CHECK(nya_dtype_size(NYA_DTYPE_S16) == 2u);
    CHECK(nya_dtype_size(NYA_DTYPE_U32) == 4u);
    CHECK(nya_dtype_size(NYA_DTYPE_S32) == 4u);
    CHECK(nya_dtype_size(NYA_DTYPE_F32) == 4u);
    CHECK(nya_dtype_size((nya_dtype_t)99) == 0u);
}

static void test_tensor_numel(void)
{
    nya_tensor_t t;
    uint32_t numel = 0u;

    memset(&t, 0, sizeof(t));
    t.rank = 2u;
    t.shape[0] = 3u;
    t.shape[1] = 4u;
    CHECK(nya_tensor_numel(&t, &numel) == NYA_OK);
    CHECK(numel == 12u);

    t.rank = 0u;
    CHECK(nya_tensor_numel(&t, &numel) == NYA_ERR_SHAPE);

    t.rank = 2u;
    t.shape[0] = 0u;
    CHECK(nya_tensor_numel(&t, &numel) == NYA_ERR_SHAPE);

    t.rank = 2u;
    t.shape[0] = 65536u;
    t.shape[1] = 65536u;
    CHECK(nya_tensor_numel(&t, &numel) == NYA_ERR_RANGE);

    CHECK(nya_tensor_numel(NULL, &numel) == NYA_ERR_ARG);
}

static void test_dequantize(void)
{
    nya_tensor_t t;
    float out[4];

    memset(&t, 0, sizeof(t));

    /* u8 with zero point 128, scale 0.5 */
    t.dtype = NYA_DTYPE_U8;
    t.quant.scale = 0.5f;
    t.quant.zero_point = 128;
    {
        const uint8_t data[3] = {0u, 128u, 255u};
        CHECK(nya_dequantize(&t, data, 3u, out) == NYA_OK);
        CHECK(out[0] == -64.0f);
        CHECK(out[1] == 0.0f);
        CHECK(out[2] == 63.5f);
    }

    /* s8, scale 0.25, zero point 0 */
    t.dtype = NYA_DTYPE_S8;
    t.quant.scale = 0.25f;
    t.quant.zero_point = 0;
    {
        const int8_t data[3] = {-128, 0, 127};
        CHECK(nya_dequantize(&t, data, 3u, out) == NYA_OK);
        CHECK(out[0] == -32.0f);
        CHECK(out[1] == 0.0f);
        CHECK(out[2] == 31.75f);
    }

    /* s16, scale 0.001, zero point 10 */
    t.dtype = NYA_DTYPE_S16;
    t.quant.scale = 0.001f;
    t.quant.zero_point = 10;
    {
        const int16_t data[2] = {110, 10};
        CHECK(nya_dequantize(&t, data, 2u, out) == NYA_OK);
        CHECK(out[0] > 0.0999f && out[0] < 0.1001f);
        CHECK(out[1] == 0.0f);
    }

    /* u16, scale 0.1, zero point 0 */
    t.dtype = NYA_DTYPE_U16;
    t.quant.scale = 0.1f;
    t.quant.zero_point = 0;
    {
        const uint16_t data[2] = {100u, 65535u};
        CHECK(nya_dequantize(&t, data, 2u, out) == NYA_OK);
        CHECK(out[0] > 9.999f && out[0] < 10.001f);
        CHECK(out[1] > 6553.0f && out[1] < 6554.0f);
    }

    /* f32 is copied as is */
    t.dtype = NYA_DTYPE_F32;
    {
        const float data[2] = {1.5f, -2.25f};
        CHECK(nya_dequantize(&t, data, 2u, out) == NYA_OK);
        CHECK(out[0] == 1.5f);
        CHECK(out[1] == -2.25f);
    }

    CHECK(nya_dequantize(NULL, out, 1u, out) == NYA_ERR_ARG);
    CHECK(nya_dequantize(&t, NULL, 1u, out) == NYA_ERR_ARG);
    CHECK(nya_dequantize(&t, out, 1u, NULL) == NYA_ERR_ARG);
}

static void test_misc(void)
{
    const nya_backend_t *ref = nya_backend_reference();

    CHECK(ref != NULL);
    CHECK(ref->name != NULL);
    CHECK(nya_status_str(NYA_OK) != NULL);
    CHECK(nya_status_str(NYA_ERR_ARG) != NULL);
    CHECK(nya_status_str(NYA_ERR_MODEL) != NULL);
    CHECK(nya_status_str((nya_status_t)1234) != NULL);
}

int main(void)
{
    test_dtype_size();
    test_tensor_numel();
    test_dequantize();
    test_misc();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_core: all checks passed\n");
    return 0;
}
