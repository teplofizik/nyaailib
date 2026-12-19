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

static void test_color_detector(void)
{
    nya_color_estimate_t frame;
    nya_color_estimate_t zones[NYA_COLOR_ZONES];
    /* 3x3 neutral grey YUV */
    uint8_t gray[3 * 3 * 3];
    /* 3x3 saturated red-ish YUV (Y=80, Cb=40, Cr=210) */
    uint8_t red[3 * 3 * 3];

    for (int i = 0; i < 9; ++i) {
        gray[i * 3 + 0] = 128u;
        gray[i * 3 + 1] = 128u;
        gray[i * 3 + 2] = 128u;
        red[i * 3 + 0] = 80u;
        red[i * 3 + 1] = 40u;
        red[i * 3 + 2] = 210u;
    }
    CHECK(nya_color_detect_frame(gray, 3u, 3u, NYA_COLOR_FRAME_SAT_THRESHOLD, &frame) == NYA_OK);
    CHECK(frame.brightness > 0.49f && frame.brightness < 0.52f);
    CHECK(frame.saturation < 0.03f && frame.valid == 0u);
    CHECK(frame.rgb[0] > 0.9f && frame.rgb[1] > 0.9f && frame.rgb[2] > 0.9f);

    CHECK(nya_color_detect_frame(red, 3u, 3u, NYA_COLOR_FRAME_SAT_THRESHOLD, &frame) == NYA_OK);
    CHECK(frame.valid == 1u && frame.saturation > 0.5f);
    CHECK(frame.rgb[0] > 0.9f && frame.rgb[1] < 0.4f && frame.rgb[2] < 0.4f);
    CHECK(frame.coverage > 0.9f);

    CHECK(nya_color_detect_zones(red, 3u, 3u, NYA_COLOR_ZONE_SAT_THRESHOLD, zones) == NYA_OK);
    for (uint32_t i = 0u; i < NYA_COLOR_ZONES; ++i) {
        CHECK(zones[i].valid == 1u && zones[i].saturation > 0.5f);
        CHECK(zones[i].rgb[0] > 0.9f && zones[i].rgb[1] < 0.4f);
    }

    CHECK(nya_color_detect_frame(NULL, 3u, 3u, 0.4f, &frame) == NYA_ERR_ARG);
    CHECK(nya_color_detect_frame(gray, 2u, 3u, 0.4f, &frame) == NYA_ERR_SHAPE);
    CHECK(nya_color_detect_zones(gray, 3u, 3u, 0.25f, NULL) == NYA_ERR_ARG);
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
    test_color_detector();
    test_misc();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_core: all checks passed\n");
    return 0;
}
