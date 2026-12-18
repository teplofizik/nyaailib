#include <math.h>
#include <stdio.h>
#include <string.h>

#include "m4_adapter_golden.h"
#include "nya_image.h"
#include "nya_sensors.h"

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

static uint8_t g_src_bytes[128 * 128 * 2];

static void test_image_conversion(void)
{
    for (int c = 0; c < M4_CASE_COUNT; ++c) {
        const m4_case_t *tc = &m4_cases[c];
        const size_t pixels = (size_t)tc->width * (size_t)tc->height;
        uint8_t out[M4_IMG_H][M4_IMG_W][M4_IMG_C];
        int mismatches = 0;

        CHECK(pixels * 2u <= sizeof(g_src_bytes));
        for (size_t i = 0; i < pixels; ++i) {
            /* esp32-camera delivers RGB565 MSB-first */
            g_src_bytes[2u * i] = (uint8_t)(tc->src[i] >> 8);
            g_src_bytes[2u * i + 1u] = (uint8_t)(tc->src[i] & 0xFFu);
        }
        memset(out, 0xA5, sizeof(out));
        CHECK(nya_image_rgb565_to_yuv36x24(g_src_bytes, tc->width, tc->height,
                                           pixels * 2u, out));
        for (int y = 0; y < M4_IMG_H; ++y) {
            for (int x = 0; x < M4_IMG_W; ++x) {
                for (int ch = 0; ch < M4_IMG_C; ++ch) {
                    if (out[y][x][ch] != tc->expected[y][x][ch]) {
                        if (mismatches < 3) {
                            fprintf(stderr,
                                    "case %d pixel (%d,%d) ch %d: got %u exp %u\n",
                                    c, x, y, ch, (unsigned)out[y][x][ch],
                                    (unsigned)tc->expected[y][x][ch]);
                        }
                        ++mismatches;
                    }
                }
            }
        }
        CHECK(mismatches == 0);
    }
}

static void test_image_errors(void)
{
    uint8_t out[M4_IMG_H][M4_IMG_W][M4_IMG_C];
    uint8_t buf[16] = {0};

    CHECK(!nya_image_rgb565_to_yuv36x24(NULL, 4, 4, 32u, out));
    CHECK(!nya_image_rgb565_to_yuv36x24(buf, 4, 4, 32u, NULL));
    CHECK(!nya_image_rgb565_to_yuv36x24(buf, 0, 4, 32u, out));
    CHECK(!nya_image_rgb565_to_yuv36x24(buf, 4, 4, 31u, out)); /* too short */
}

static void test_sensors(void)
{
    float values[NYA_SENSOR_COUNT] = {0.0f, 0.5f, 1.0f, 0.25f, -0.2f, 1.3f, 0.0f};
    uint8_t mask[NYA_SENSOR_COUNT] = {1u, 1u, 1u, 1u, 0u, 1u, 0u};
    uint8_t packed[NYA_SENSOR_INPUT_COUNT];
    float def_values[NYA_SENSOR_COUNT];
    uint8_t def_mask[NYA_SENSOR_COUNT];

    /* weak default: all external sensors reported missing */
    nya_sensors_read(def_values, def_mask);
    for (int i = 0; i < NYA_SENSOR_COUNT; ++i) {
        CHECK(def_values[i] == 0.0f);
        CHECK(def_mask[i] == 0u);
    }

    CHECK(nya_sensors_pack_u8(values, mask, packed));
    CHECK(packed[0] == 0u);    /* 0.0 -> 0 */
    CHECK(packed[1] == 128u);  /* 0.5 -> 128 */
    CHECK(packed[2] == 255u);  /* 1.0 -> 255 */
    CHECK(packed[3] == 64u);   /* 0.25 -> 64 */
    CHECK(packed[4] == 0u);    /* missing -> 0 */
    CHECK(packed[5] == 255u);  /* 1.3 clamped -> 255 */
    CHECK(packed[6] == 0u);
    CHECK(packed[7] == 255u && packed[8] == 255u && packed[9] == 255u &&
          packed[10] == 255u && packed[11] == 0u && packed[12] == 255u &&
          packed[13] == 0u);

    /* missing values are forced to zero in the packed input */
    float vals2[NYA_SENSOR_COUNT] = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
    uint8_t mask2[NYA_SENSOR_COUNT] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    CHECK(nya_sensors_pack_u8(vals2, mask2, packed));
    for (int i = 0; i < NYA_SENSOR_COUNT; ++i) {
        CHECK(packed[i] == 0u);
        CHECK(packed[NYA_SENSOR_COUNT + i] == 0u);
    }

    CHECK(!nya_sensors_pack_u8(NULL, mask, packed));
    CHECK(!nya_sensors_pack_u8(values, NULL, packed));
    CHECK(!nya_sensors_pack_u8(values, mask, NULL));
}

int main(void)
{
    test_image_conversion();
    test_image_errors();
    test_sensors();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_esp32cam_adapter: all checks passed\n");
    return 0;
}
