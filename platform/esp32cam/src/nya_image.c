#include "nya_image.h"

static uint8_t clamp_u8(int v)
{
    if (v < 0) {
        return 0u;
    }
    if (v > 255) {
        return 255u;
    }
    return (uint8_t)v;
}

bool nya_image_rgb565_to_yuv36x24(
    const uint8_t *src, int src_w, int src_h, size_t src_len,
    uint8_t out[NYA_CAM_IMG_H][NYA_CAM_IMG_W][NYA_CAM_IMG_C])
{
    int crop_w;
    int crop_h;
    int crop_x0;
    int crop_y0;

    if (src == NULL || out == NULL || src_w <= 0 || src_h <= 0) {
        return false;
    }
    if ((size_t)src_w * (size_t)src_h * 2u > src_len) {
        return false;
    }

    /* Centre-crop vertically to 36:24 = 3:2 so the model sees the same
     * geometry it was trained on. */
    crop_w = src_w;
    crop_h = (src_w * NYA_CAM_IMG_H + NYA_CAM_IMG_W / 2) / NYA_CAM_IMG_W;
    if (crop_h > src_h) {
        crop_h = src_h;
    }
    if (crop_h < 1) {
        return false;
    }
    crop_x0 = 0;
    crop_y0 = (src_h - crop_h) / 2;

    for (int dy = 0; dy < NYA_CAM_IMG_H; ++dy) {
        int sy0 = crop_y0 + (dy * crop_h) / NYA_CAM_IMG_H;
        int sy1 = crop_y0 + ((dy + 1) * crop_h) / NYA_CAM_IMG_H;
        if (sy1 <= sy0) {
            sy1 = sy0 + 1;
        }
        if (sy1 > src_h) {
            sy1 = src_h;
        }
        for (int dx = 0; dx < NYA_CAM_IMG_W; ++dx) {
            int sx0 = crop_x0 + (dx * crop_w) / NYA_CAM_IMG_W;
            int sx1 = crop_x0 + ((dx + 1) * crop_w) / NYA_CAM_IMG_W;
            uint32_t sum_r = 0u;
            uint32_t sum_g = 0u;
            uint32_t sum_b = 0u;
            uint32_t count = 0u;
            int r;
            int g;
            int b;

            if (sx1 <= sx0) {
                sx1 = sx0 + 1;
            }
            if (sx1 > src_w) {
                sx1 = src_w;
            }
            for (int sy = sy0; sy < sy1; ++sy) {
                const uint8_t *row = src + (size_t)sy * (size_t)src_w * 2u;
                for (int sx = sx0; sx < sx1; ++sx) {
                    const size_t off = (size_t)sx * 2u;
                    /* esp32-camera / OV3660 delivers RGB565 MSB-first. */
                    const uint16_t px = (uint16_t)(((uint16_t)row[off] << 8) |
                                                   (uint16_t)row[off + 1u]);
                    const uint32_t r5 = (px >> 11) & 0x1Fu;
                    const uint32_t g6 = (px >> 5) & 0x3Fu;
                    const uint32_t b5 = px & 0x1Fu;

                    sum_r += (r5 << 3) | (r5 >> 2);
                    sum_g += (g6 << 2) | (g6 >> 4);
                    sum_b += (b5 << 3) | (b5 >> 2);
                    ++count;
                }
            }
            if (count == 0u) {
                return false;
            }
            r = (int)((sum_r + count / 2u) / count);
            g = (int)((sum_g + count / 2u) / count);
            b = (int)((sum_b + count / 2u) / count);

            /* Full-range BT.601 with integer coefficients scaled by 256.
             * All numerators are non-negative (offset by 128*256), so plain
             * division is portable and bit-exact with the Python reference. */
            out[dy][dx][0] = clamp_u8((77 * r + 150 * g + 29 * b + 128) / 256);
            out[dy][dx][1] = clamp_u8((-43 * r - 85 * g + 128 * b + 32768) / 256);
            out[dy][dx][2] = clamp_u8((128 * r - 107 * g - 21 * b + 32768) / 256);
        }
    }
    return true;
}
