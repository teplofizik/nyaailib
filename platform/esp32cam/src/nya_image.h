#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define NYA_CAM_IMG_W 36
#define NYA_CAM_IMG_H 24
#define NYA_CAM_IMG_C 3

/*
 * Converts an RGB565 camera frame (little-endian uint16 pixels, width*height)
 * into the vision model input [24][36][3] of Y, Cb, Cr u8:
 *   - crops the source vertically to 3:2 (centre crop, same aspect as 36x24),
 *   - box-averages each destination pixel over its source rectangle,
 *   - converts averaged RGB to full-range BT.601 YUV with integer math.
 * Returns false for invalid arguments / too small buffer.
 */
bool nya_image_rgb565_to_yuv36x24(
    const uint8_t *src, int src_w, int src_h, size_t src_len,
    uint8_t out[NYA_CAM_IMG_H][NYA_CAM_IMG_W][NYA_CAM_IMG_C]);
