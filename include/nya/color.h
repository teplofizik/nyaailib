#ifndef NYA_COLOR_H
#define NYA_COLOR_H

#include <stdint.h>

#include "nya/status.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Cheap colour detector over a YUV frame (interleaved Y, Cb, Cr u8, row-major).
 *
 * Format:
 *   brightness  mean luma 0..1
 *   saturation  2 * |mean (Cb-128, Cr-128)| / 255, clamped to 0..1
 *   rgb[3]      normalised RGB (max component 1, neutral grey = 1,1,1)
 *   coverage    fraction of pixels with strong chroma (>= 0.35)
 *   valid       saturation >= threshold
 *
 * `nya_color_detect_frame` uses the whole-frame average (only a strong colour
 * cast / coloured lamp reaches valid).  `nya_color_detect_zones` splits the
 * frame into 3x3 zones and weights each zone's mean chroma towards strongly
 * coloured pixels so a coloured marker tints its zone.
 */
#define NYA_COLOR_ZONES 9u
#define NYA_COLOR_FRAME_SAT_THRESHOLD 0.40f
#define NYA_COLOR_ZONE_SAT_THRESHOLD 0.25f
#define NYA_COLOR_CHROMA_FLOOR 0.15f
#define NYA_COLOR_STRONG_CHROMA 0.35f

typedef struct nya_color_estimate {
    float brightness;
    float saturation;
    float rgb[3];
    float coverage;
    uint8_t valid;
} nya_color_estimate_t;

nya_status_t nya_color_detect_frame(const uint8_t *yuv, uint32_t width, uint32_t height,
                                    float sat_threshold, nya_color_estimate_t *out);

nya_status_t nya_color_detect_zones(const uint8_t *yuv, uint32_t width, uint32_t height,
                                    float sat_threshold, nya_color_estimate_t zones[NYA_COLOR_ZONES]);

#ifdef __cplusplus
}
#endif

#endif /* NYA_COLOR_H */
