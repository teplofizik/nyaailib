#include "nya/color.h"

#include <math.h>
#include <stddef.h>

static void normalize_rgb(float y, float cb, float cr, float rgb[3])
{
    float r = y + 1.402f * cr;
    float g = y - 0.344136f * cb - 0.714136f * cr;
    float b = y + 1.772f * cb;
    float mx;

    r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
    g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
    b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
    mx = r > g ? r : g;
    if (b > mx) {
        mx = b;
    }
    if (mx < 1e-4f) {
        rgb[0] = 1.0f;
        rgb[1] = 1.0f;
        rgb[2] = 1.0f;
        return;
    }
    rgb[0] = r / mx;
    rgb[1] = g / mx;
    rgb[2] = b / mx;
}

static const uint8_t *pixel(const uint8_t *yuv, uint32_t width, uint32_t x, uint32_t y)
{
    return yuv + ((size_t)y * (size_t)width + (size_t)x) * 3u;
}

nya_status_t nya_color_detect_frame(const uint8_t *yuv, uint32_t width, uint32_t height,
                                    float sat_threshold, nya_color_estimate_t *out)
{
    double sum_y = 0.0, sum_cb = 0.0, sum_cr = 0.0;
    uint32_t strong = 0;
    uint32_t x, y, n;

    if (yuv == NULL || out == NULL) {
        return NYA_ERR_ARG;
    }
    if (width < 3u || height < 3u) {
        return NYA_ERR_SHAPE;
    }
    n = width * height;
    for (y = 0u; y < height; ++y) {
        for (x = 0u; x < width; ++x) {
            const uint8_t *p = pixel(yuv, width, x, y);
            const double cb = (double)p[1] / 255.0 - 0.5;
            const double cr = (double)p[2] / 255.0 - 0.5;
            const double chroma = 2.0 * sqrt(cb * cb + cr * cr);
            sum_y += (double)p[0] / 255.0;
            sum_cb += cb;
            sum_cr += cr;
            if (chroma >= (double)NYA_COLOR_STRONG_CHROMA) {
                ++strong;
            }
        }
    }
    {
        float brightness = (float)(sum_y / (double)n);
        float cb = (float)(sum_cb / (double)n);
        float cr = (float)(sum_cr / (double)n);
        float sat = (float)(2.0 * sqrt((double)cb * cb + (double)cr * cr));
        sat = sat < 0.0f ? 0.0f : (sat > 1.0f ? 1.0f : sat);
        out->brightness = brightness;
        out->saturation = sat;
        out->coverage = (float)strong / (float)n;
        out->valid = sat >= sat_threshold ? 1u : 0u;
        if (sat < 1e-4f) {
            out->rgb[0] = 1.0f;
            out->rgb[1] = 1.0f;
            out->rgb[2] = 1.0f;
        } else {
            normalize_rgb(brightness, cb, cr, out->rgb);
        }
    }
    return NYA_OK;
}

nya_status_t nya_color_detect_zones(const uint8_t *yuv, uint32_t width, uint32_t height,
                                    float sat_threshold, nya_color_estimate_t zones[NYA_COLOR_ZONES])
{
    uint32_t zr, zc, x, y;

    if (yuv == NULL || zones == NULL) {
        return NYA_ERR_ARG;
    }
    if (width < 3u || height < 3u) {
        return NYA_ERR_SHAPE;
    }
    for (zr = 0u; zr < 3u; ++zr) {
        const uint32_t r0 = (zr * height) / 3u;
        const uint32_t r1 = ((zr + 1u) * height) / 3u;
        for (zc = 0u; zc < 3u; ++zc) {
            const uint32_t c0 = (zc * width) / 3u;
            const uint32_t c1 = ((zc + 1u) * width) / 3u;
            double sum_w = 0.0, w_cb = 0.0, w_cr = 0.0, w_y = 0.0;
            double sum_y = 0.0, sum_cb = 0.0, sum_cr = 0.0;
            uint32_t strong = 0;
            uint32_t count = 0;
            nya_color_estimate_t *e = &zones[zr * 3u + zc];

            for (y = r0; y < r1; ++y) {
                for (x = c0; x < c1; ++x) {
                    const uint8_t *p = pixel(yuv, width, x, y);
                    const double yy = (double)p[0] / 255.0;
                    const double cb = (double)p[1] / 255.0 - 0.5;
                    const double cr = (double)p[2] / 255.0 - 0.5;
                    const double chroma = 2.0 * sqrt(cb * cb + cr * cr);
                    double w = chroma - (double)NYA_COLOR_CHROMA_FLOOR;
                    w = w < 0.0 ? 0.0 : (w > 1.0 ? 1.0 : w);
                    w *= w;
                    sum_w += w;
                    w_cb += w * cb;
                    w_cr += w * cr;
                    w_y += w * yy;
                    sum_y += yy;
                    sum_cb += cb;
                    sum_cr += cr;
                    ++count;
                    if (chroma >= (double)NYA_COLOR_STRONG_CHROMA) {
                        ++strong;
                    }
                }
            }
            {
                const double inv_count = count > 0u ? 1.0 / (double)count : 0.0;
                float brightness = (float)(sum_y * inv_count);
                double cb, cr, yc;
                float sat;
                if (sum_w > 1e-5) {
                    cb = w_cb / sum_w;
                    cr = w_cr / sum_w;
                    yc = w_y / sum_w;
                } else {
                    cb = sum_cb * inv_count;
                    cr = sum_cr * inv_count;
                    yc = brightness;
                }
                sat = (float)(2.0 * sqrt(cb * cb + cr * cr));
                sat = sat < 0.0f ? 0.0f : (sat > 1.0f ? 1.0f : sat);
                e->brightness = brightness;
                e->saturation = sat;
                e->coverage = count > 0u ? (float)strong / (float)count : 0.0f;
                e->valid = sat >= sat_threshold ? 1u : 0u;
                if (sat < 1e-4f) {
                    e->rgb[0] = 1.0f;
                    e->rgb[1] = 1.0f;
                    e->rgb[2] = 1.0f;
                } else {
                    normalize_rgb((float)yc, (float)cb, (float)cr, e->rgb);
                }
            }
        }
    }
    return NYA_OK;
}
