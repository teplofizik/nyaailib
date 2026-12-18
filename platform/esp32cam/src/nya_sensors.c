#include "nya_sensors.h"

#include <stddef.h>

#if defined(__GNUC__) || defined(__clang__)
#define NYA_WEAK __attribute__((weak))
#else
#define NYA_WEAK
#endif

NYA_WEAK void nya_sensors_read(float values[NYA_SENSOR_COUNT],
                               uint8_t mask[NYA_SENSOR_COUNT])
{
    for (int i = 0; i < NYA_SENSOR_COUNT; ++i) {
        values[i] = 0.0f;
        mask[i] = 0u;
    }
}

bool nya_sensors_pack_u8(const float values[NYA_SENSOR_COUNT],
                         const uint8_t mask[NYA_SENSOR_COUNT],
                         uint8_t out[NYA_SENSOR_INPUT_COUNT])
{
    if (values == NULL || mask == NULL || out == NULL) {
        return false;
    }
    for (int i = 0; i < NYA_SENSOR_COUNT; ++i) {
        uint8_t q = 0u;
        if (mask[i] != 0u) {
            float v = values[i];
            if (!(v > 0.0f)) { /* also catches NaN */
                v = 0.0f;
            } else if (v > 1.0f) {
                v = 1.0f;
            }
            q = (uint8_t)(int)(v * 255.0f + 0.5f);
        }
        out[i] = q;
        out[NYA_SENSOR_COUNT + i] = mask[i] != 0u ? 255u : 0u;
    }
    return true;
}
