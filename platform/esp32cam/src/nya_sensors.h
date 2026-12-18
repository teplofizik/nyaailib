#pragma once

#include <stdbool.h>
#include <stdint.h>

#define NYA_SENSOR_COUNT 7
#define NYA_SENSOR_INPUT_COUNT 14

/*
 * Sensor slot contract (see tools/nya/sensor_teacher.py), slots in order:
 *   battery, temperature, tilt, upside_down, shake, impact, freefall
 *
 * values[i] are normalized [0, 1]; mask[i] is 0 (missing) or non-zero (present).
 * The weak default implementation reports all external sensors as missing
 * (ESP32-CAM demo board has none). Override nya_sensors_read() in your own
 * object/source file to feed real battery/IMU/temperature values.
 */
void nya_sensors_read(float values[NYA_SENSOR_COUNT], uint8_t mask[NYA_SENSOR_COUNT]);

/*
 * Packs slots into the 14-byte u8 model input (scale 1/255, zp 0):
 * 7 values (0 if missing) + 7 mask flags (255 if present, 0 if missing).
 */
bool nya_sensors_pack_u8(const float values[NYA_SENSOR_COUNT],
                         const uint8_t mask[NYA_SENSOR_COUNT],
                         uint8_t out[NYA_SENSOR_INPUT_COUNT]);
