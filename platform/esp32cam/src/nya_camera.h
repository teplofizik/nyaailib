#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "esp_camera.h"

typedef struct {
    bool ready;
    bool present;
    const char *sensor_name;
    uint32_t sensor_pid;
    uint16_t width;
    uint16_t height;
    framesize_t framesize;
    pixformat_t pixel_format;
} nya_camera_status_t;

/*
 * Initializes the AI-Thinker ESP32-CAM camera in RGB565 mode (QQVGA 160x120,
 * with a 96x96 fallback) using the pinout from NyaAIPhyToolset's camera.cpp.
 */
bool nya_camera_init(void);

/* Returns the next frame buffer (caller must esp_camera_fb_return() it). */
camera_fb_t *nya_camera_capture(void);

nya_camera_status_t nya_camera_status(void);
