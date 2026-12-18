#include "nya_camera.h"

#include "esp_log.h"
#include "sensor.h"

static const char *TAG = "nya_camera";

static bool s_ready = false;
static framesize_t s_framesize = FRAMESIZE_QQVGA;
static pixformat_t s_pixformat = PIXFORMAT_RGB565;

static const char *sensor_name(int pid)
{
    switch (pid) {
    case 0x26:
        return "OV2640";
    case 0x3660:
        return "OV3660";
    case 0x5640:
        return "OV5640";
    case 0x76:
        return "OV7670";
    case 0x77:
        return "OV7725";
    case 0x96:
        return "OV9650";
    case 0x2145:
        return "GC2145";
    case 0x232a:
        return "GC032A";
    case 0x9b:
        return "GC0308";
    default:
        return "camera";
    }
}

static framesize_t framesize_for(pixformat_t fmt, uint16_t *w, uint16_t *h)
{
    /* RGB565 QQVGA = 160x120 (38.4 KB, fits DRAM). The 96x96 fallback is
     * smaller and gets centre-cropped to 3:2 by the image downscaler. */
    (void)fmt;
    if (s_framesize == FRAMESIZE_QQVGA) {
        *w = 160;
        *h = 120;
    } else {
        *w = 96;
        *h = 96;
    }
    return s_framesize;
}

static bool init_with(framesize_t fs, uint16_t *out_w, uint16_t *out_h)
{
    camera_config_t config = {0};
    esp_err_t err;
    sensor_t *sensor;

    s_framesize = fs;
    config.pin_pwdn = 32;
    config.pin_reset = -1;
    config.pin_xclk = 0;
    config.pin_sccb_sda = 26;
    config.pin_sccb_scl = 27;
    config.pin_d7 = 35;
    config.pin_d6 = 34;
    config.pin_d5 = 39;
    config.pin_d4 = 36;
    config.pin_d3 = 21;
    config.pin_d2 = 19;
    config.pin_d1 = 18;
    config.pin_d0 = 5;
    config.pin_vsync = 25;
    config.pin_href = 23;
    config.pin_pclk = 22;
    config.xclk_freq_hz = 20000000;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.pixel_format = s_pixformat;
    config.frame_size = fs;
    config.jpeg_quality = 12;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

    err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_camera_init(%d) failed: %s", (int)fs, esp_err_to_name(err));
        return false;
    }
    sensor = esp_camera_sensor_get();
    if (sensor == NULL) {
        ESP_LOGE(TAG, "camera sensor is not available");
        esp_camera_deinit();
        return false;
    }
    sensor->set_brightness(sensor, 0);
    sensor->set_contrast(sensor, 0);
    sensor->set_saturation(sensor, 0);
    sensor->set_whitebal(sensor, 1);
    sensor->set_awb_gain(sensor, 1);
    sensor->set_exposure_ctrl(sensor, 1);
    sensor->set_gain_ctrl(sensor, 1);

    if (out_w != NULL && out_h != NULL) {
        framesize_for(s_pixformat, out_w, out_h);
    }
    ESP_LOGI(TAG, "camera ready: %s pid=0x%04x framesize=%d pixformat=%d",
             sensor_name(sensor->id.PID), (unsigned)sensor->id.PID, (int)fs,
             (int)s_pixformat);
    return true;
}

bool nya_camera_init(void)
{
    if (s_ready) {
        return true;
    }
    if (!init_with(FRAMESIZE_QQVGA, NULL, NULL) &&
        !init_with(FRAMESIZE_96X96, NULL, NULL)) {
        ESP_LOGE(TAG, "camera init failed (RGB565)");
        return false;
    }
    s_ready = true;
    return true;
}

camera_fb_t *nya_camera_capture(void)
{
    if (!s_ready) {
        return NULL;
    }
    return esp_camera_fb_get();
}

nya_camera_status_t nya_camera_status(void)
{
    nya_camera_status_t st = {0};
    sensor_t *sensor;

    st.ready = s_ready;
    st.framesize = s_framesize;
    st.pixel_format = s_pixformat;
    if (!s_ready) {
        return st;
    }
    sensor = esp_camera_sensor_get();
    if (sensor == NULL) {
        return st;
    }
    st.present = true;
    st.sensor_name = sensor_name(sensor->id.PID);
    st.sensor_pid = (uint32_t)sensor->id.PID;
    framesize_for(s_pixformat, &st.width, &st.height);
    return st;
}
