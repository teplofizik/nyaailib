#include <stdio.h>
#include <string.h>

#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "default_psyche.h"
#include "nya/nya.h"
#include "nya_camera.h"
#include "nya_image.h"
#include "nya_sensors.h"
#include "nya_wifi.h"
#include "sensor_affect.h"
#include "vision_36x24.h"

static const char *TAG = "nya_cam";

/* Runtime knobs (compile-time for the prototype). */
#define NYA_LOOP_HZ 10
#define NYA_REPORT_EVERY 2 /* JSON report at ~5 Hz */
#define NYA_DEMO_PRESET_INDEX NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL
#define NYA_TASK_STACK 16384
#define NYA_WIFI_HEADER_SIZE 64u

static const char *const k_preset_names[] = {"neutral", "brave", "coward",
                                             "curious", "sensitive", "stoic"};
static const char *const k_line_color_names[] = {"black", "white", "red",
                                                 "green", "blue",  "yellow"};

static uint8_t s_vision_arena[NYA_MODEL_VISION_36X24_ARENA_BYTES]
    __attribute__((aligned(16)));
static uint8_t s_sensor_arena[NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES > 0u
                                  ? NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES
                                  : 1u] __attribute__((aligned(16)));

static float s_psyche_state[NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT];
static float s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT];

static const uint16_t s_zone_interest_ids[9] = {
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE0_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE1_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE2_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE3_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE4_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE5_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE6_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE7_INTEREST,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE8_INTEREST,
};

static const uint16_t s_zone_size_ids[9] = {
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE0_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE1_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE2_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE3_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE4_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE5_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE6_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE7_SIZE,
    NYA_PSYCHE_DEFAULT_PSYCHE_CH_VISION_ZONE8_SIZE,
};

static int best_line_color(const uint8_t vout[NYA_MODEL_VISION_36X24_OUTPUT_COUNT])
{
    int best = 0;
    int best_score = -1;
    for (int i = 0; i < 6; ++i) {
        int score = (int)vout[2 + i];
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

static void report_json(int64_t t_ms, float fps, float cap_ms, float vis_ms,
                        float psy_ms,
                        const uint8_t vout[NYA_MODEL_VISION_36X24_OUTPUT_COUNT],
                        const float *ch, int preset_index)
{
    char buf[768];
    const float present = (float)vout[1] / 255.0f;
    const float offset = 2.0f * ((float)vout[0] / 255.0f) - 1.0f;
    const int color = best_line_color(vout);
    int n;

    n = snprintf(
        buf, sizeof(buf),
        "NYA {\"t_ms\":%lld,\"fps\":%.1f,\"cap_ms\":%.1f,\"vis_ms\":%.1f,"
        "\"psy_ms\":%.1f,\"heap\":%u,\"preset\":\"%s\",\"wifi\":\"%s\","
        "\"line\":{\"p\":%.2f,\"o\":%.2f,\"c\":\"%s\"},"
        "\"aff\":{\"fear\":%.3f,\"pain\":%.3f,\"comfort\":%.3f,\"energy\":%.3f,"
        "\"interest\":%.3f,\"boredom\":%.3f},\"zones\":[",
        (long long)t_ms, (double)fps, (double)cap_ms, (double)vis_ms,
        (double)psy_ms, (unsigned)esp_get_free_heap_size(),
        preset_index >= 0 && preset_index < 6 ? k_preset_names[preset_index] : "?",
        nya_wifi_sta_ip()[0] != '\0' ? nya_wifi_sta_ip() : nya_wifi_ap_ip(),
        (double)present, (double)offset, k_line_color_names[color],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_FEAR],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_PAIN],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_COMFORT],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_ENERGY],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_INTEREST],
        (double)ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_BOREDOM]);
    if (n < 0 || (size_t)n >= sizeof(buf)) {
        ESP_LOGW(TAG, "report truncated");
        return;
    }
    for (int i = 0; i < 18; ++i) {
        const int added = snprintf(buf + n, sizeof(buf) - (size_t)n, "%s%.2f",
                                   i == 0 ? "" : ",", (double)vout[8 + i] / 255.0);
        if (added < 0 || (size_t)added >= sizeof(buf) - (size_t)n) {
            ESP_LOGW(TAG, "report truncated");
            return;
        }
        n += added;
    }
    if ((size_t)n + 3u >= sizeof(buf)) {
        ESP_LOGW(TAG, "report truncated");
        return;
    }
    buf[n++] = ']';
    buf[n++] = '}';
    buf[n] = '\0';
    printf("%s\n", buf);
}

static void put_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

static void put_f32(uint8_t *p, float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    put_le32(p, u);
}

/*
 * Wi-Fi TCP frame packet (little-endian), parsed by tools/nya/bench.py:
 *   0  "NYW1"
 *   4  u16 width, 6 u16 height, 8 u16 format (0 = RGB565), 10 u16 vision_len
 *   12 u32 seq, 16 u32 t_ms
 *   20 6 x f32 affects: fear, pain, comfort, energy, boredom, interest
 *   44 3 x f32 timings: cap_ms, vis_ms, psy_ms
 *   56 u16 checksum (sum of payload bytes & 0xFFFF), 58 u16 flags, 60 u32 reserved
 *   64 payload: RGB565 camera frame [H][W] (MSB-first bytes from esp32-camera),
 *      then vision outputs (26 u8)
 */
static void stream_wifi_frame(const camera_fb_t *fb,
                              const uint8_t vout[NYA_MODEL_VISION_36X24_OUTPUT_COUNT],
                              const float *ch, float cap_ms, float vis_ms, float psy_ms,
                              uint32_t seq, uint32_t t_ms)
{
    uint8_t hdr[NYA_WIFI_HEADER_SIZE];
    const size_t frame_bytes = (size_t)fb->width * (size_t)fb->height * 2u;
    uint32_t checksum = 0u;

    if (fb->format != PIXFORMAT_RGB565 || fb->len < frame_bytes || frame_bytes == 0u) {
        return;
    }
    for (size_t i = 0; i < frame_bytes; ++i) {
        checksum += fb->buf[i];
    }
    for (size_t i = 0; i < NYA_MODEL_VISION_36X24_OUTPUT_COUNT; ++i) {
        checksum += vout[i];
    }
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "NYW1", 4);
    put_le16(hdr + 4, (uint16_t)fb->width);
    put_le16(hdr + 6, (uint16_t)fb->height);
    put_le16(hdr + 8, 0u); /* RGB565 */
    put_le16(hdr + 10, (uint16_t)NYA_MODEL_VISION_36X24_OUTPUT_COUNT);
    put_le32(hdr + 12, seq);
    put_le32(hdr + 16, t_ms);
    put_f32(hdr + 20, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_FEAR]);
    put_f32(hdr + 24, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_PAIN]);
    put_f32(hdr + 28, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_COMFORT]);
    put_f32(hdr + 32, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_ENERGY]);
    put_f32(hdr + 36, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_BOREDOM]);
    put_f32(hdr + 40, ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_INTEREST]);
    put_f32(hdr + 44, cap_ms);
    put_f32(hdr + 48, vis_ms);
    put_f32(hdr + 52, psy_ms);
    put_le16(hdr + 56, (uint16_t)(checksum & 0xFFFFu));
    (void)nya_wifi_send_frame(seq, hdr, sizeof(hdr), fb->buf, frame_bytes, vout,
                              NYA_MODEL_VISION_36X24_OUTPUT_COUNT);
}

static void nya_task(void *arg)
{
    const int64_t target_us = 1000000 / NYA_LOOP_HZ;
    nya_status_t st;
    int64_t prev_us;
    int64_t report_prev_us;
    int report_frames = 0;
    uint32_t frame_index = 0;
    int preset = NYA_DEMO_PRESET_INDEX;

    (void)arg;

    while (!nya_camera_init()) {
        ESP_LOGE(TAG, "camera init failed, retrying in 1 s");
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    {
        nya_camera_status_t cs = nya_camera_status();
        ESP_LOGI(TAG, "camera: %s pid=0x%04x %ux%u fmt=%d",
                 cs.sensor_name != NULL ? cs.sensor_name : "?", (unsigned)cs.sensor_pid,
                 (unsigned)cs.width, (unsigned)cs.height, (int)cs.pixel_format);
    }

    st = nya_psyche_init(&nya_psyche_default_psyche, s_psyche_state, s_psyche_channels);
    if (st != NYA_OK) {
        ESP_LOGE(TAG, "psyche init failed: %s", nya_status_str(st));
        vTaskDelete(NULL);
        return;
    }
    if (preset < 0 || preset >= NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_COUNT) {
        preset = 0;
    }
    st = nya_psyche_apply_preset(&nya_psyche_default_psyche, s_psyche_channels,
                                 &nya_psyche_default_psyche_presets[preset]);
    if (st != NYA_OK) {
        ESP_LOGE(TAG, "preset apply failed: %s", nya_status_str(st));
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG,
             "models: vision macs=%u arena=%u | sensor macs=%u arena=%u | psyche blocks=%u "
             "state=%u preset=%s",
             (unsigned)NYA_MODEL_VISION_36X24_MACS,
             (unsigned)NYA_MODEL_VISION_36X24_ARENA_BYTES,
             (unsigned)NYA_MODEL_SENSOR_AFFECT_MACS,
             (unsigned)NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES,
             (unsigned)nya_psyche_default_psyche.block_count,
             (unsigned)nya_psyche_default_psyche.state_size, k_preset_names[preset]);
    ESP_LOGI(TAG, "free heap at start: %u bytes",
             (unsigned)esp_get_free_heap_size());

    prev_us = esp_timer_get_time();
    report_prev_us = prev_us;

    while (1) {
        int64_t t0 = esp_timer_get_time();
        camera_fb_t *fb;
        uint8_t frame[NYA_CAM_IMG_H][NYA_CAM_IMG_W][NYA_CAM_IMG_C];
        uint8_t vout[NYA_MODEL_VISION_36X24_OUTPUT_COUNT];
        uint8_t sin[NYA_SENSOR_INPUT_COUNT];
        uint8_t sout[NYA_MODEL_SENSOR_AFFECT_OUTPUT_COUNT];
        float sval[NYA_SENSOR_COUNT];
        uint8_t smask[NYA_SENSOR_COUNT];
        float sense[5];
        int64_t t_cap;
        int64_t t_vis;
        int64_t t_psy;
        int64_t t_end;
        float dt;
        const size_t frame_bytes_needed = (size_t)NYA_CAM_IMG_H * NYA_CAM_IMG_W * 2u;

        nya_wifi_poll();
        fb = nya_camera_capture();
        if (fb == NULL) {
            ESP_LOGW(TAG, "camera capture failed");
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        if (fb->format != PIXFORMAT_RGB565 || fb->len < frame_bytes_needed ||
            !nya_image_rgb565_to_yuv36x24(fb->buf, (int)fb->width, (int)fb->height,
                                           fb->len, frame)) {
            ESP_LOGW(TAG, "unsupported frame fmt=%d %ux%u", (int)fb->format,
                     (unsigned)fb->width, (unsigned)fb->height);
            esp_camera_fb_return(fb);
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }
        t_cap = esp_timer_get_time();

        st = nya_model_run(&nya_model_vision_36x24, NULL, s_vision_arena,
                           (uint32_t)sizeof(s_vision_arena), frame, vout);
        if (st != NYA_OK) {
            ESP_LOGE(TAG, "vision model failed: %s", nya_status_str(st));
            esp_camera_fb_return(fb);
            continue;
        }
        t_vis = esp_timer_get_time();

        nya_sensors_read(sval, smask);
        if (!nya_sensors_pack_u8(sval, smask, sin)) {
            ESP_LOGE(TAG, "sensor pack failed");
            esp_camera_fb_return(fb);
            continue;
        }
        st = nya_model_run(&nya_model_sensor_affect, NULL, s_sensor_arena,
                           (uint32_t)sizeof(s_sensor_arena), sin, sout);
        if (st == NYA_OK) {
            st = nya_dequantize(
                &nya_model_sensor_affect.tensors[nya_model_sensor_affect.output], sout,
                NYA_MODEL_SENSOR_AFFECT_OUTPUT_COUNT, sense);
        }
        if (st != NYA_OK) {
            ESP_LOGE(TAG, "sensor model failed: %s", nya_status_str(st));
            esp_camera_fb_return(fb);
            continue;
        }
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_COLD] = sense[0];
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_HOT] = sense[1];
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_ENERGY] = sense[2];
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_PAIN] = sense[3];
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_DISCOMFORT] = sense[4];
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_TILT] = 0.0f;
        s_psyche_channels[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_FREEFALL] = 0.0f;
        for (int i = 0; i < 9; ++i) {
            s_psyche_channels[s_zone_interest_ids[i]] = (float)vout[8 + 2 * i] / 255.0f;
            s_psyche_channels[s_zone_size_ids[i]] = (float)vout[8 + 2 * i + 1] / 255.0f;
        }

        dt = (float)(t_vis - prev_us) * 1e-6f;
        if (dt < 0.03f) {
            dt = 0.03f;
        } else if (dt > 0.5f) {
            dt = 0.5f;
        }
        prev_us = t_vis;

        st = nya_psyche_step(&nya_psyche_default_psyche, s_psyche_state, s_psyche_channels,
                             dt, NULL, NULL, 0u);
        if (st != NYA_OK) {
            ESP_LOGE(TAG, "psyche step failed: %s", nya_status_str(st));
            esp_camera_fb_return(fb);
            continue;
        }
        t_psy = esp_timer_get_time();
        ++frame_index;

        if (nya_wifi_peer_ready()) {
            stream_wifi_frame(fb, vout, s_psyche_channels,
                              (float)(t_cap - t0) / 1000.0f,
                              (float)(t_vis - t_cap) / 1000.0f,
                              (float)(t_psy - t_vis) / 1000.0f, frame_index,
                              (uint32_t)(t_psy / 1000));
        }
        esp_camera_fb_return(fb);
        t_end = esp_timer_get_time();

        ++report_frames;
        if (report_frames >= NYA_REPORT_EVERY) {
            const float fps = (float)report_frames * 1000000.0f /
                              (float)(t_end - report_prev_us);
            report_json(t_end / 1000, fps, (float)(t_cap - t0) / 1000.0f,
                        (float)(t_vis - t_cap) / 1000.0f,
                        (float)(t_psy - t_vis) / 1000.0f, vout, s_psyche_channels, preset);
            report_prev_us = t_end;
            report_frames = 0;
        }
        {
            const int64_t loop_us = t_end - t0;
            if (loop_us < target_us) {
                const uint32_t wait_ms = (uint32_t)((target_us - loop_us + 999) / 1000);
                vTaskDelay(pdMS_TO_TICKS(wait_ms));
            }
        }
    }
}

void app_main(void)
{
    BaseType_t ok;
    ESP_LOGI(TAG, "NyaAILib ESP32-CAM demo starting (heap=%u)",
             (unsigned)esp_get_free_heap_size());
    /* Wi-Fi/NVS/phy touch flash; initialize from the main task (core 0)
     * before starting the core-1 inference task. */
    if (!nya_wifi_init()) {
        ESP_LOGW(TAG, "Wi-Fi init failed; continuing without network stream");
    }
    ok = xTaskCreatePinnedToCore(nya_task, "nya_infer", NYA_TASK_STACK, NULL, 5, NULL, 1);
    if (ok != pdPASS) {
        ESP_LOGE(TAG, "failed to create inference task");
    }
}
