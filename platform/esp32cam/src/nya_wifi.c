#include "nya_wifi.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"

#ifndef NYA_WIFI_STA_SSID
#define NYA_WIFI_STA_SSID "Nyahaha5"
#endif
#ifndef NYA_WIFI_STA_PASS
#define NYA_WIFI_STA_PASS "FFAAFFAAFFNYA"
#endif
#ifndef NYA_WIFI_AP_SSID
#define NYA_WIFI_AP_SSID "NyaCam"
#endif
#ifndef NYA_WIFI_AP_PASS
#define NYA_WIFI_AP_PASS "nyacam1234"
#endif
#ifndef NYA_UDP_PORT
#define NYA_UDP_PORT 3333
#endif
#ifndef NYA_WIFI_ENABLE_AP
/* SoftAP on a fixed channel coexists poorly with STA on another router
 * channel (high latency / UDP TX failures). Default: STA only. */
#define NYA_WIFI_ENABLE_AP 0
#endif

#define NYA_UDP_CHUNK_SIZE 1400u
#define NYA_PEER_TIMEOUT_US 5000000

static const char *TAG = "nya_wifi";

static bool s_inited = false;
static int s_sock = -1;
static struct sockaddr_in s_peer;
static bool s_peer_valid = false;
static int64_t s_peer_last_us = 0;
static esp_netif_t *s_ap_netif = NULL;
static esp_netif_t *s_sta_netif = NULL;
static char s_sta_ip[20] = "";
static char s_ap_ip[20] = "192.168.4.1";
static volatile bool s_sta_retry = false;
static int64_t s_last_sta_retry_us = 0;
static uint32_t s_sta_attempts = 0;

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

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT) {
        if (id == WIFI_EVENT_AP_START) {
            ESP_LOGI(TAG, "softAP started: SSID=%s ip=%s", NYA_WIFI_AP_SSID, s_ap_ip);
        } else if (id == WIFI_EVENT_STA_START) {
            s_sta_retry = true;
            s_last_sta_retry_us = 0;
        } else if (id == WIFI_EVENT_STA_DISCONNECTED) {
            const wifi_event_sta_disconnected_t *ev =
                (const wifi_event_sta_disconnected_t *)data;
            ++s_sta_attempts;
            s_sta_ip[0] = '\0';
            s_sta_retry = true;
            if (s_sta_attempts <= 3u || (s_sta_attempts % 20u) == 0u) {
                ESP_LOGW(TAG, "STA %s disconnected (reason=%d), retrying",
                         NYA_WIFI_STA_SSID, ev != NULL ? (int)ev->reason : -1);
            }
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const ip_event_got_ip_t *ev = (const ip_event_got_ip_t *)data;
        snprintf(s_sta_ip, sizeof(s_sta_ip), IPSTR, IP2STR(&ev->ip_info.ip));
        ESP_LOGI(TAG, "STA got IP: %s (UDP port %d)", s_sta_ip, NYA_UDP_PORT);
    }
}

static bool init_wifi_stack(void)
{
    esp_err_t err;
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t ap_cfg;
    wifi_config_t sta_cfg;
    esp_netif_ip_info_t ip_info;
    size_t ap_ssid_len = strlen(NYA_WIFI_AP_SSID);
    size_t ap_pass_len = strlen(NYA_WIFI_AP_PASS);
    size_t sta_ssid_len = strlen(NYA_WIFI_STA_SSID);
    size_t sta_pass_len = strlen(NYA_WIFI_STA_PASS);

    err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "nvs_flash_init failed: %s", esp_err_to_name(err));
        return false;
    }
    err = esp_netif_init();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "esp_netif_init failed: %s", esp_err_to_name(err));
        return false;
    }
    err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "event loop init failed: %s", esp_err_to_name(err));
        return false;
    }
#if NYA_WIFI_ENABLE_AP
    s_ap_netif = esp_netif_create_default_wifi_ap();
#else
    s_ap_netif = NULL;
#endif
    s_sta_netif = esp_netif_create_default_wifi_sta();

    err = esp_wifi_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init failed: %s", esp_err_to_name(err));
        return false;
    }
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL);

    memset(&ap_cfg, 0, sizeof(ap_cfg));
    if (ap_ssid_len > sizeof(ap_cfg.ap.ssid)) {
        ap_ssid_len = sizeof(ap_cfg.ap.ssid);
    }
    if (ap_pass_len > sizeof(ap_cfg.ap.password)) {
        ap_pass_len = sizeof(ap_cfg.ap.password);
    }
    memcpy(ap_cfg.ap.ssid, NYA_WIFI_AP_SSID, ap_ssid_len);
    ap_cfg.ap.ssid_len = (uint8_t)ap_ssid_len;
    memcpy(ap_cfg.ap.password, NYA_WIFI_AP_PASS, ap_pass_len);
    ap_cfg.ap.authmode = ap_pass_len >= 8u ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    ap_cfg.ap.max_connection = 1;
    ap_cfg.ap.channel = 1;

    memset(&sta_cfg, 0, sizeof(sta_cfg));
    if (sta_ssid_len > sizeof(sta_cfg.sta.ssid)) {
        sta_ssid_len = sizeof(sta_cfg.sta.ssid);
    }
    if (sta_pass_len > sizeof(sta_cfg.sta.password)) {
        sta_pass_len = sizeof(sta_cfg.sta.password);
    }
    memcpy(sta_cfg.sta.ssid, NYA_WIFI_STA_SSID, sta_ssid_len);
    memcpy(sta_cfg.sta.password, NYA_WIFI_STA_PASS, sta_pass_len);
    sta_cfg.sta.threshold.authmode = WIFI_AUTH_OPEN;
    sta_cfg.sta.pmf_cfg.capable = true;
    sta_cfg.sta.pmf_cfg.required = false;

#if NYA_WIFI_ENABLE_AP
    err = esp_wifi_set_mode(WIFI_MODE_APSTA);
#else
    err = esp_wifi_set_mode(WIFI_MODE_STA);
#endif
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "set_mode failed: %s", esp_err_to_name(err));
        return false;
    }
#if NYA_WIFI_ENABLE_AP
    err = esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "AP config failed: %s", esp_err_to_name(err));
        return false;
    }
#endif
    err = esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "STA config failed: %s", esp_err_to_name(err));
        return false;
    }
    err = esp_wifi_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_start failed: %s", esp_err_to_name(err));
        return false;
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
#if NYA_WIFI_ENABLE_AP
    if (s_ap_netif != NULL && esp_netif_get_ip_info(s_ap_netif, &ip_info) == ESP_OK) {
        snprintf(s_ap_ip, sizeof(s_ap_ip), IPSTR, IP2STR(&ip_info.ip));
    }
    ESP_LOGI(TAG, "Wi-Fi APSTA: AP %s ip=%s, STA target=%s",
             NYA_WIFI_AP_SSID, s_ap_ip, NYA_WIFI_STA_SSID);
#else
    s_ap_ip[0] = '\0';
    ESP_LOGI(TAG, "Wi-Fi STA: target=%s", NYA_WIFI_STA_SSID);
#endif
    (void)ip_info;
    return true;
}

static bool open_udp_socket(void)
{
    struct sockaddr_in addr;
    int opt = 1;
    struct timeval tv;

    s_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s_sock < 0) {
        ESP_LOGE(TAG, "udp socket failed errno=%d", errno);
        return false;
    }
    setsockopt(s_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    /* Bound a blocking send in case the peer disappears. */
    tv.tv_sec = 0;
    tv.tv_usec = 200000;
    (void)setsockopt(s_sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(NYA_UDP_PORT);
    if (bind(s_sock, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        ESP_LOGE(TAG, "udp bind failed errno=%d", errno);
        close(s_sock);
        s_sock = -1;
        return false;
    }
    fcntl(s_sock, F_SETFL, fcntl(s_sock, F_GETFL, 0) | O_NONBLOCK);
    ESP_LOGI(TAG, "UDP frame stream listening on port %d", NYA_UDP_PORT);
    return true;
}

bool nya_wifi_init(void)
{
    if (s_inited) {
        return true;
    }
    if (!init_wifi_stack()) {
        return false;
    }
    if (!open_udp_socket()) {
        return false;
    }
    s_inited = true;
    return true;
}

static bool peer_same(const struct sockaddr_in *a, const struct sockaddr_in *b)
{
    return a->sin_addr.s_addr == b->sin_addr.s_addr && a->sin_port == b->sin_port;
}

void nya_wifi_poll(void)
{
    uint8_t buf[64];

    if (!s_inited) {
        return;
    }
    if (s_sta_retry) {
        const int64_t now = esp_timer_get_time();
        if (s_last_sta_retry_us == 0 || now - s_last_sta_retry_us > 2000000) {
            s_last_sta_retry_us = now;
            s_sta_retry = false;
            esp_wifi_connect();
        }
    }
    if (s_sock >= 0) {
        for (;;) {
            struct sockaddr_in from;
            socklen_t fromlen = sizeof(from);
            int n = recvfrom(s_sock, buf, sizeof(buf), MSG_DONTWAIT,
                             (struct sockaddr *)&from, &fromlen);
            if (n < 0) {
                break;
            }
            if (n >= 4 && memcmp(buf, "NYA?", 4) == 0) {
                if (!s_peer_valid || !peer_same(&from, &s_peer)) {
                    ESP_LOGI(TAG, "stream peer registered (udp port %u)",
                             (unsigned)ntohs(from.sin_port));
                }
                s_peer = from;
                s_peer_valid = true;
                s_peer_last_us = esp_timer_get_time();
            }
        }
    }
    if (s_peer_valid && esp_timer_get_time() - s_peer_last_us > NYA_PEER_TIMEOUT_US) {
        s_peer_valid = false;
        ESP_LOGI(TAG, "stream peer timed out");
    }
}

bool nya_wifi_peer_ready(void)
{
    return s_inited && s_peer_valid;
}

/* Copies the part of `src` (located at logical offset src_base in the frame
 * stream) that falls into the chunk [chunk_off, chunk_off + chunk_len). */
static void copy_segment(uint8_t *dst, size_t chunk_off, size_t chunk_len,
                         const uint8_t *src, size_t src_len, size_t src_base)
{
    const size_t seg_start = src_base;
    const size_t seg_end = src_base + src_len;
    const size_t chunk_end = chunk_off + chunk_len;
    const size_t a = chunk_off > seg_start ? chunk_off : seg_start;
    const size_t b = chunk_end < seg_end ? chunk_end : seg_end;

    if (src != NULL && b > a) {
        memcpy(dst + (a - chunk_off), src + (a - seg_start), b - a);
    }
}

bool nya_wifi_send_frame(uint32_t frame_id,
                         const void *header, size_t header_len,
                         const void *frame, size_t frame_len,
                         const void *tail, size_t tail_len)
{
    const uint8_t *h = (const uint8_t *)header;
    const uint8_t *f = (const uint8_t *)frame;
    const uint8_t *t = (const uint8_t *)tail;
    const size_t total = header_len + frame_len + tail_len;
    const uint16_t chunk_count =
        (uint16_t)((total + NYA_UDP_CHUNK_SIZE - 1u) / NYA_UDP_CHUNK_SIZE);
    uint8_t dgram[16u + NYA_UDP_CHUNK_SIZE];
    bool ok = true;

    if (!nya_wifi_peer_ready() || total == 0u || chunk_count == 0u) {
        return false;
    }
    for (uint16_t idx = 0u; idx < chunk_count; ++idx) {
        const size_t off = (size_t)idx * NYA_UDP_CHUNK_SIZE;
        size_t len = total - off;
        int n;

        if (len > NYA_UDP_CHUNK_SIZE) {
            len = NYA_UDP_CHUNK_SIZE;
        }
        memcpy(dgram, "NYU1", 4);
        put_le32(dgram + 4, frame_id);
        put_le16(dgram + 8, idx);
        put_le16(dgram + 10, chunk_count);
        put_le16(dgram + 12, (uint16_t)len);
        put_le16(dgram + 14, 0u);
        memset(dgram + 16, 0, len);
        copy_segment(dgram + 16, off, len, h, header_len, 0u);
        copy_segment(dgram + 16, off, len, f, frame_len, header_len);
        copy_segment(dgram + 16, off, len, t, tail_len, header_len + frame_len);

        {
            const int64_t start = esp_timer_get_time();
            bool sent = false;
            int last_errno = 0;
            while (esp_timer_get_time() - start < 50000) {
                n = sendto(s_sock, dgram, (int)(16u + len), 0,
                           (struct sockaddr *)&s_peer, sizeof(s_peer));
                if (n >= 0) {
                    sent = true;
                    break;
                }
                last_errno = errno;
                if (last_errno != EAGAIN && last_errno != EWOULDBLOCK &&
                    last_errno != ENOMEM) {
                    break;
                }
                esp_rom_delay_us(500);
            }
            if (!sent) {
                ESP_LOGW(TAG, "udp chunk %u/%u failed errno=%d", (unsigned)idx,
                         (unsigned)chunk_count, last_errno);
                ok = false;
                break;
            }
            /* Pace chunks to the Wi-Fi link so TX buffers don't overflow. */
            esp_rom_delay_us(1500);
        }
    }
    return ok;
}

const char *nya_wifi_sta_ip(void)
{
    return s_sta_ip;
}

const char *nya_wifi_ap_ip(void)
{
    return s_ap_ip;
}
