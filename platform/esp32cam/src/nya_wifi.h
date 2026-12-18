#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Wi-Fi AP+STA + UDP frame streamer for the test bench (tools/nya_bench.py).
 *  - softAP: NYA_WIFI_AP_SSID / NYA_WIFI_AP_PASS, default 192.168.4.1
 *  - STA:    NYA_WIFI_STA_SSID / NYA_WIFI_STA_PASS (retries in background)
 *  - UDP socket on NYA_UDP_PORT (3333).
 *
 * Protocol:
 *   host -> ESP32: "NYA?" probe (registers the host address; repeat ~5 Hz)
 *   ESP32 -> host: UDP datagrams, 16-byte header:
 *       "NYU1", u32 frame_id, u16 chunk_idx, u16 chunk_count,
 *       u16 chunk_len, u16 reserved, then chunk_len bytes of a virtual stream:
 *       [64-byte NYW1 header][RGB565 frame][26-byte vision output]
 */
bool nya_wifi_init(void);
void nya_wifi_poll(void);
bool nya_wifi_peer_ready(void);

/* Sends one frame as numbered UDP chunks. header/frame/tail are concatenated
 * logically (no 38 KB copy). */
bool nya_wifi_send_frame(uint32_t frame_id,
                         const void *header, size_t header_len,
                         const void *frame, size_t frame_len,
                         const void *tail, size_t tail_len);

const char *nya_wifi_sta_ip(void);
const char *nya_wifi_ap_ip(void);
