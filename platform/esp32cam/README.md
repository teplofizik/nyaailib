# NyaAILib ESP32-CAM demo (M4)

Standalone PlatformIO / ESP-IDF 5.5 firmware for **AI-Thinker ESP32-CAM**:

```
OV2640 RGB565 160x120 -> centre-crop 3:2 -> box downsample + BT.601 -> 36x24 YUV u8
  -> vision_36x24 (line + 3x3 zones)                -> vision.zone{i}.interest/size
  -> sensor_affect (7 slots + 7 masks; all missing) -> sensor.*
  -> default_psyche (preset)                        -> fear/pain/comfort/energy/interest/boredom
  -> JSON line over UART0 @ 115200 (~5 Hz)
```

Camera pins, sensor settings and the idea are taken from
`G:\Projects\NyaAIPhyToolset\firmware\esp32\lib\nyaphy\src\camera.cpp`
(the same PlatformIO ESP-IDF 5.5 / `espressif/esp32-camera` 2.2.0 setup).
Differences from that firmware's camera driver: **RGB565 QQVGA (160x120)**
instead of JPEG VGA (no JPEG decode on device), 1 frame buffer in DRAM, and a
fallback to RGB565 96x96 if QQVGA init fails. PSRAM is not required.

## Build / flash / monitor

PlatformIO is installed in the user profile (not on PATH in this environment):

```powershell
$pio = "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe"
cd F:\SOFT\NyaAILib\platform\esp32cam

& $pio run -e esp32cam                 # build
& $pio run -e esp32cam -t upload       # flash (use --upload-port COMx if needed)
& $pio run -e esp32cam -t monitor      # serial monitor, 115200
```

Build result (verified with the local toolchain, ESP-IDF 5.5, CPU 240 MHz):

| Resource | Used |
|---|---|
| Flash image (`firmware.bin`) | ~931 KB with Wi-Fi stack (29.6% of 3 MB app partition) |
| Static RAM reported by PlatformIO | 52 104 bytes (15.9% of 327 680) with Wi-Fi/esp_netif |
| Inference task stack | 16 KB (`NYA_TASK_STACK`) |
| Runtime arenas | vision 6 048 B + sensor 64 B + psyche state/channels ~0.5 KB |
| Model weights | ~8.3 KB vision + sensor + psyche block tables (in flash `const`) |

The ESP-IDF build reports no warnings for the adapter or models.

### Wi-Fi stream for the test bench (`tools/nya_bench.py`)

The board connects as a **STA** to `NYA_WIFI_STA_SSID`/`NYA_WIFI_STA_PASS`
(defaults `Nyahaha5` / `FFAAFFAAFFNYA`, same lab network as NyaAIPhyToolset),
so a PC on the same LAN reaches it via the STA IP printed at boot
(`nya_wifi: STA got IP: 192.168.1.197`) and in the UART JSON `"wifi"` field.
Override credentials at build time, e.g. in `platformio.ini`:
`-DNYA_WIFI_STA_SSID=\"MyWiFi\" -DNYA_WIFI_STA_PASS=\"secret\"`.

- **Transport**: UDP port 3333. The host sends `NYA?` probes (~5 Hz); the
  device remembers the sender and streams real camera frames as 1400-byte
  chunks (`NYU1` header: frame_id, chunk_idx, chunk_count, len) reassembled by
  the host into a `NYW1` packet: 64-byte header + **RGB565 160×120 frame**
  (38.4 KB, no JPEG; bytes are MSB-first as delivered by esp32-camera/OV3660)
  + 26-byte device vision output. The host performs the 3:2 crop / box
  downscale / YUV conversion **on the fly** and runs the model locally, while
  comparing its `vision_q` with the device's one bit-exactly. The same
  MSB-first order is used in `src/nya_image.c`, so the on-device model also
  sees correct colours (`tools/nya_bench.py` shows the clean camera frame by
  default; the overlay checkbox draws the crop/zone/line annotation on it).
- **Pacing**: chunks are spaced ~1.5 ms (Wi-Fi TX buffer limit); complete
  frames arrive at ~6.5 frames/s with occasional dropped frames (seq gaps).
  Host/device vision outputs matched bit-exactly on all received frames.
- **STA-only by default**: APSTA (softAP on a different channel than the
  router) caused 0.5–1 s latency and UDP TX failures, so `NYA_WIFI_ENABLE_AP`
  defaults to `0`. Define it to `1` for an optional `NyaCam` softAP
  (`nyacam1234`, 192.168.4.1) when there is no router.

### Live run (AI-Thinker ESP32-CAM, OV3660, Wi-Fi STA)

Flashed and measured on the board (sensor detected as **OV3660**, 160×120
RGB565; the same `esp32-camera` driver supports it):

| Metric | Measured |
|---|---|
| Camera | OV3660, 160×120 RGB565, 1 FB in DRAM (38.4 KB) |
| `cap_ms` (capture + RGB565→YUV) | ~3 ms steady (warm-up 20–75 ms) |
| `vis_ms` (`vision_36x24`, reference C kernels) | ≈ 23 ms |
| `psy_ms` (sensor + psyche step) | ≈ 1 ms |
| Loop rate | ≈ 9–11 FPS (paced by `NYA_LOOP_HZ=10`) |
| Free heap | ≈ 115 KB after Wi-Fi init; ≈ 63 KB while streaming (≈51 KB Wi-Fi TX buffers) |
| Boot | camera/psyche/Wi-Fi init succeeds, UART JSON at ~5 Hz |

Note: on a real camera scene the synthetic-trained model needs the planned
real-frame calibration/fine-tune (zone scores and line colour scores react to
exposure/texture), but the full on-device pipeline, timing and transport work.

## Files

```
src/main.c          app_main + inference task (10 Hz loop, timing, JSON report)
src/nya_camera.c/h  camera init/capture (pins from NyaAIPhyToolset camera.cpp)
src/nya_image.c/h   RGB565 -> 36x24 Y,Cb,Cr (pure C, host-tested)
src/nya_sensors.c/h 7-slot sensor adapter + packing to 14 u8 (host-tested)
src/nya_wifi.c/h    Wi-Fi STA + UDP stream (NYU1 chunks -> NYW1 packets)
components/nyailib/ NyaAILib C core + psyche, built as an IDF component
src/idf_component.yml  dependency: espressif/esp32-camera
```

The NyaAILib sources and generated models are used in place from the repo
root (`../../src`, `../../include`, `../../models/...`).

## UART output

Startup logs (`ESP_LOGI`, tag `nya_cam`) show camera sensor/resolution, model
MACs/arenas and free heap. Then every `NYA_REPORT_EVERY` frames (~5 Hz) a
single-line JSON is printed:

```
NYA {"t_ms":12345,"fps":9.9,"cap_ms":3.0,"vis_ms":23.0,"psy_ms":1.0,"heap":114828,
"preset":"neutral","wifi":"192.168.1.197","line":{"p":0.15,"o":0.05,"c":"red"},
"aff":{"fear":0.171,"pain":0.000,"comfort":0.966,"energy":0.465,"interest":0.200,"boredom":0.080},
"zones":[0.13,0.05,...,0.86,0.23]}
```

- `line.p` = line present probability, `line.o` = offset in [-1, 1],
  `line.c` = best colour score (`black|white|red|green|blue|yellow`).
- `zones` = 9 zones interleaved `[interest0, size0, ..., interest8, size8]`
  (zone = row*3 + col, row-major; zone 4 = centre).
- `cap_ms` = capture + RGB565→YUV, `vis_ms` = vision model,
  `psy_ms` = sensor model + psyche step; `fps` is measured on the device.

Example filtering from PowerShell: `& $pio run -t monitor | Select-String '^NYA '`.

## Presets / tunables

Compile-time in `src/main.c`:

| Macro | Meaning |
|---|---|
| `NYA_DEMO_PRESET_INDEX` | `0 neutral`, `1 brave`, `2 coward`, `3 curious`, `4 sensitive`, `5 stoic` |
| `NYA_LOOP_HZ` | target loop rate (default 10) |
| `NYA_REPORT_EVERY` | JSON report period in frames (default 2) |
| `NYA_TASK_STACK` | inference task stack (default 16384) |

Change a macro, rebuild and flash. Traits themselves are available at runtime
through `nya_psyche_set_trait()` / `nya_psyche_apply_preset()`, so a future
UART/ROS2 command can switch character without recompiling.

## Sensors

On the bare ESP32-CAM demo board there are no battery/temperature/IMU sensors.
`nya_sensors_read()` is a **weak** stub that reports all 7 slots missing;
`sensor_affect` then outputs neutral `energy ≈ 0.5` and near-zero
`cold/hot/pain/discomfort`, while vision still drives zones, fear and
interest. To connect real sensors, define your own (non-weak)
`nya_sensors_read(float values[7], uint8_t mask[7])` in another source file:

slots = `battery, temperature, tilt, upside_down, shake, impact, freefall`
(normalized to 0..1; mask 0 = missing). Also fill
`raw.tilt` / `raw.freefall` psyche channels in `src/main.c` if an IMU is
attached. See `tools/nya/sensor_teacher.py` for slot definitions.

## Host verification

`tests/test_esp32cam_adapter.c` (run by CTest as `m4_adapter`) checks the pure-C
adapter helpers against golden data from `tools/gen_m4_fixture.py`:
- RGB565 → 36×24 YUV with 3:2 centre crop and box averaging, bit-exact for
  64×48, 96×64 random, 48×36 crop and 36×24 identity images;
- sensor packing (values ×255, mask bytes 255/0, missing values forced to 0).

## Notes / limitations

- Inference uses the reference C kernels: correctness is verified, raw speed
  on ESP32 is **not yet optimized** (M6 will add Xtensa/ESP-NN kernels). The
  `vis_ms`/`fps` fields in the JSON are there to measure the real board; if
  the loop is slower than `NYA_LOOP_HZ`, FPS drops accordingly and `dt` passed
  to the psyche is measured (clamped 0.03..0.5 s).
- Model colour/geometry was trained on synthetic full-range BT.601 YUV. Real
  OV2640 frames (auto exposure, white balance, lens) may need a quick
  calibration/fine-tune on device frames.
- Transport: UART JSON (115200) + Wi-Fi UDP RGB565 stream for the desktop test
  bench (`python tools/nya_bench.py --esp32 <STA_IP>:3333`). To integrate into
  the full NyaAIPhyToolset firmware (Wi-Fi/web/OTA), add
  `components/nyailib`, the model `.c` files and
  `nya_image.c`/`nya_sensors.c` as a component, keep its `camera.cpp` for
  `/api/v1/camera`, and capture RGB565 QQVGA for the inference task (or share
  frames through a queue).
