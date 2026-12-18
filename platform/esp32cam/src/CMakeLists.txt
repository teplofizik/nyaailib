set(NYA_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")

idf_component_register(
    SRCS
        "main.c"
        "nya_camera.c"
        "nya_image.c"
        "nya_sensors.c"
        "nya_wifi.c"
        "${NYA_ROOT}/models/vision/vision_36x24.c"
        "${NYA_ROOT}/models/sensor/sensor_affect.c"
        "${NYA_ROOT}/models/psyche/default_psyche.c"
    INCLUDE_DIRS
        "."
        "${NYA_ROOT}/models/vision"
        "${NYA_ROOT}/models/sensor"
        "${NYA_ROOT}/models/psyche"
    REQUIRES
        nyailib
        espressif__esp32-camera
        esp_wifi
        esp_netif
        esp_event
        lwip
        nvs_flash
)
