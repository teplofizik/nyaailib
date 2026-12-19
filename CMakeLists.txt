cmake_minimum_required(VERSION 3.16)
project(nya C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

function(nya_set_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

add_library(nya STATIC
  src/core/status.c
  src/core/tensor.c
  src/core/model.c
  src/core/backend.c
  src/core/dense_ref.c
  src/core/activation_ref.c
  src/core/conv_ref.c
  src/core/tensor_ops_ref.c
  src/core/color.c
  src/psyche/psyche.c
)
target_include_directories(nya PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
nya_set_warnings(nya)

set(NYA_PY_FILES
  tools/nya/__init__.py
  tools/nya/compiler.py
  tools/nya/errors.py
  tools/nya/export_c.py
  tools/nya/graph_model.py
  tools/nya/luts.py
  tools/nya/color.py
  tools/nya/color_head.py
  tools/nya/multiline.py
  tools/nya/model_io.py
  tools/nya/pipeline.py
  tools/nya/psyche.py
  tools/nya/psyche_export.py
  tools/nya/quant.py
  tools/nya/scenarios.py
  tools/nya/scenes.py
  tools/nya/sensor_teacher.py
  tools/nya/spec.py
  tools/nya/vision.py
)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_core tests/test_core.c)
  target_link_libraries(test_core PRIVATE nya)
  nya_set_warnings(test_core)
  add_test(NAME core COMMAND test_core)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    # ---- M1 fixtures: Dense/activation models + golden vectors ------------
    set(NYA_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
    add_custom_command(
      OUTPUT
        ${NYA_GEN_DIR}/m1_chain.c
        ${NYA_GEN_DIR}/m1_chain.h
        ${NYA_GEN_DIR}/m1_s8io.c
        ${NYA_GEN_DIR}/m1_s8io.h
        ${NYA_GEN_DIR}/m1_golden.h
      COMMAND ${CMAKE_COMMAND} -E make_directory ${NYA_GEN_DIR}
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_m1_fixture.py
              --out-dir ${NYA_GEN_DIR}
      DEPENDS tools/gen_m1_fixture.py ${NYA_PY_FILES}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      VERBATIM
    )

    add_executable(test_fixture
      tests/test_fixture.c
      ${NYA_GEN_DIR}/m1_chain.c
      ${NYA_GEN_DIR}/m1_s8io.c
    )
    target_include_directories(test_fixture PRIVATE ${NYA_GEN_DIR})
    target_link_libraries(test_fixture PRIVATE nya)
    nya_set_warnings(test_fixture)
    add_test(NAME fixture COMMAND test_fixture)

    # ---- M2 fixtures: psyche showcase + end-to-end pipeline golden --------
    set(NYA_M2_DIR ${CMAKE_CURRENT_BINARY_DIR}/m2_generated)
    add_custom_command(
      OUTPUT
        ${NYA_M2_DIR}/m2_nn.c
        ${NYA_M2_DIR}/m2_nn.h
        ${NYA_M2_DIR}/psyche_showcase.c
        ${NYA_M2_DIR}/psyche_showcase.h
        ${NYA_M2_DIR}/default_psyche.c
        ${NYA_M2_DIR}/default_psyche.h
        ${NYA_M2_DIR}/m2_showcase_golden.h
        ${NYA_M2_DIR}/m2_pipeline_golden.h
      COMMAND ${CMAKE_COMMAND} -E make_directory ${NYA_M2_DIR}
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_m2_fixture.py
              --out-dir ${NYA_M2_DIR}
      DEPENDS
        tools/gen_m2_fixture.py
        tools/default_psyche.py
        ${NYA_PY_FILES}
        models/sensor/sensor_affect_spec.npz
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      VERBATIM
    )

    add_executable(test_psyche
      tests/test_psyche.c
      ${NYA_M2_DIR}/psyche_showcase.c
      ${NYA_M2_DIR}/m2_nn.c
    )
    target_include_directories(test_psyche PRIVATE ${NYA_M2_DIR})
    target_link_libraries(test_psyche PRIVATE nya)
    nya_set_warnings(test_psyche)
    add_test(NAME psyche COMMAND test_psyche)

    add_executable(test_m2_pipeline
      tests/test_m2_pipeline.c
      ${NYA_M2_DIR}/default_psyche.c
      models/sensor/sensor_affect.c
    )
    target_include_directories(test_m2_pipeline PRIVATE
      ${NYA_M2_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/models/sensor
    )
    target_link_libraries(test_m2_pipeline PRIVATE nya)
    nya_set_warnings(test_m2_pipeline)
    add_test(NAME m2_pipeline COMMAND test_m2_pipeline)

    # ---- M3 fixtures: vision golden + vision -> default_psyche ------------
    set(NYA_M3_DIR ${CMAKE_CURRENT_BINARY_DIR}/m3_generated)
    add_custom_command(
      OUTPUT ${NYA_M3_DIR}/m3_golden.h
      COMMAND ${CMAKE_COMMAND} -E make_directory ${NYA_M3_DIR}
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_m3_fixture.py
              --out-dir ${NYA_M3_DIR}
      DEPENDS
        tools/gen_m3_fixture.py
        tools/default_psyche.py
        ${NYA_PY_FILES}
        models/vision/vision_36x24_spec.npz
        models/sensor/sensor_affect_spec.npz
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      VERBATIM
    )

    add_executable(test_m3_vision
      tests/test_m3_vision.c
      ${NYA_M3_DIR}/m3_golden.h
      models/vision/vision_36x24.c
      models/vision/vision_72x48.c
      models/sensor/sensor_affect.c
      ${NYA_M2_DIR}/default_psyche.c
    )
    target_include_directories(test_m3_vision PRIVATE
      ${NYA_M3_DIR}
      ${NYA_M2_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/models/vision
      ${CMAKE_CURRENT_SOURCE_DIR}/models/sensor
    )
    target_link_libraries(test_m3_vision PRIVATE nya)
    nya_set_warnings(test_m3_vision)
    add_test(NAME m3_vision COMMAND test_m3_vision)

    # ---- M4 fixtures: ESP32-CAM adapter helpers (host-testable) -----------
    set(NYA_M4_DIR ${CMAKE_CURRENT_BINARY_DIR}/m4_generated)
    add_custom_command(
      OUTPUT ${NYA_M4_DIR}/m4_adapter_golden.h
      COMMAND ${CMAKE_COMMAND} -E make_directory ${NYA_M4_DIR}
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_m4_fixture.py
              --out-dir ${NYA_M4_DIR}
      DEPENDS tools/gen_m4_fixture.py
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      VERBATIM
    )
    add_executable(test_esp32cam_adapter
      tests/test_esp32cam_adapter.c
      ${NYA_M4_DIR}/m4_adapter_golden.h
      platform/esp32cam/src/nya_image.c
      platform/esp32cam/src/nya_sensors.c
    )
    target_include_directories(test_esp32cam_adapter PRIVATE
      ${NYA_M4_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/platform/esp32cam/src
    )
    nya_set_warnings(test_esp32cam_adapter)
    add_test(NAME m4_adapter COMMAND test_esp32cam_adapter)

    add_test(
      NAME python
      COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/tools -q
    )
  else()
    message(WARNING "Python3 not found: fixture and python tests are skipped")
  endif()
endif()
