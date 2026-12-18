set(NYA_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../..")

idf_component_register(
    SRCS
        "${NYA_ROOT}/src/core/status.c"
        "${NYA_ROOT}/src/core/tensor.c"
        "${NYA_ROOT}/src/core/model.c"
        "${NYA_ROOT}/src/core/backend.c"
        "${NYA_ROOT}/src/core/dense_ref.c"
        "${NYA_ROOT}/src/core/activation_ref.c"
        "${NYA_ROOT}/src/core/conv_ref.c"
        "${NYA_ROOT}/src/core/tensor_ops_ref.c"
        "${NYA_ROOT}/src/psyche/psyche.c"
    INCLUDE_DIRS
        "${NYA_ROOT}/include"
)
