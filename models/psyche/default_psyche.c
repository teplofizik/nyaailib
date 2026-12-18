#include <stdint.h>

#include "nya/psyche.h"
#include "default_psyche.h"

static const nya_trait_t default_psyche_traits[4] = {
    { .name = "bravery", .channel = 25u, .default_value = 0.5f, .min_value = 0.0f, .max_value = 1.0f },
    { .name = "curiosity", .channel = 26u, .default_value = 0.5f, .min_value = 0.0f, .max_value = 1.0f },
    { .name = "pain_tolerance", .channel = 27u, .default_value = 0.5f, .min_value = 0.0f, .max_value = 1.0f },
    { .name = "sensitivity", .channel = 28u, .default_value = 0.5f, .min_value = 0.0f, .max_value = 1.0f }
};

static const float default_psyche_preset_neutral[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
static const float default_psyche_preset_brave[4] = { 0.899999976f, 0.5f, 0.800000012f, 0.449999988f };
static const float default_psyche_preset_coward[4] = { 0.100000001f, 0.400000006f, 0.400000006f, 0.800000012f };
static const float default_psyche_preset_curious[4] = { 0.550000012f, 0.949999988f, 0.5f, 0.5f };
static const float default_psyche_preset_sensitive[4] = { 0.300000012f, 0.449999988f, 0.25f, 0.899999976f };
static const float default_psyche_preset_stoic[4] = { 0.800000012f, 0.300000012f, 0.949999988f, 0.200000003f };
const nya_preset_t nya_psyche_default_psyche_presets[NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_COUNT] = {
    { .name = "neutral", .values = default_psyche_preset_neutral },
    { .name = "brave", .values = default_psyche_preset_brave },
    { .name = "coward", .values = default_psyche_preset_coward },
    { .name = "curious", .values = default_psyche_preset_curious },
    { .name = "sensitive", .values = default_psyche_preset_sensitive },
    { .name = "stoic", .values = default_psyche_preset_stoic }
};

static const nya_block_t default_psyche_blocks[68] = {
    { .type = NYA_BLOCK_LINEAR, .input_count = 1u, .inputs = { 25u }, .output_count = 1u, .outputs = { 29u }, .weights = { -0.800000012f }, .p0 = 1.25f },
    { .type = NYA_BLOCK_LINEAR, .input_count = 1u, .inputs = { 26u }, .output_count = 1u, .outputs = { 30u }, .weights = { 1.0f }, .p0 = 0.5f },
    { .type = NYA_BLOCK_LINEAR, .input_count = 1u, .inputs = { 27u }, .output_count = 1u, .outputs = { 31u }, .weights = { -0.899999976f }, .p0 = 1.29999995f },
    { .type = NYA_BLOCK_LINEAR, .input_count = 1u, .inputs = { 28u }, .output_count = 1u, .outputs = { 32u }, .weights = { 1.0f }, .p0 = 0.5f },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 8u }, .output_count = 1u, .outputs = { 33u }, .p0 = 0.400000006f, .state_offset = 0u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 10u }, .output_count = 1u, .outputs = { 34u }, .p0 = 0.400000006f, .state_offset = 2u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 12u }, .output_count = 1u, .outputs = { 35u }, .p0 = 0.400000006f, .state_offset = 4u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 14u }, .output_count = 1u, .outputs = { 36u }, .p0 = 0.400000006f, .state_offset = 6u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 16u }, .output_count = 1u, .outputs = { 37u }, .p0 = 0.400000006f, .state_offset = 8u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 18u }, .output_count = 1u, .outputs = { 38u }, .p0 = 0.400000006f, .state_offset = 10u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 20u }, .output_count = 1u, .outputs = { 39u }, .p0 = 0.400000006f, .state_offset = 12u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 22u }, .output_count = 1u, .outputs = { 40u }, .p0 = 0.400000006f, .state_offset = 14u, .state_size = 2u },
    { .type = NYA_BLOCK_DERIVATIVE, .input_count = 1u, .inputs = { 24u }, .output_count = 1u, .outputs = { 41u }, .p0 = 0.400000006f, .state_offset = 16u, .state_size = 2u },
    { .type = NYA_BLOCK_MAX, .input_count = 8u, .inputs = { 33u, 34u, 35u, 36u, 37u, 38u, 39u, 40u }, .output_count = 1u, .outputs = { 42u } },
    { .type = NYA_BLOCK_MAX, .input_count = 2u, .inputs = { 42u, 41u }, .output_count = 1u, .outputs = { 43u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 43u }, .output_count = 1u, .outputs = { 44u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_THRESHOLD, .input_count = 1u, .inputs = { 5u }, .output_count = 1u, .outputs = { 45u }, .p0 = 0.550000012f, .p1 = 0.25f },
    { .type = NYA_BLOCK_MAX, .input_count = 3u, .inputs = { 44u, 6u, 45u }, .output_count = 1u, .outputs = { 46u } },
    { .type = NYA_BLOCK_LINEAR, .input_count = 3u, .inputs = { 46u, 3u, 4u }, .output_count = 1u, .outputs = { 47u }, .weights = { 1.0f, 0.600000024f, 0.5f }, .p0 = 0.0f },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 47u }, .output_count = 1u, .outputs = { 48u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 48u, 29u }, .output_count = 1u, .outputs = { 49u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 49u }, .output_count = 1u, .outputs = { 50u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LEAKY, .input_count = 1u, .inputs = { 50u }, .output_count = 1u, .outputs = { 51u }, .p0 = 0.25f, .p1 = 2.5f, .state_offset = 18u, .state_size = 1u },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 3u, 31u }, .output_count = 1u, .outputs = { 52u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 52u }, .output_count = 1u, .outputs = { 53u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LEAKY, .input_count = 1u, .inputs = { 53u }, .output_count = 1u, .outputs = { 54u }, .p0 = 0.0799999982f, .p1 = 1.5f, .state_offset = 19u, .state_size = 1u },
    { .type = NYA_BLOCK_MAX, .input_count = 2u, .inputs = { 0u, 1u }, .output_count = 1u, .outputs = { 55u } },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 55u, 32u }, .output_count = 1u, .outputs = { 56u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 56u }, .output_count = 1u, .outputs = { 57u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LINEAR, .input_count = 4u, .inputs = { 57u, 4u, 54u, 51u }, .output_count = 1u, .outputs = { 58u }, .weights = { -0.800000012f, -0.400000006f, -0.400000006f, -0.200000003f }, .p0 = 1.0f },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 58u }, .output_count = 1u, .outputs = { 59u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LINEAR, .input_count = 3u, .inputs = { 51u, 54u, 4u }, .output_count = 1u, .outputs = { 60u }, .weights = { 0.400000006f, 0.600000024f, 0.300000012f }, .p0 = 0.0f },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 60u }, .output_count = 1u, .outputs = { 61u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LEAKY, .input_count = 1u, .inputs = { 61u }, .output_count = 1u, .outputs = { 62u }, .p0 = 6.0f, .p1 = 20.0f, .state_offset = 20u, .state_size = 1u },
    { .type = NYA_BLOCK_LINEAR, .input_count = 2u, .inputs = { 2u, 62u }, .output_count = 1u, .outputs = { 63u }, .weights = { 1.0f, -0.400000006f }, .p0 = 0.0f },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 63u }, .output_count = 1u, .outputs = { 64u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 7u }, .output_count = 1u, .outputs = { 65u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 21u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 9u }, .output_count = 1u, .outputs = { 66u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 22u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 11u }, .output_count = 1u, .outputs = { 67u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 23u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 13u }, .output_count = 1u, .outputs = { 68u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 24u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 15u }, .output_count = 1u, .outputs = { 69u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 25u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 17u }, .output_count = 1u, .outputs = { 70u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 26u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 19u }, .output_count = 1u, .outputs = { 71u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 27u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 21u }, .output_count = 1u, .outputs = { 72u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 28u, .state_size = 1u },
    { .type = NYA_BLOCK_HABITUATION, .input_count = 1u, .inputs = { 23u }, .output_count = 1u, .outputs = { 73u }, .p0 = 4.0f, .p1 = 3.0f, .state_offset = 29u, .state_size = 1u },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 65u, 30u }, .output_count = 1u, .outputs = { 74u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 74u }, .output_count = 1u, .outputs = { 75u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 66u, 30u }, .output_count = 1u, .outputs = { 76u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 76u }, .output_count = 1u, .outputs = { 77u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 67u, 30u }, .output_count = 1u, .outputs = { 78u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 78u }, .output_count = 1u, .outputs = { 79u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 68u, 30u }, .output_count = 1u, .outputs = { 80u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 80u }, .output_count = 1u, .outputs = { 81u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 69u, 30u }, .output_count = 1u, .outputs = { 82u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 82u }, .output_count = 1u, .outputs = { 83u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 70u, 30u }, .output_count = 1u, .outputs = { 84u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 84u }, .output_count = 1u, .outputs = { 85u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 71u, 30u }, .output_count = 1u, .outputs = { 86u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 86u }, .output_count = 1u, .outputs = { 87u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 72u, 30u }, .output_count = 1u, .outputs = { 88u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 88u }, .output_count = 1u, .outputs = { 89u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_PRODUCT, .input_count = 2u, .inputs = { 73u, 30u }, .output_count = 1u, .outputs = { 90u } },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 90u }, .output_count = 1u, .outputs = { 91u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_MAX, .input_count = 8u, .inputs = { 75u, 77u, 79u, 81u, 83u, 85u, 87u, 89u }, .output_count = 1u, .outputs = { 92u } },
    { .type = NYA_BLOCK_MAX, .input_count = 2u, .inputs = { 92u, 91u }, .output_count = 1u, .outputs = { 93u } },
    { .type = NYA_BLOCK_LINEAR, .input_count = 1u, .inputs = { 93u }, .output_count = 1u, .outputs = { 94u }, .weights = { -2.0f }, .p0 = 1.0f },
    { .type = NYA_BLOCK_CLAMP, .input_count = 1u, .inputs = { 94u }, .output_count = 1u, .outputs = { 95u }, .p0 = 0.0f, .p1 = 1.0f },
    { .type = NYA_BLOCK_LEAKY, .input_count = 1u, .inputs = { 95u }, .output_count = 1u, .outputs = { 96u }, .p0 = 8.0f, .p1 = 0.600000024f, .state_offset = 30u, .state_size = 1u }
};

const nya_psyche_t nya_psyche_default_psyche = {
    .name = "default_psyche",
    .version = NYA_PSYCHE_VERSION,
    .channel_count = 97u,
    .trait_count = 4u,
    .traits = default_psyche_traits,
    .block_count = 68u,
    .blocks = default_psyche_blocks,
    .state_size = 31u,
    .nn_arena_bytes = 0u,
};
