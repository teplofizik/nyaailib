#include <math.h>
#include <stdio.h>
#include <string.h>

#include "default_psyche.h"
#include "m2_pipeline_golden.h"
#include "nya/nya.h"
#include "sensor_affect.h"

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#if defined(_MSC_VER)
#define TEST_ALIGN16 __declspec(align(16))
#else
#define TEST_ALIGN16 __attribute__((aligned(16)))
#endif

static TEST_ALIGN16 unsigned char
    g_sensor_arena[NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES > 0u
                       ? NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES
                       : 1u];

typedef struct summary {
    float max_fear;
    float max_pain;
    float min_comfort;
    float max_interest;
} summary_t;

static const uint16_t g_zone_interest_ids[9] = {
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

static const uint16_t g_zone_size_ids[9] = {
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

/*
 * Runs the full tick pipeline: sensor_affect model -> channels -> default
 * psyche. Sensor output bytes are always compared to golden; psyche output
 * channels are compared when check_expected is non-zero.
 */
static int run_case(uint32_t steps, float dt,
                    const uint8_t (*sensor_in)[M2_PIPELINE_SENSOR_INPUT_COUNT],
                    const uint8_t (*sensor_out)[M2_PIPELINE_SENSOR_OUTPUT_COUNT],
                    const float *raw_tilt, const float *raw_freefall,
                    const float (*zone_interest)[9], const float (*zone_size)[9],
                    const float (*expected)[M2_PIPELINE_CHANNEL_COUNT],
                    int check_expected, uint16_t preset_index, summary_t *out_summary)
{
    const nya_psyche_t *p = &nya_psyche_default_psyche;
    const nya_model_t *sm = &nya_model_sensor_affect;
    const nya_tensor_t *out_t = &sm->tensors[sm->output];
    float state[NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT];
    float ch[NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT];
    summary_t sum = {0.0f, 0.0f, 1.0f, 0.0f};

    if (nya_psyche_init(p, state, ch) != NYA_OK) {
        fprintf(stderr, "psyche init failed\n");
        return 0;
    }
    if (nya_psyche_apply_preset(p, ch, &nya_psyche_default_psyche_presets[preset_index]) !=
        NYA_OK) {
        fprintf(stderr, "apply_preset failed\n");
        return 0;
    }

    for (uint32_t t = 0u; t < steps; ++t) {
        uint8_t qout[M2_PIPELINE_SENSOR_OUTPUT_COUNT];
        float sense[M2_PIPELINE_SENSOR_OUTPUT_COUNT];
        nya_status_t st;

        st = nya_model_run(sm, NULL, g_sensor_arena, (uint32_t)sizeof(g_sensor_arena),
                           sensor_in[t], qout);
        if (st != NYA_OK) {
            fprintf(stderr, "sensor model run failed: %s\n", nya_status_str(st));
            return 0;
        }
        if (memcmp(qout, sensor_out[t], sizeof(qout)) != 0) {
            fprintf(stderr, "sensor golden mismatch at step %u\n", (unsigned)t);
            ++g_failures;
        }
        st = nya_dequantize(out_t, qout, M2_PIPELINE_SENSOR_OUTPUT_COUNT, sense);
        if (st != NYA_OK) {
            fprintf(stderr, "sensor dequantize failed: %s\n", nya_status_str(st));
            return 0;
        }
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_COLD] = sense[0];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_HOT] = sense[1];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_ENERGY] = sense[2];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_PAIN] = sense[3];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_DISCOMFORT] = sense[4];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_TILT] = raw_tilt[t];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_FREEFALL] = raw_freefall[t];
        for (uint32_t zi = 0u; zi < 9u; ++zi) {
            ch[g_zone_interest_ids[zi]] = zone_interest[t][zi];
            ch[g_zone_size_ids[zi]] = zone_size[t][zi];
        }

        st = nya_psyche_step(p, state, ch, dt, NULL, NULL, 0u);
        if (st != NYA_OK) {
            fprintf(stderr, "psyche step failed: %s\n", nya_status_str(st));
            return 0;
        }

        {
            const float cur[M2_PIPELINE_CHANNEL_COUNT] = {
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_FEAR],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_PAIN],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_COMFORT],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_ENERGY],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_BOREDOM],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_INTEREST],
            };
            if (cur[0] > sum.max_fear) {
                sum.max_fear = cur[0];
            }
            if (cur[1] > sum.max_pain) {
                sum.max_pain = cur[1];
            }
            if (cur[2] < sum.min_comfort) {
                sum.min_comfort = cur[2];
            }
            if (cur[5] > sum.max_interest) {
                sum.max_interest = cur[5];
            }
            if (check_expected) {
                for (uint32_t i = 0u; i < M2_PIPELINE_CHANNEL_COUNT; ++i) {
                    if (fabsf(cur[i] - expected[t][i]) > 2e-4f) {
                        fprintf(stderr,
                                "channel mismatch t=%u i=%u got=%f exp=%f\n",
                                (unsigned)t, (unsigned)i, (double)cur[i],
                                (double)expected[t][i]);
                        ++g_failures;
                        return 0;
                    }
                }
            }
        }
    }

    if (out_summary != NULL) {
        *out_summary = sum;
    }
    return 1;
}

static void test_metadata(void)
{
    const nya_psyche_t *p = &nya_psyche_default_psyche;
    const nya_model_t *sm = &nya_model_sensor_affect;
    float state[NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT];
    float ch[NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT];

    CHECK(p->name != NULL && strcmp(p->name, "default_psyche") == 0);
    CHECK(p->channel_count == NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT);
    CHECK(p->state_size == NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT);
    CHECK(p->trait_count == 4u);
    CHECK(p->trait_count == NYA_PSYCHE_DEFAULT_PSYCHE_TRAIT_COUNT);
    CHECK(p->nn_arena_bytes == 0u);
    CHECK(NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_COUNT == 6u);
    CHECK(NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_BRAVE == 1u);
    CHECK(NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_COWARD == 2u);
    CHECK(NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_CURIOUS == 3u);
    CHECK(nya_psyche_find_trait(p, "bravery") ==
          (int)NYA_PSYCHE_DEFAULT_PSYCHE_TRAIT_BRAVERY);
    CHECK(nya_psyche_find_trait(p, "sensitivity") ==
          (int)NYA_PSYCHE_DEFAULT_PSYCHE_TRAIT_SENSITIVITY);
    CHECK(strcmp(nya_psyche_default_psyche_presets[0].name, "neutral") == 0);
    CHECK(strcmp(nya_psyche_default_psyche_presets[1].name, "brave") == 0);

    CHECK(sm->arena_bytes == NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES);
    CHECK(sm->output < sm->tensor_count);
    CHECK(sm->tensors[sm->output].shape[0] == M2_PIPELINE_SENSOR_OUTPUT_COUNT);
    CHECK(sm->tensors[sm->input].shape[0] == M2_PIPELINE_SENSOR_INPUT_COUNT);

    CHECK(nya_psyche_init(p, state, ch) == NYA_OK);
    CHECK(nya_psyche_apply_preset(
              p, ch, &nya_psyche_default_psyche_presets[NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_BRAVE]) ==
          NYA_OK);
    CHECK(fabsf(ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_TRAIT_BRAVERY] - 0.9f) <= 1e-6f);
}

static void test_golden_scenarios(void)
{
    summary_t s;

    CHECK(run_case(M2_SHAKE_AND_TIP_STEPS, M2_SHAKE_AND_TIP_DT,
                   m2_shake_and_tip_sensor_in, m2_shake_and_tip_sensor_out,
                   m2_shake_and_tip_raw_tilt, m2_shake_and_tip_raw_freefall,
                   m2_shake_and_tip_zone_interest, m2_shake_and_tip_zone_size,
                   m2_shake_and_tip_channels, 1,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &s));
    CHECK(s.max_fear > 0.5f);
    CHECK(s.max_pain > 0.2f);
    CHECK(s.min_comfort < 0.7f);

    CHECK(run_case(M2_COLD_DRAIN_STEPS, M2_COLD_DRAIN_DT,
                   m2_cold_drain_sensor_in, m2_cold_drain_sensor_out,
                   m2_cold_drain_raw_tilt, m2_cold_drain_raw_freefall,
                   m2_cold_drain_zone_interest, m2_cold_drain_zone_size,
                   m2_cold_drain_channels, 1,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &s));
    CHECK(s.min_comfort < 0.5f);

    CHECK(run_case(M2_LOOMING_HABITUATION_STEPS, M2_LOOMING_HABITUATION_DT,
                   m2_looming_habituation_sensor_in, m2_looming_habituation_sensor_out,
                   m2_looming_habituation_raw_tilt, m2_looming_habituation_raw_freefall,
                   m2_looming_habituation_zone_interest, m2_looming_habituation_zone_size,
                   m2_looming_habituation_channels, 1,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &s));
    CHECK(s.max_fear > 0.3f);
    CHECK(s.max_interest > 0.7f);
}

static void test_presets(void)
{
    summary_t neutral, other;

    /* shake_and_tip: bravery and pain_tolerance */
    CHECK(run_case(M2_SHAKE_AND_TIP_STEPS, M2_SHAKE_AND_TIP_DT,
                   m2_shake_and_tip_sensor_in, m2_shake_and_tip_sensor_out,
                   m2_shake_and_tip_raw_tilt, m2_shake_and_tip_raw_freefall,
                   m2_shake_and_tip_zone_interest, m2_shake_and_tip_zone_size,
                   m2_shake_and_tip_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &neutral));
    CHECK(run_case(M2_SHAKE_AND_TIP_STEPS, M2_SHAKE_AND_TIP_DT,
                   m2_shake_and_tip_sensor_in, m2_shake_and_tip_sensor_out,
                   m2_shake_and_tip_raw_tilt, m2_shake_and_tip_raw_freefall,
                   m2_shake_and_tip_zone_interest, m2_shake_and_tip_zone_size,
                   m2_shake_and_tip_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_BRAVE, &other));
    CHECK(other.max_fear < neutral.max_fear - 0.05f);

    CHECK(run_case(M2_SHAKE_AND_TIP_STEPS, M2_SHAKE_AND_TIP_DT,
                   m2_shake_and_tip_sensor_in, m2_shake_and_tip_sensor_out,
                   m2_shake_and_tip_raw_tilt, m2_shake_and_tip_raw_freefall,
                   m2_shake_and_tip_zone_interest, m2_shake_and_tip_zone_size,
                   m2_shake_and_tip_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_COWARD, &other));
    CHECK(other.max_fear > neutral.max_fear + 0.05f);

    CHECK(run_case(M2_SHAKE_AND_TIP_STEPS, M2_SHAKE_AND_TIP_DT,
                   m2_shake_and_tip_sensor_in, m2_shake_and_tip_sensor_out,
                   m2_shake_and_tip_raw_tilt, m2_shake_and_tip_raw_freefall,
                   m2_shake_and_tip_zone_interest, m2_shake_and_tip_zone_size,
                   m2_shake_and_tip_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_STOIC, &other));
    CHECK(other.max_pain < neutral.max_pain - 0.05f);

    /* looming: curiosity increases sustained interest */
    CHECK(run_case(M2_LOOMING_HABITUATION_STEPS, M2_LOOMING_HABITUATION_DT,
                   m2_looming_habituation_sensor_in, m2_looming_habituation_sensor_out,
                   m2_looming_habituation_raw_tilt, m2_looming_habituation_raw_freefall,
                   m2_looming_habituation_zone_interest, m2_looming_habituation_zone_size,
                   m2_looming_habituation_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &neutral));
    CHECK(run_case(M2_LOOMING_HABITUATION_STEPS, M2_LOOMING_HABITUATION_DT,
                   m2_looming_habituation_sensor_in, m2_looming_habituation_sensor_out,
                   m2_looming_habituation_raw_tilt, m2_looming_habituation_raw_freefall,
                   m2_looming_habituation_zone_interest, m2_looming_habituation_zone_size,
                   m2_looming_habituation_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_CURIOUS, &other));
    CHECK(other.max_interest > neutral.max_interest + 0.05f);

    /* cold_drain: low sensitivity (stoic) softens the thermal discomfort */
    CHECK(run_case(M2_COLD_DRAIN_STEPS, M2_COLD_DRAIN_DT,
                   m2_cold_drain_sensor_in, m2_cold_drain_sensor_out,
                   m2_cold_drain_raw_tilt, m2_cold_drain_raw_freefall,
                   m2_cold_drain_zone_interest, m2_cold_drain_zone_size,
                   m2_cold_drain_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL, &neutral));
    CHECK(run_case(M2_COLD_DRAIN_STEPS, M2_COLD_DRAIN_DT,
                   m2_cold_drain_sensor_in, m2_cold_drain_sensor_out,
                   m2_cold_drain_raw_tilt, m2_cold_drain_raw_freefall,
                   m2_cold_drain_zone_interest, m2_cold_drain_zone_size,
                   m2_cold_drain_channels, 0,
                   NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_STOIC, &other));
    CHECK(other.min_comfort > neutral.min_comfort + 0.05f);
}

int main(void)
{
    test_metadata();
    test_golden_scenarios();
    test_presets();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_m2_pipeline: all checks passed\n");
    return 0;
}
