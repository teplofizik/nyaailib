#include <math.h>
#include <stdio.h>
#include <string.h>

#include "default_psyche.h"
#include "m3_golden.h"
#include "nya/nya.h"
#include "sensor_affect.h"
#include "vision_36x24.h"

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
    g_vision_arena[NYA_MODEL_VISION_36X24_ARENA_BYTES > 0u
                       ? NYA_MODEL_VISION_36X24_ARENA_BYTES
                       : 1u];
static TEST_ALIGN16 unsigned char
    g_sensor_arena[NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES > 0u
                       ? NYA_MODEL_SENSOR_AFFECT_ARENA_BYTES
                       : 1u];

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

static void test_metadata(void)
{
    const nya_model_t *m = &nya_model_vision_36x24;
    const nya_tensor_t *in_t;
    const nya_tensor_t *out_t;

    CHECK(m->name != NULL && strcmp(m->name, "vision_36x24") == 0);
    CHECK(m->arena_bytes == NYA_MODEL_VISION_36X24_ARENA_BYTES);
    CHECK(m->arena_bytes > 0u && m->arena_bytes < 16u * 1024u);
    CHECK(NYA_MODEL_VISION_36X24_MACS == 167272u);
    CHECK(NYA_MODEL_VISION_36X24_MACS <= 200000u);
    CHECK(NYA_MODEL_VISION_36X24_INPUT_COUNT == 24u * 36u * 3u);
    CHECK(NYA_MODEL_VISION_36X24_OUTPUT_COUNT == 30u);
    CHECK(m->input < m->tensor_count && m->output < m->tensor_count);
    in_t = &m->tensors[m->input];
    out_t = &m->tensors[m->output];
    CHECK(in_t->rank == 3u && in_t->shape[0] == 24u && in_t->shape[1] == 36u &&
          in_t->shape[2] == 3u);
    CHECK(in_t->dtype == NYA_DTYPE_U8);
    CHECK(out_t->rank == 1u && out_t->shape[0] == 30u);
    CHECK(out_t->dtype == NYA_DTYPE_U8);
    CHECK(m->node_count > 0u);
}

static void test_random_frames(void)
{
    const nya_model_t *m = &nya_model_vision_36x24;

    for (uint32_t i = 0u; i < M3_RANDOM_COUNT; ++i) {
        uint8_t out[NYA_MODEL_VISION_36X24_OUTPUT_COUNT];
        nya_status_t st;

        memset(out, 0xA5, sizeof(out));
        st = nya_model_run(m, NULL, g_vision_arena, (uint32_t)sizeof(g_vision_arena),
                           m3_random_frames[i], out);
        CHECK(st == NYA_OK);
        if (st == NYA_OK) {
            CHECK(memcmp(out, m3_random_expected[i], sizeof(out)) == 0);
        }
    }
}

static void test_vision_errors(void)
{
    const nya_model_t *m = &nya_model_vision_36x24;
    uint8_t out[NYA_MODEL_VISION_36X24_OUTPUT_COUNT];

    CHECK(nya_model_run(NULL, NULL, g_vision_arena, (uint32_t)sizeof(g_vision_arena),
                        m3_random_frames[0], out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, g_vision_arena, (uint32_t)sizeof(g_vision_arena),
                        NULL, out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, NULL, 0u, m3_random_frames[0], out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, g_vision_arena,
                        (uint32_t)sizeof(g_vision_arena) - 1u,
                        m3_random_frames[0], out) == NYA_ERR_ARENA_TOO_SMALL);
    CHECK(nya_model_run(m, NULL, g_vision_arena + 1, (uint32_t)sizeof(g_vision_arena),
                        m3_random_frames[0], out) == NYA_ERR_ARENA_ALIGN);
}

static void test_vision_to_psyche(void)
{
    const nya_model_t *vm = &nya_model_vision_36x24;
    const nya_model_t *sm = &nya_model_sensor_affect;
    const nya_tensor_t *sensor_out_t = &sm->tensors[sm->output];
    const nya_psyche_t *p = &nya_psyche_default_psyche;
    float state[NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT];
    float ch[NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT];
    float max_fear = 0.0f;
    float max_interest = 0.0f;

    CHECK(sensor_out_t->rank == 1u && sensor_out_t->shape[0] == 5u);
    CHECK(nya_psyche_init(p, state, ch) == NYA_OK);
    CHECK(nya_psyche_apply_preset(
              p, ch,
              &nya_psyche_default_psyche_presets[NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_NEUTRAL]) ==
          NYA_OK);

    for (uint32_t t = 0u; t < M3_LOOM_STEPS; ++t) {
        uint8_t vout[NYA_MODEL_VISION_36X24_OUTPUT_COUNT];
        uint8_t sout[5];
        float sense[5];
        nya_status_t st;

        st = nya_model_run(vm, NULL, g_vision_arena, (uint32_t)sizeof(g_vision_arena),
                           m3_loom_frames[t], vout);
        CHECK(st == NYA_OK);
        if (st != NYA_OK) {
            return;
        }
        CHECK(memcmp(vout, m3_loom_expected_vision[t], sizeof(vout)) == 0);

        st = nya_model_run(sm, NULL, g_sensor_arena, (uint32_t)sizeof(g_sensor_arena),
                           m3_loom_sensor_in[t], sout);
        CHECK(st == NYA_OK);
        if (st != NYA_OK) {
            return;
        }
        CHECK(nya_dequantize(sensor_out_t, sout, 5u, sense) == NYA_OK);

        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_COLD] = sense[0];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_HOT] = sense[1];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_ENERGY] = sense[2];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_PAIN] = sense[3];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_DISCOMFORT] = sense[4];
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_TILT] = 0.0f;
        ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_FREEFALL] = 0.0f;
        for (uint32_t zi = 0u; zi < 9u; ++zi) {
            ch[g_zone_interest_ids[zi]] =
                (float)vout[8u + 2u * zi] / 255.0f;
            ch[g_zone_size_ids[zi]] =
                (float)vout[8u + 2u * zi + 1u] / 255.0f;
        }
        st = nya_psyche_step(p, state, ch, M3_LOOM_DT, NULL, NULL, 0u);
        CHECK(st == NYA_OK);
        if (st != NYA_OK) {
            return;
        }

        {
            const float cur[6] = {
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_FEAR],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_PAIN],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_COMFORT],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_ENERGY],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_BOREDOM],
                ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_INTEREST],
            };
            for (uint32_t i = 0u; i < M3_CHANNEL_COUNT; ++i) {
                if (fabsf(cur[i] - m3_loom_expected_channels[t][i]) > 2e-4f) {
                    fprintf(stderr,
                            "m3 channel mismatch t=%u i=%u got=%f exp=%f\n",
                            (unsigned)t, (unsigned)i, (double)cur[i],
                            (double)m3_loom_expected_channels[t][i]);
                    ++g_failures;
                    return;
                }
            }
            if (cur[0] > max_fear) {
                max_fear = cur[0];
            }
            if (cur[5] > max_interest) {
                max_interest = cur[5];
            }
        }
    }

    CHECK(max_interest > 0.2f);
    CHECK(max_fear > 0.01f);
}

int main(void)
{
    test_metadata();
    test_random_frames();
    test_vision_errors();
    test_vision_to_psyche();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_m3_vision: all checks passed\n");
    return 0;
}
