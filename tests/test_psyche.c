#include <math.h>
#include <stdio.h>
#include <string.h>

#include "nya/nya.h"
#include "m2_showcase_golden.h"
#include "psyche_showcase.h"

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
    g_arena[NYA_PSYCHE_PSYCHE_SHOWCASE_NN_ARENA_BYTES > 0u
                ? NYA_PSYCHE_PSYCHE_SHOWCASE_NN_ARENA_BYTES
                : 1u];

void m2_custom_block(const nya_block_t *block, const float *inputs, float *outputs,
                     float *state, float dt)
{
    (void)block;
    state[0] = 0.5f * state[0] + (inputs[0] + inputs[1]) * dt;
    outputs[0] = state[0] + 0.1f * inputs[0] * inputs[1];
}

static const uint16_t g_out_ids[M2_SHOWCASE_OUTPUT_COUNT] = {
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_MIX,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_K,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_CLAMPED,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_ABSVAL,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_MINVAL,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_MAXVAL,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_PRODVAL,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_CURVEVAL,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_THRESH,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_LEAK,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_DERIV,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_HABIT,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_NN_OUT0,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_NN_OUT1,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_CUSTOM,
    NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAITED,
};

static void test_init_traits_presets(void)
{
    const nya_psyche_t *p = &nya_psyche_psyche_showcase;
    float state[NYA_PSYCHE_PSYCHE_SHOWCASE_STATE_COUNT];
    float ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CHANNEL_COUNT];

    CHECK(p->channel_count == NYA_PSYCHE_PSYCHE_SHOWCASE_CHANNEL_COUNT);
    CHECK(p->state_size == NYA_PSYCHE_PSYCHE_SHOWCASE_STATE_COUNT);
    CHECK(p->trait_count == NYA_PSYCHE_PSYCHE_SHOWCASE_TRAIT_COUNT);
    CHECK(p->nn_arena_bytes == NYA_PSYCHE_PSYCHE_SHOWCASE_NN_ARENA_BYTES);
    CHECK(p->name != NULL && strcmp(p->name, "psyche_showcase") == 0);

    CHECK(nya_psyche_find_trait(p, "bold") == (int)NYA_PSYCHE_PSYCHE_SHOWCASE_TRAIT_BOLD);
    CHECK(nya_psyche_find_trait(p, "mood") == (int)NYA_PSYCHE_PSYCHE_SHOWCASE_TRAIT_MOOD);
    CHECK(nya_psyche_find_trait(p, "nope") == -1);
    CHECK(nya_psyche_find_trait(NULL, "bold") == -1);
    CHECK(nya_psyche_find_trait(p, NULL) == -1);

    CHECK(nya_psyche_init(p, state, ch) == NYA_OK);
    CHECK(fabsf(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_BOLD] - 0.4f) <= 1e-6f);
    CHECK(fabsf(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_MOOD] - 0.7f) <= 1e-6f);
    CHECK(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_MIX] == 0.0f);
    CHECK(state[0] == 0.0f);

    CHECK(nya_psyche_apply_preset(
              p, ch, &nya_psyche_psyche_showcase_presets[NYA_PSYCHE_PSYCHE_SHOWCASE_PRESET_ALT]) ==
          NYA_OK);
    CHECK(fabsf(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_BOLD] - 0.9f) <= 1e-6f);
    CHECK(fabsf(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_MOOD] - 0.1f) <= 1e-6f);

    /* set_trait clamps into [0, 1] */
    CHECK(nya_psyche_set_trait(p, ch, NYA_PSYCHE_PSYCHE_SHOWCASE_TRAIT_BOLD, 5.0f) == NYA_OK);
    CHECK(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_BOLD] == 1.0f);
    CHECK(nya_psyche_set_trait(p, ch, NYA_PSYCHE_PSYCHE_SHOWCASE_TRAIT_BOLD, -2.0f) == NYA_OK);
    CHECK(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_TRAIT_BOLD] == 0.0f);
    CHECK(nya_psyche_set_trait(p, ch, 99u, 0.5f) == NYA_ERR_RANGE);

    CHECK(nya_psyche_set_channel(p, ch, NYA_PSYCHE_PSYCHE_SHOWCASE_CH_IN_A, 0.75f) == NYA_OK);
    CHECK(ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_IN_A] == 0.75f);
    CHECK(nya_psyche_set_channel(p, ch, 60000u, 0.0f) == NYA_ERR_RANGE);
}

static void test_errors(void)
{
    const nya_psyche_t *p = &nya_psyche_psyche_showcase;
    float state[NYA_PSYCHE_PSYCHE_SHOWCASE_STATE_COUNT];
    float ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CHANNEL_COUNT];
    nya_preset_t bad_preset;

    CHECK(nya_psyche_init(p, state, ch) == NYA_OK);

    CHECK(nya_psyche_init(NULL, state, ch) == NYA_ERR_ARG);
    CHECK(nya_psyche_init(p, NULL, ch) == NYA_ERR_ARG);
    CHECK(nya_psyche_init(p, state, NULL) == NYA_ERR_ARG);

    CHECK(nya_psyche_step(NULL, state, ch, 0.1f, NULL, g_arena, (uint32_t)sizeof(g_arena)) ==
          NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, NULL, ch, 0.1f, NULL, g_arena, (uint32_t)sizeof(g_arena)) ==
          NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, state, NULL, 0.1f, NULL, g_arena, (uint32_t)sizeof(g_arena)) ==
          NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, state, ch, 0.0f, NULL, g_arena, (uint32_t)sizeof(g_arena)) ==
          NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, state, ch, -0.1f, NULL, g_arena, (uint32_t)sizeof(g_arena)) ==
          NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, state, ch, 0.1f, NULL, NULL, 0u) == NYA_ERR_ARG);
    CHECK(nya_psyche_step(p, state, ch, 0.1f, NULL, g_arena + 1,
                          (uint32_t)sizeof(g_arena)) == NYA_ERR_ARENA_ALIGN);
    CHECK(nya_psyche_step(p, state, ch, 0.1f, NULL, g_arena,
                          (uint32_t)sizeof(g_arena) - 1u) == NYA_ERR_ARENA_TOO_SMALL);

    CHECK(nya_psyche_apply_preset(p, ch, NULL) == NYA_ERR_ARG);
    bad_preset.name = "bad";
    bad_preset.values = NULL;
    CHECK(nya_psyche_apply_preset(p, ch, &bad_preset) == NYA_ERR_ARG);
}

static void run_showcase(uint16_t preset_index,
                         const float expected[M2_SHOWCASE_STEPS][M2_SHOWCASE_OUTPUT_COUNT])
{
    const nya_psyche_t *p = &nya_psyche_psyche_showcase;
    float state[NYA_PSYCHE_PSYCHE_SHOWCASE_STATE_COUNT];
    float ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CHANNEL_COUNT];

    CHECK(nya_psyche_init(p, state, ch) == NYA_OK);
    CHECK(nya_psyche_apply_preset(p, ch, &nya_psyche_psyche_showcase_presets[preset_index]) ==
          NYA_OK);

    for (uint32_t t = 0u; t < M2_SHOWCASE_STEPS; ++t) {
        nya_status_t st;

        ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_IN_A] = m2_showcase_in_a[t];
        ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_IN_B] = m2_showcase_in_b[t];
        ch[NYA_PSYCHE_PSYCHE_SHOWCASE_CH_IN_C] = m2_showcase_in_c[t];
        st = nya_psyche_step(p, state, ch, M2_SHOWCASE_DT, NULL, g_arena,
                             (uint32_t)sizeof(g_arena));
        CHECK(st == NYA_OK);
        if (st != NYA_OK) {
            fprintf(stderr, "showcase step failed: %s\n", nya_status_str(st));
            return;
        }
        for (uint32_t i = 0u; i < M2_SHOWCASE_OUTPUT_COUNT; ++i) {
            const float got = ch[g_out_ids[i]];
            const float exp = expected[t][i];
            if (fabsf(got - exp) > 1e-3f) {
                fprintf(stderr,
                        "showcase mismatch t=%u out=%s got=%f exp=%f\n",
                        (unsigned)t, m2_showcase_output_names[i], (double)got, (double)exp);
                ++g_failures;
            }
        }
    }
}

static void test_showcase_golden(void)
{
    run_showcase(NYA_PSYCHE_PSYCHE_SHOWCASE_PRESET_DEFAULT, m2_showcase_expected_default);
    run_showcase(NYA_PSYCHE_PSYCHE_SHOWCASE_PRESET_ALT, m2_showcase_expected_alt);
}

int main(void)
{
    test_init_traits_presets();
    test_errors();
    test_showcase_golden();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_psyche: all checks passed\n");
    return 0;
}
