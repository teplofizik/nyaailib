#include <math.h>
#include <stdio.h>
#include <string.h>

#include "nya/nya.h"
#include "m1_chain.h"
#include "m1_golden.h"
#include "m1_s8io.h"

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

static TEST_ALIGN16 unsigned char g_arena[M1_CHAIN_ARENA_BYTES > 0u ? M1_CHAIN_ARENA_BYTES : 1u];

/* A backend with no kernels must fall back to the reference implementation. */
static const nya_backend_t g_empty_backend = {"empty", NULL, NULL, NULL, NULL,
                                              NULL,    NULL, NULL};

static void test_chain(void)
{
    const nya_model_t *m = &nya_model_m1_chain;
    const nya_tensor_t *in_t = &m->tensors[m->input];
    const nya_tensor_t *out_t = &m->tensors[m->output];

    CHECK(m->arena_bytes == M1_CHAIN_ARENA_BYTES);
    CHECK(m->arena_bytes > 0u);
    CHECK(m->node_count > 0u && m->tensor_count > 0u);
    CHECK(m->name != NULL && strcmp(m->name, "m1_chain") == 0);
    CHECK(in_t->dtype == NYA_DTYPE_U8 && in_t->shape[0] == M1_CHAIN_INPUT_COUNT);
    CHECK(out_t->dtype == NYA_DTYPE_S8 && out_t->shape[0] == M1_CHAIN_OUTPUT_COUNT);

    for (uint32_t v = 0u; v < M1_CHAIN_VECTOR_COUNT; ++v) {
        uint8_t out[M1_CHAIN_OUTPUT_COUNT];
        float f[M1_CHAIN_OUTPUT_COUNT];
        nya_status_t st;

        memset(out, 0xA5, sizeof(out));
        st = nya_model_run(m, NULL, g_arena, (uint32_t)sizeof(g_arena),
                           m1_chain_inputs[v], out);
        CHECK(st == NYA_OK);
        CHECK(memcmp(out, m1_chain_expected[v], sizeof(out)) == 0);

        memset(out, 0x5A, sizeof(out));
        st = nya_model_run(m, &g_empty_backend, g_arena, (uint32_t)sizeof(g_arena),
                           m1_chain_inputs[v], out);
        CHECK(st == NYA_OK);
        CHECK(memcmp(out, m1_chain_expected[v], sizeof(out)) == 0);

        memset(out, 0, sizeof(out));
        st = nya_model_run(m, nya_backend_reference(), g_arena, (uint32_t)sizeof(g_arena),
                           m1_chain_inputs[v], out);
        CHECK(st == NYA_OK);
        CHECK(memcmp(out, m1_chain_expected[v], sizeof(out)) == 0);

        st = nya_dequantize(out_t, out, M1_CHAIN_OUTPUT_COUNT, f);
        CHECK(st == NYA_OK);
        for (uint32_t k = 0u; k < M1_CHAIN_OUTPUT_COUNT; ++k) {
            CHECK(fabsf(f[k] - m1_chain_expected_f32[v][k]) <= 1e-6f);
        }
    }
}

static void test_chain_errors(void)
{
    const nya_model_t *m = &nya_model_m1_chain;
    uint8_t in[M1_CHAIN_INPUT_COUNT];
    uint8_t out[M1_CHAIN_OUTPUT_COUNT];

    memset(in, 0, sizeof(in));
    memset(out, 0, sizeof(out));

    CHECK(nya_model_run(NULL, NULL, g_arena, m->arena_bytes, in, out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, g_arena, m->arena_bytes, NULL, out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, g_arena, m->arena_bytes, in, NULL) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, NULL, 0u, in, out) == NYA_ERR_ARG);
    CHECK(nya_model_run(m, NULL, g_arena, m->arena_bytes - 1u, in, out) ==
          NYA_ERR_ARENA_TOO_SMALL);
    CHECK(nya_model_run(m, NULL, g_arena + 1, m->arena_bytes, in, out) ==
          NYA_ERR_ARENA_ALIGN);
}

static void test_s8io(void)
{
    const nya_model_t *m = &nya_model_m1_s8io;
    const nya_tensor_t *in_t = &m->tensors[m->input];
    const nya_tensor_t *out_t = &m->tensors[m->output];

    CHECK(m->arena_bytes == M1_S8IO_ARENA_BYTES);
    CHECK(m->arena_bytes == 0u);
    CHECK(in_t->dtype == NYA_DTYPE_S8 && in_t->shape[0] == M1_S8IO_INPUT_COUNT);
    CHECK(out_t->dtype == NYA_DTYPE_U8 && out_t->shape[0] == M1_S8IO_OUTPUT_COUNT);

    for (uint32_t v = 0u; v < M1_S8IO_VECTOR_COUNT; ++v) {
        uint8_t out[M1_S8IO_OUTPUT_COUNT];
        float f[M1_S8IO_OUTPUT_COUNT];
        nya_status_t st;

        memset(out, 0x3C, sizeof(out));
        /* No intermediates: arena may be NULL with arena_bytes == 0. */
        st = nya_model_run(m, NULL, NULL, 0u, m1_s8io_inputs[v], out);
        CHECK(st == NYA_OK);
        CHECK(memcmp(out, m1_s8io_expected[v], sizeof(out)) == 0);

        st = nya_dequantize(out_t, out, M1_S8IO_OUTPUT_COUNT, f);
        CHECK(st == NYA_OK);
        for (uint32_t k = 0u; k < M1_S8IO_OUTPUT_COUNT; ++k) {
            CHECK(fabsf(f[k] - m1_s8io_expected_f32[v][k]) <= 1e-6f);
        }
    }
}

int main(void)
{
    test_chain();
    test_chain_errors();
    test_s8io();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("test_fixture: all checks passed\n");
    return 0;
}
