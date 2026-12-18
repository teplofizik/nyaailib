#ifndef NYA_PSYCHE_H
#define NYA_PSYCHE_H

#include <stdint.h>

#include "nya/backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NYA_PSYCHE_VERSION 1u
#define NYA_MAX_BLOCK_INPUTS 8u
#define NYA_MAX_BLOCK_OUTPUTS 8u
#define NYA_MAX_CURVE_POINTS 8u
#define NYA_MAX_NN_IO 32u

typedef enum nya_block_type {
    NYA_BLOCK_LINEAR = 0,   /* y = p0 + sum(weights[i] * x[i]); input_count may be 0 */
    NYA_BLOCK_CLAMP,        /* y = clamp(x[0], p0, p1) */
    NYA_BLOCK_ABS,          /* y = |x[0]| */
    NYA_BLOCK_MIN,          /* y = min(x[0..n-1]) */
    NYA_BLOCK_MAX,          /* y = max(x[0..n-1]) */
    NYA_BLOCK_PRODUCT,      /* y = product(x[0..n-1]) */
    NYA_BLOCK_CURVE,        /* piecewise-linear through (curve_x, curve_y), clamped */
    NYA_BLOCK_THRESHOLD,    /* y = clamp((x[0] - p0) / p1 + 0.5, 0, 1) */
    NYA_BLOCK_LEAKY,        /* asymmetric leaky integrator: p0 = tau_rise, p1 = tau_fall */
    NYA_BLOCK_DERIVATIVE,   /* smoothed dx/dt: p0 = tau */
    NYA_BLOCK_HABITUATION,  /* y = max(0, x - h); p0 = tau_adapt, p1 = tau_recover */
    NYA_BLOCK_NN,           /* tiny Nya model mapped onto channels */
    NYA_BLOCK_CUSTOM        /* user C function */
} nya_block_type_t;

struct nya_block;

typedef void (*nya_custom_block_fn)(const struct nya_block *block,
                                     const float *inputs,
                                     float *outputs,
                                     float *state,
                                     float dt);

/*
 * Psyche block descriptor.
 *
 * Blocks are evaluated in array order (the compiler emits them in topological
 * order). Each block reads its input channels, computes, and writes output
 * channel(s). Stateful blocks use state[state_offset .. state_offset+state_size).
 *
 * Parameters by type:
 *   LINEAR       p0 = bias, weights[i] for each input
 *   CLAMP        p0 = lo, p1 = hi (lo <= hi)
 *   CURVE        curve_points (2..NYA_MAX_CURVE_POINTS), curve_x strictly
 *                increasing, curve_y values
 *   THRESHOLD    p0 = center, p1 = width (width > 0)
 *   LEAKY        p0 = tau_rise, p1 = tau_fall (both > 0); state: 1 float
 *   DERIVATIVE   p0 = tau (> 0); state: prev_x, prev_dy/dt (2 floats)
 *   HABITUATION  p0 = tau_adapt, p1 = tau_recover (> 0); state: 1 float
 *   NN           model != NULL; inputs map to model inputs, outputs to model
 *                outputs (u8/s8 quantized models, at most NYA_MAX_NN_IO each)
 *   CUSTOM       custom_fn != NULL; output_count must be 1; optional state
 */
typedef struct nya_block {
    nya_block_type_t type;
    uint8_t input_count;
    uint16_t inputs[NYA_MAX_BLOCK_INPUTS];
    uint8_t output_count;
    uint16_t outputs[NYA_MAX_BLOCK_OUTPUTS];
    float weights[NYA_MAX_BLOCK_INPUTS];
    float p0;
    float p1;
    float curve_x[NYA_MAX_CURVE_POINTS];
    float curve_y[NYA_MAX_CURVE_POINTS];
    uint8_t curve_points;
    uint16_t state_offset;
    uint8_t state_size;
    const nya_model_t *model;
    nya_custom_block_fn custom_fn;
} nya_block_t;

typedef struct nya_trait {
    const char *name;
    uint16_t channel;
    float default_value;
    float min_value;
    float max_value;
} nya_trait_t;

typedef struct nya_preset {
    const char *name;
    const float *values; /* trait_count values, in psyche->traits order */
} nya_preset_t;

typedef struct nya_psyche {
    const char *name;
    uint32_t version;
    uint16_t channel_count;
    uint16_t trait_count;
    const nya_trait_t *traits;
    uint16_t block_count;
    const nya_block_t *blocks;
    uint16_t state_size;     /* floats in the state array */
    uint16_t nn_arena_bytes; /* max arena of NN blocks; 0 if no NN blocks */
} nya_psyche_t;

/*
 * Zeroes state and channels, then writes default values of trait channels.
 * state may be NULL only if psyche->state_size == 0.
 */
nya_status_t nya_psyche_init(const nya_psyche_t *psyche, float *state, float *channels);

/*
 * Executes one tick with step dt (seconds, finite and > 0).
 *  - backend == NULL selects the reference backend for NN blocks.
 *  - nn_arena may be NULL only if psyche->nn_arena_bytes == 0; otherwise it must
 *    be aligned to NYA_ARENA_ALIGNMENT and at least nn_arena_bytes long.
 */
nya_status_t nya_psyche_step(const nya_psyche_t *psyche, float *state, float *channels,
                             float dt, const nya_backend_t *backend,
                             void *nn_arena, uint32_t nn_arena_bytes);

nya_status_t nya_psyche_set_channel(const nya_psyche_t *psyche, float *channels,
                                    uint16_t channel, float value);

/* Sets trait channel value, clamped to [min_value, max_value]. */
nya_status_t nya_psyche_set_trait(const nya_psyche_t *psyche, float *channels,
                                  uint16_t trait_index, float value);

/* Returns trait index or -1 if not found. */
int nya_psyche_find_trait(const nya_psyche_t *psyche, const char *name);

nya_status_t nya_psyche_apply_preset(const nya_psyche_t *psyche, float *channels,
                                     const nya_preset_t *preset);

#ifdef __cplusplus
}
#endif

#endif /* NYA_PSYCHE_H */
