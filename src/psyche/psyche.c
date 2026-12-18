#include "nya/psyche.h"

#include <stddef.h>
#include <string.h>

static float clamp_f32(float v, float lo, float hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static int32_t round_half_away_f32(float v)
{
    if (v >= 0.0f) {
        return (int32_t)(v + 0.5f);
    }
    return -(int32_t)(-v + 0.5f);
}

static unsigned char quantize_to_q(float v, const nya_quant_t *q, nya_dtype_t dtype)
{
    const int32_t lo = dtype == NYA_DTYPE_S8 ? -128 : 0;
    const int32_t hi = dtype == NYA_DTYPE_S8 ? 127 : 255;
    const float scaled = v / q->scale + (float)q->zero_point;
    int32_t qi;

    if (!(scaled >= (float)lo)) {
        qi = lo;
    } else if (scaled > (float)hi) {
        qi = hi;
    } else {
        qi = round_half_away_f32(scaled);
        if (qi < lo) {
            qi = lo;
        } else if (qi > hi) {
            qi = hi;
        }
    }
    if (dtype == NYA_DTYPE_S8) {
        return (unsigned char)(int8_t)qi;
    }
    return (unsigned char)qi;
}

static float dequantize_from_q(unsigned char q, const nya_quant_t *quant, nya_dtype_t dtype)
{
    const int32_t qi = dtype == NYA_DTYPE_S8 ? (int32_t)(int8_t)q : (int32_t)q;
    return quant->scale * (float)(qi - quant->zero_point);
}

static nya_status_t eval_nn(const nya_block_t *block, const float *x, float *y,
                            const nya_backend_t *backend,
                            void *nn_arena, uint32_t nn_arena_bytes)
{
    const nya_model_t *model = block->model;
    const nya_tensor_t *in_t;
    const nya_tensor_t *out_t;
    uint32_t in_count;
    uint32_t out_count;
    unsigned char qin[NYA_MAX_NN_IO];
    unsigned char qout[NYA_MAX_NN_IO];
    nya_status_t st;

    if (model == NULL) {
        return NYA_ERR_MODEL;
    }
    if (model->tensors == NULL || model->input >= model->tensor_count ||
        model->output >= model->tensor_count) {
        return NYA_ERR_MODEL;
    }
    in_t = &model->tensors[model->input];
    out_t = &model->tensors[model->output];
    if (in_t->rank != 1u || out_t->rank != 1u) {
        return NYA_ERR_MODEL;
    }
    in_count = in_t->shape[0];
    out_count = out_t->shape[0];
    if (in_count != (uint32_t)block->input_count ||
        out_count != (uint32_t)block->output_count) {
        return NYA_ERR_MODEL;
    }
    if (in_count > NYA_MAX_NN_IO || out_count > NYA_MAX_NN_IO || in_count == 0u ||
        out_count == 0u) {
        return NYA_ERR_MODEL;
    }
    if ((in_t->dtype != NYA_DTYPE_U8 && in_t->dtype != NYA_DTYPE_S8) ||
        (out_t->dtype != NYA_DTYPE_U8 && out_t->dtype != NYA_DTYPE_S8)) {
        return NYA_ERR_UNSUPPORTED;
    }

    for (uint32_t i = 0u; i < in_count; ++i) {
        qin[i] = quantize_to_q(x[i], &in_t->quant, in_t->dtype);
    }
    st = nya_model_run(model, backend, nn_arena, nn_arena_bytes, qin, qout);
    if (st != NYA_OK) {
        return st;
    }
    for (uint32_t i = 0u; i < out_count; ++i) {
        y[i] = dequantize_from_q(qout[i], &out_t->quant, out_t->dtype);
    }
    return NYA_OK;
}

static nya_status_t eval_block(const nya_block_t *block, const float *x, float *y,
                               float *st, float dt,
                               const nya_backend_t *backend,
                               void *nn_arena, uint32_t nn_arena_bytes)
{
    switch (block->type) {
    case NYA_BLOCK_LINEAR: {
        float acc = block->p0;
        for (uint8_t i = 0u; i < block->input_count; ++i) {
            acc += block->weights[i] * x[i];
        }
        y[0] = acc;
        return NYA_OK;
    }
    case NYA_BLOCK_CLAMP:
        if (block->p0 > block->p1) {
            return NYA_ERR_MODEL;
        }
        y[0] = clamp_f32(x[0], block->p0, block->p1);
        return NYA_OK;
    case NYA_BLOCK_ABS:
        y[0] = x[0] >= 0.0f ? x[0] : -x[0];
        return NYA_OK;
    case NYA_BLOCK_MIN:
    case NYA_BLOCK_MAX: {
        float v = x[0];
        for (uint8_t i = 1u; i < block->input_count; ++i) {
            if (block->type == NYA_BLOCK_MIN) {
                if (x[i] < v) {
                    v = x[i];
                }
            } else {
                if (x[i] > v) {
                    v = x[i];
                }
            }
        }
        y[0] = v;
        return NYA_OK;
    }
    case NYA_BLOCK_PRODUCT: {
        float acc = 1.0f;
        for (uint8_t i = 0u; i < block->input_count; ++i) {
            acc *= x[i];
        }
        y[0] = acc;
        return NYA_OK;
    }
    case NYA_BLOCK_CURVE: {
        const uint8_t n = block->curve_points;
        const float xv = x[0];

        if (n < 2u || n > NYA_MAX_CURVE_POINTS) {
            return NYA_ERR_MODEL;
        }
        if (xv <= block->curve_x[0]) {
            y[0] = block->curve_y[0];
            return NYA_OK;
        }
        if (xv >= block->curve_x[n - 1u]) {
            y[0] = block->curve_y[n - 1u];
            return NYA_OK;
        }
        for (uint8_t i = 0u; i + 1u < n; ++i) {
            const float x0 = block->curve_x[i];
            const float x1 = block->curve_x[i + 1u];
            if (!(x1 > x0)) {
                return NYA_ERR_MODEL;
            }
            if (xv <= x1) {
                const float t = (xv - x0) / (x1 - x0);
                y[0] = block->curve_y[i] + t * (block->curve_y[i + 1u] - block->curve_y[i]);
                return NYA_OK;
            }
        }
        y[0] = block->curve_y[n - 1u];
        return NYA_OK;
    }
    case NYA_BLOCK_THRESHOLD:
        if (!(block->p1 > 0.0f)) {
            return NYA_ERR_MODEL;
        }
        y[0] = clamp_f32((x[0] - block->p0) / block->p1 + 0.5f, 0.0f, 1.0f);
        return NYA_OK;
    case NYA_BLOCK_LEAKY: {
        float s = st[0];
        const float tau = x[0] > s ? block->p0 : block->p1;
        float k;

        if (!(tau > 0.0f)) {
            return NYA_ERR_MODEL;
        }
        k = dt / (tau + dt);
        s = s + (x[0] - s) * k;
        st[0] = s;
        y[0] = s;
        return NYA_OK;
    }
    case NYA_BLOCK_DERIVATIVE: {
        const float tau = block->p0;
        float k;
        float v;

        if (!(tau > 0.0f)) {
            return NYA_ERR_MODEL;
        }
        k = dt / (tau + dt);
        v = st[1] + ((x[0] - st[0]) / dt - st[1]) * k;
        st[0] = x[0];
        st[1] = v;
        y[0] = v;
        return NYA_OK;
    }
    case NYA_BLOCK_HABITUATION: {
        float h = st[0];
        const float tau = x[0] > h ? block->p0 : block->p1;
        float k;
        float v;

        if (!(tau > 0.0f)) {
            return NYA_ERR_MODEL;
        }
        k = dt / (tau + dt);
        h = h + (x[0] - h) * k;
        st[0] = h;
        v = x[0] - h;
        y[0] = v > 0.0f ? v : 0.0f;
        return NYA_OK;
    }
    case NYA_BLOCK_NN:
        return eval_nn(block, x, y, backend, nn_arena, nn_arena_bytes);
    case NYA_BLOCK_CUSTOM:
        if (block->custom_fn == NULL || block->output_count != 1u) {
            return NYA_ERR_MODEL;
        }
        y[0] = 0.0f;
        block->custom_fn(block, x, y, st, dt);
        return NYA_OK;
    default:
        return NYA_ERR_UNSUPPORTED;
    }
}

nya_status_t nya_psyche_init(const nya_psyche_t *psyche, float *state, float *channels)
{
    if (psyche == NULL || channels == NULL) {
        return NYA_ERR_ARG;
    }
    if (psyche->state_size > 0u && state == NULL) {
        return NYA_ERR_ARG;
    }
    if (psyche->version != NYA_PSYCHE_VERSION) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (psyche->traits == NULL && psyche->trait_count > 0u) {
        return NYA_ERR_MODEL;
    }
    if (state != NULL) {
        for (uint16_t i = 0u; i < psyche->state_size; ++i) {
            state[i] = 0.0f;
        }
    }
    for (uint16_t i = 0u; i < psyche->channel_count; ++i) {
        channels[i] = 0.0f;
    }
    for (uint16_t i = 0u; i < psyche->trait_count; ++i) {
        const nya_trait_t *tr = &psyche->traits[i];
        if (tr->channel >= psyche->channel_count || !(tr->min_value <= tr->default_value) ||
            !(tr->default_value <= tr->max_value)) {
            return NYA_ERR_MODEL;
        }
        channels[tr->channel] = tr->default_value;
    }
    return NYA_OK;
}

nya_status_t nya_psyche_step(const nya_psyche_t *psyche, float *state, float *channels,
                             float dt, const nya_backend_t *backend,
                             void *nn_arena, uint32_t nn_arena_bytes)
{
    if (psyche == NULL || state == NULL || channels == NULL) {
        return NYA_ERR_ARG;
    }
    if (!(dt > 0.0f) || dt > 1.0e6f) {
        return NYA_ERR_ARG;
    }
    if (psyche->version != NYA_PSYCHE_VERSION) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (psyche->blocks == NULL || psyche->block_count == 0u ||
        psyche->channel_count == 0u) {
        return NYA_ERR_MODEL;
    }
    if (psyche->nn_arena_bytes > 0u) {
        if (nn_arena == NULL) {
            return NYA_ERR_ARG;
        }
        if (((uintptr_t)nn_arena & (uintptr_t)(NYA_ARENA_ALIGNMENT - 1u)) != 0u) {
            return NYA_ERR_ARENA_ALIGN;
        }
    }
    if (nn_arena_bytes < (uint32_t)psyche->nn_arena_bytes) {
        return NYA_ERR_ARENA_TOO_SMALL;
    }

    for (uint16_t bi = 0u; bi < psyche->block_count; ++bi) {
        const nya_block_t *block = &psyche->blocks[bi];
        float x[NYA_MAX_BLOCK_INPUTS] = {0.0f};
        float y[NYA_MAX_BLOCK_OUTPUTS] = {0.0f};
        float *st;
        nya_status_t status;

        if (block->input_count > NYA_MAX_BLOCK_INPUTS ||
            block->output_count == 0u || block->output_count > NYA_MAX_BLOCK_OUTPUTS) {
            return NYA_ERR_MODEL;
        }
        if ((uint32_t)block->state_offset + (uint32_t)block->state_size >
            (uint32_t)psyche->state_size) {
            return NYA_ERR_MODEL;
        }
        if (block->type != NYA_BLOCK_NN && block->output_count != 1u) {
            return NYA_ERR_MODEL;
        }
        switch (block->type) {
        case NYA_BLOCK_LINEAR:
            break;
        case NYA_BLOCK_CLAMP:
        case NYA_BLOCK_ABS:
        case NYA_BLOCK_CURVE:
        case NYA_BLOCK_THRESHOLD:
        case NYA_BLOCK_LEAKY:
        case NYA_BLOCK_DERIVATIVE:
        case NYA_BLOCK_HABITUATION:
            if (block->input_count != 1u) {
                return NYA_ERR_MODEL;
            }
            break;
        case NYA_BLOCK_MIN:
        case NYA_BLOCK_MAX:
        case NYA_BLOCK_PRODUCT:
        case NYA_BLOCK_CUSTOM:
            if (block->input_count == 0u) {
                return NYA_ERR_MODEL;
            }
            break;
        case NYA_BLOCK_NN:
            if (block->input_count == 0u || block->output_count == 0u) {
                return NYA_ERR_MODEL;
            }
            break;
        default:
            return NYA_ERR_UNSUPPORTED;
        }

        for (uint8_t i = 0u; i < block->input_count; ++i) {
            if (block->inputs[i] >= psyche->channel_count) {
                return NYA_ERR_MODEL;
            }
            x[i] = channels[block->inputs[i]];
        }
        for (uint8_t i = 0u; i < block->output_count; ++i) {
            if (block->outputs[i] >= psyche->channel_count) {
                return NYA_ERR_MODEL;
            }
        }

        st = state + block->state_offset;
        status = eval_block(block, x, y, st, dt, backend, nn_arena, nn_arena_bytes);
        if (status != NYA_OK) {
            return status;
        }
        for (uint8_t i = 0u; i < block->output_count; ++i) {
            channels[block->outputs[i]] = y[i];
        }
    }
    return NYA_OK;
}

nya_status_t nya_psyche_set_channel(const nya_psyche_t *psyche, float *channels,
                                    uint16_t channel, float value)
{
    if (psyche == NULL || channels == NULL) {
        return NYA_ERR_ARG;
    }
    if (channel >= psyche->channel_count) {
        return NYA_ERR_RANGE;
    }
    channels[channel] = value;
    return NYA_OK;
}

nya_status_t nya_psyche_set_trait(const nya_psyche_t *psyche, float *channels,
                                  uint16_t trait_index, float value)
{
    const nya_trait_t *tr;

    if (psyche == NULL || channels == NULL) {
        return NYA_ERR_ARG;
    }
    if (trait_index >= psyche->trait_count || psyche->traits == NULL) {
        return NYA_ERR_RANGE;
    }
    tr = &psyche->traits[trait_index];
    if (tr->channel >= psyche->channel_count) {
        return NYA_ERR_MODEL;
    }
    if (!(value >= tr->min_value)) {
        value = tr->min_value;
    } else if (value > tr->max_value) {
        value = tr->max_value;
    }
    channels[tr->channel] = value;
    return NYA_OK;
}

int nya_psyche_find_trait(const nya_psyche_t *psyche, const char *name)
{
    if (psyche == NULL || name == NULL || psyche->traits == NULL) {
        return -1;
    }
    for (uint16_t i = 0u; i < psyche->trait_count; ++i) {
        if (psyche->traits[i].name != NULL && strcmp(psyche->traits[i].name, name) == 0) {
            return (int)i;
        }
    }
    return -1;
}

nya_status_t nya_psyche_apply_preset(const nya_psyche_t *psyche, float *channels,
                                     const nya_preset_t *preset)
{
    if (psyche == NULL || channels == NULL || preset == NULL) {
        return NYA_ERR_ARG;
    }
    if (psyche->trait_count > 0u && preset->values == NULL) {
        return NYA_ERR_ARG;
    }
    for (uint16_t i = 0u; i < psyche->trait_count; ++i) {
        nya_status_t st = nya_psyche_set_trait(psyche, channels, i, preset->values[i]);
        if (st != NYA_OK) {
            return st;
        }
    }
    return NYA_OK;
}
