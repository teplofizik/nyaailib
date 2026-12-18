#include "nya_internal.h"
#include "ref_common.h"

static int is_quantized_dtype(nya_dtype_t dtype)
{
    return dtype == NYA_DTYPE_U8 || dtype == NYA_DTYPE_S8;
}

static nya_status_t validate_bias(const nya_node_t *node, const nya_tensor_t *bias_t,
                                  uint32_t out_channels)
{
    if (node->bias == NYA_TENSOR_NONE) {
        return NYA_OK;
    }
    if (bias_t == NULL) {
        return NYA_ERR_ARG;
    }
    if (bias_t->dtype != NYA_DTYPE_S32) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (bias_t->rank != 1u || bias_t->shape[0] != out_channels) {
        return NYA_ERR_SHAPE;
    }
    return NYA_OK;
}

nya_status_t nya_ref_conv2d(const nya_node_t *node,
                            const nya_tensor_t *input_t, const void *input_data,
                            const nya_tensor_t *weights_t, const void *weights_data,
                            const nya_tensor_t *bias_t, const void *bias_data,
                            const nya_tensor_t *output_t, void *output_data)
{
    const nya_tensor_t *bias_desc = bias_t;
    uint32_t H;
    uint32_t W;
    uint32_t C;
    uint32_t O;
    uint32_t kh;
    uint32_t kw;
    uint32_t I;
    uint32_t OH;
    uint32_t OW;
    uint32_t sh;
    uint32_t sw;
    uint32_t pad_top;
    uint32_t pad_left;
    const int same = node->padding == NYA_PADDING_SAME;
    const int32_t in_zp = input_t != NULL ? input_t->quant.zero_point : 0;
    const int32_t out_zp = output_t != NULL ? output_t->quant.zero_point : 0;
    const int32_t *bias = (const int32_t *)bias_data;
    const int32_t *wzp;
    nya_status_t st;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        weights_t == NULL || weights_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_CONV2D || node->activation != NYA_ACT_NONE) {
        return NYA_ERR_MODEL;
    }
    if (node->padding != NYA_PADDING_VALID && node->padding != NYA_PADDING_SAME) {
        return NYA_ERR_MODEL;
    }
    if (!is_quantized_dtype(input_t->dtype) || !is_quantized_dtype(output_t->dtype)) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->dtype != NYA_DTYPE_S8) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->channel_scales == NULL) {
        return NYA_ERR_MODEL;
    }
    if (input_t->rank != 3u || weights_t->rank != 4u || output_t->rank != 3u) {
        return NYA_ERR_SHAPE;
    }
    H = input_t->shape[0];
    W = input_t->shape[1];
    C = input_t->shape[2];
    O = weights_t->shape[0];
    kh = weights_t->shape[1];
    kw = weights_t->shape[2];
    I = weights_t->shape[3];
    if (H == 0u || W == 0u || C == 0u || O == 0u || kh == 0u || kw == 0u ||
        I == 0u || I != C) {
        return NYA_ERR_SHAPE;
    }
    if ((uint32_t)node->kernel_h != kh || (uint32_t)node->kernel_w != kw) {
        return NYA_ERR_SHAPE;
    }
    sh = node->stride_h;
    sw = node->stride_w;
    if (sh == 0u || sw == 0u) {
        return NYA_ERR_MODEL;
    }
    OH = nya_ref_conv_out_dim(H, kh, sh, same);
    OW = nya_ref_conv_out_dim(W, kw, sw, same);
    if (OH == 0u || OW == 0u) {
        return NYA_ERR_SHAPE;
    }
    if (output_t->shape[0] != OH || output_t->shape[1] != OW || output_t->shape[2] != O) {
        return NYA_ERR_SHAPE;
    }
    if (!nya_ref_validate_quant_params(node, O)) {
        return NYA_ERR_MODEL;
    }
    if (node->bias == NYA_TENSOR_NONE) {
        bias_desc = NULL;
        bias = NULL;
    } else if (bias_data == NULL) {
        return NYA_ERR_ARG;
    }
    st = validate_bias(node, bias_desc, O);
    if (st != NYA_OK) {
        return st;
    }

    pad_top = nya_ref_conv_pad_total(H, kh, sh, OH) / 2u;
    pad_left = nya_ref_conv_pad_total(W, kw, sw, OW) / 2u;
    wzp = weights_t->channel_zero_points;

    for (uint32_t oh = 0u; oh < OH; ++oh) {
        for (uint32_t ow = 0u; ow < OW; ++ow) {
            for (uint32_t oc = 0u; oc < O; ++oc) {
                const int32_t w_zp = wzp != NULL ? wzp[oc] : 0;
                int32_t acc = bias != NULL ? bias[oc] : 0;

                for (uint32_t ky = 0u; ky < kh; ++ky) {
                    const int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)pad_top;
                    if (ih < 0 || ih >= (int32_t)H) {
                        continue;
                    }
                    for (uint32_t kx = 0u; kx < kw; ++kx) {
                        const int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pad_left;
                        const int8_t *w_row;
                        size_t in_base;

                        if (iw < 0 || iw >= (int32_t)W) {
                            continue;
                        }
                        w_row = (const int8_t *)weights_data +
                                (((size_t)oc * kh + ky) * kw + kx) * (size_t)C;
                        in_base = ((size_t)ih * W + (size_t)iw) * C;
                        for (uint32_t ic = 0u; ic < C; ++ic) {
                            const int32_t xq = nya_ref_load_q(input_data, input_t->dtype,
                                                              in_base + ic);
                            acc += (xq - in_zp) * ((int32_t)w_row[ic] - w_zp);
                        }
                    }
                }
                nya_ref_store_q(
                    output_data, output_t->dtype,
                    ((size_t)oh * OW + ow) * O + oc,
                    nya_ref_requantize(acc, node->requant_multipliers[oc],
                                       node->requant_shifts[oc], out_zp, output_t->dtype));
            }
        }
    }
    return NYA_OK;
}

nya_status_t nya_ref_depthwise_conv2d(const nya_node_t *node,
                                      const nya_tensor_t *input_t, const void *input_data,
                                      const nya_tensor_t *weights_t, const void *weights_data,
                                      const nya_tensor_t *bias_t, const void *bias_data,
                                      const nya_tensor_t *output_t, void *output_data)
{
    const nya_tensor_t *bias_desc = bias_t;
    uint32_t H;
    uint32_t W;
    uint32_t C;
    uint32_t kh;
    uint32_t kw;
    uint32_t OH;
    uint32_t OW;
    uint32_t sh;
    uint32_t sw;
    uint32_t pad_top;
    uint32_t pad_left;
    const int same = node->padding == NYA_PADDING_SAME;
    const int32_t in_zp = input_t != NULL ? input_t->quant.zero_point : 0;
    const int32_t out_zp = output_t != NULL ? output_t->quant.zero_point : 0;
    const int32_t *bias = (const int32_t *)bias_data;
    const int32_t *wzp;
    nya_status_t st;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        weights_t == NULL || weights_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_DEPTHWISE_CONV2D || node->activation != NYA_ACT_NONE) {
        return NYA_ERR_MODEL;
    }
    if (node->padding != NYA_PADDING_VALID && node->padding != NYA_PADDING_SAME) {
        return NYA_ERR_MODEL;
    }
    if (!is_quantized_dtype(input_t->dtype) || !is_quantized_dtype(output_t->dtype)) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->dtype != NYA_DTYPE_S8) {
        return NYA_ERR_UNSUPPORTED;
    }
    if (weights_t->channel_scales == NULL) {
        return NYA_ERR_MODEL;
    }
    if (input_t->rank != 3u || weights_t->rank != 3u || output_t->rank != 3u) {
        return NYA_ERR_SHAPE;
    }
    H = input_t->shape[0];
    W = input_t->shape[1];
    C = input_t->shape[2];
    kh = weights_t->shape[1];
    kw = weights_t->shape[2];
    if (H == 0u || W == 0u || C == 0u || kh == 0u || kw == 0u || weights_t->shape[0] != C) {
        return NYA_ERR_SHAPE;
    }
    if ((uint32_t)node->kernel_h != kh || (uint32_t)node->kernel_w != kw) {
        return NYA_ERR_SHAPE;
    }
    sh = node->stride_h;
    sw = node->stride_w;
    if (sh == 0u || sw == 0u) {
        return NYA_ERR_MODEL;
    }
    OH = nya_ref_conv_out_dim(H, kh, sh, same);
    OW = nya_ref_conv_out_dim(W, kw, sw, same);
    if (OH == 0u || OW == 0u) {
        return NYA_ERR_SHAPE;
    }
    if (output_t->shape[0] != OH || output_t->shape[1] != OW || output_t->shape[2] != C) {
        return NYA_ERR_SHAPE;
    }
    if (!nya_ref_validate_quant_params(node, C)) {
        return NYA_ERR_MODEL;
    }
    if (node->bias == NYA_TENSOR_NONE) {
        bias_desc = NULL;
        bias = NULL;
    } else if (bias_data == NULL) {
        return NYA_ERR_ARG;
    }
    st = validate_bias(node, bias_desc, C);
    if (st != NYA_OK) {
        return st;
    }

    pad_top = nya_ref_conv_pad_total(H, kh, sh, OH) / 2u;
    pad_left = nya_ref_conv_pad_total(W, kw, sw, OW) / 2u;
    wzp = weights_t->channel_zero_points;

    for (uint32_t oh = 0u; oh < OH; ++oh) {
        for (uint32_t ow = 0u; ow < OW; ++ow) {
            for (uint32_t c = 0u; c < C; ++c) {
                const int32_t w_zp = wzp != NULL ? wzp[c] : 0;
                int32_t acc = bias != NULL ? bias[c] : 0;

                for (uint32_t ky = 0u; ky < kh; ++ky) {
                    const int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)pad_top;
                    if (ih < 0 || ih >= (int32_t)H) {
                        continue;
                    }
                    for (uint32_t kx = 0u; kx < kw; ++kx) {
                        const int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pad_left;
                        int32_t xq;
                        const int8_t wq = ((const int8_t *)weights_data)
                                              [((size_t)c * kh + ky) * kw + kx];

                        if (iw < 0 || iw >= (int32_t)W) {
                            continue;
                        }
                        xq = nya_ref_load_q(input_data, input_t->dtype,
                                            ((size_t)ih * W + (size_t)iw) * C + c);
                        acc += (xq - in_zp) * ((int32_t)wq - w_zp);
                    }
                }
                nya_ref_store_q(
                    output_data, output_t->dtype,
                    ((size_t)oh * OW + ow) * C + c,
                    nya_ref_requantize(acc, node->requant_multipliers[c],
                                       node->requant_shifts[c], out_zp, output_t->dtype));
            }
        }
    }
    return NYA_OK;
}

static int32_t round_div_half_away(int64_t sum, uint32_t count)
{
    const int64_t mag = sum >= 0 ? sum : -sum;
    const int64_t q = (mag + (int64_t)(count / 2u)) / (int64_t)count;
    return (int32_t)(sum >= 0 ? q : -q);
}

nya_status_t nya_ref_avg_pool2d(const nya_node_t *node,
                                const nya_tensor_t *input_t, const void *input_data,
                                const nya_tensor_t *output_t, void *output_data)
{
    uint32_t H;
    uint32_t W;
    uint32_t C;
    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t OH;
    uint32_t OW;
    uint32_t pad_top;
    uint32_t pad_left;
    const int same = node->padding == NYA_PADDING_SAME;

    if (node == NULL || input_t == NULL || input_data == NULL ||
        output_t == NULL || output_data == NULL) {
        return NYA_ERR_ARG;
    }
    if (node->type != NYA_OP_AVG_POOL2D) {
        return NYA_ERR_MODEL;
    }
    if (node->padding != NYA_PADDING_VALID && node->padding != NYA_PADDING_SAME) {
        return NYA_ERR_MODEL;
    }
    if (!is_quantized_dtype(input_t->dtype) || input_t->dtype != output_t->dtype) {
        return NYA_ERR_MODEL;
    }
    if (input_t->rank != 3u || output_t->rank != 3u) {
        return NYA_ERR_SHAPE;
    }
    if (input_t->quant.scale != output_t->quant.scale ||
        input_t->quant.zero_point != output_t->quant.zero_point) {
        return NYA_ERR_MODEL;
    }
    H = input_t->shape[0];
    W = input_t->shape[1];
    C = input_t->shape[2];
    kh = node->kernel_h;
    kw = node->kernel_w;
    sh = node->stride_h;
    sw = node->stride_w;
    if (H == 0u || W == 0u || C == 0u || kh == 0u || kw == 0u || sh == 0u || sw == 0u) {
        return NYA_ERR_MODEL;
    }
    OH = nya_ref_conv_out_dim(H, kh, sh, same);
    OW = nya_ref_conv_out_dim(W, kw, sw, same);
    if (OH == 0u || OW == 0u) {
        return NYA_ERR_SHAPE;
    }
    if (output_t->shape[0] != OH || output_t->shape[1] != OW || output_t->shape[2] != C) {
        return NYA_ERR_SHAPE;
    }
    pad_top = nya_ref_conv_pad_total(H, kh, sh, OH) / 2u;
    pad_left = nya_ref_conv_pad_total(W, kw, sw, OW) / 2u;

    for (uint32_t oh = 0u; oh < OH; ++oh) {
        for (uint32_t ow = 0u; ow < OW; ++ow) {
            for (uint32_t c = 0u; c < C; ++c) {
                const int32_t zp = input_t->quant.zero_point;
                int64_t sum = 0;
                uint32_t count = 0u;

                for (uint32_t ky = 0u; ky < kh; ++ky) {
                    const int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)pad_top;
                    if (ih < 0 || ih >= (int32_t)H) {
                        continue;
                    }
                    for (uint32_t kx = 0u; kx < kw; ++kx) {
                        const int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pad_left;
                        if (iw < 0 || iw >= (int32_t)W) {
                            continue;
                        }
                        sum += (int64_t)(nya_ref_load_q(input_data, input_t->dtype,
                                                        ((size_t)ih * W + (size_t)iw) * C + c) -
                                         zp);
                        ++count;
                    }
                }
                if (count == 0u) {
                    return NYA_ERR_MODEL;
                }
                nya_ref_store_q(
                    output_data, output_t->dtype,
                    ((size_t)oh * OW + ow) * C + c,
                    nya_ref_saturate((int64_t)zp + round_div_half_away(sum, count),
                                     output_t->dtype));
            }
        }
    }
    return NYA_OK;
}
