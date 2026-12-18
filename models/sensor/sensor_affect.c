#include <stdint.h>

#include "nya/model.h"
#include "sensor_affect.h"

static const int8_t sensor_affect_n0_weights[336] = {
    -20, 23, -35, 86, -5, 84, 12, 10, 127, 41, 122, -31, 21, -63, -121, -6,
    -81, -56, -36, -77, 67, 127, 127, 99, 17, 74, 20, 20, -21, -106, -123, 126,
    53, -74, -11, 4, 94, 104, 102, -32, 52, 45, 87, -47, 127, 8, -8, -82,
    56, -16, 53, 6, 17, 41, 97, 22, 127, -52, 50, -9, 85, 12, 35, -45,
    34, -8, 2, -20, -29, -1, -7, 18, 15, -35, 127, 9, 2, 81, -11, 50,
    31, 56, 6, -29, -34, 127, 24, 26, 18, 1, 84, 34, -26, 31, 42, 12,
    -14, -9, -2, 3, 0, 0, -127, -1, 1, -1, -5, -2, -1, 49, 0, -1,
    18, 127, 55, 31, 90, 14, 9, -6, -42, -12, -4, -19, 20, 15, -33, -7,
    41, 24, -54, 41, -3, 54, -127, -17, -6, -42, 13, 1, 0, 0, -127, 0,
    5, 0, 1, 0, 0, 31, 0, -1, 0, 0, -6, -99, 16, 70, 101, 127,
    52, 54, 76, 3, 20, -3, 16, -25, -2, 3, 0, -1, 127, -2, 1, 0,
    -5, -2, -2, -9, -2, -2, 127, 57, -34, -6, -69, -16, 12, 5, 16, 31,
    -10, 66, 12, -5, 78, 93, 47, -44, -26, -43, 20, -45, -35, -127, -49, -59,
    -5, -64, -92, -115, -62, 46, 77, -50, -59, -42, 50, -79, -126, -98, -27, 110,
    -38, -27, -3, 23, -55, -36, -39, 3, -17, -127, -3, 8, -39, -48, -85, -122,
    39, -5, -18, 1, -51, 35, -62, -12, -28, -127, -99, -18, 1, -8, -46, 127,
    -55, 64, -13, -16, -21, 72, 10, -35, -123, 22, 28, -7, -127, -20, 54, 5,
    -55, -42, -60, -115, -2, -117, 22, 4, 127, 92, -9, 20, 21, 70, 1, -30,
    -26, 20, 4, 1, 27, 0, -110, -113, -127, 24, 39, -22, 12, 65, 28, 1,
    -99, -36, -66, -106, 8, -21, -56, 66, 26, -13, -15, -127, -123, -105, 6, -9,
    -85, -53, -11, 4, 57, 54, 9, 110, 18, -6, 126, 101, -60, 32, 40, 99,
};

static const float sensor_affect_n0_wscales[24] = {
    0.00537832268f, 0.00371149811f, 0.00549311703f, 0.00704688625f, 0.0101965377f, 0.00830046646f,
    0.010813945f, 0.01493291f, 0.0116676288f, 0.010510359f, 0.0151944039f, 0.00742673082f,
    0.0119809639f, 0.00704015885f, 0.005800243f, 0.00475547276f, 0.0107774986f, 0.00605506171f,
    0.00575796701f, 0.00510185864f, 0.00859628338f, 0.00446849316f, 0.00579155656f, 0.00575149292f,
};

static const int32_t sensor_affect_n0_bias[24] = {
    -1005, 4573, 4593, 4253, 29133, 4151, 1771, 8435, 6291, 5408, 2668, 3581,
    -14766, 3270, -8940, -7398, -6312, -10121, -5698, -4753, 2949, -4030, -8838, 2608,
};

static const float sensor_affect_n0_bscales[24] = {
    2.10914623e-05f, 1.45548956e-05f, 2.15416367e-05f, 2.76348492e-05f, 3.99864257e-05f, 3.25508518e-05f,
    4.24076316e-05f, 5.85604357e-05f, 4.57554088e-05f, 4.12170957e-05f, 5.95859019e-05f, 2.9124436e-05f,
    4.69841762e-05f, 2.76084684e-05f, 2.27460532e-05f, 1.86489142e-05f, 4.22647026e-05f, 2.37453423e-05f,
    2.25802632e-05f, 2.000729e-05f, 3.37109159e-05f, 1.75235036e-05f, 2.27119872e-05f, 2.25548756e-05f,
};

static const int32_t sensor_affect_n0_mult[24] = {
    1422949690, 1963911556, 1453320970, 1864403655, 1348855431, 1098032517, 1430529565, 1975409512, 1543459696, 1390369539, 2010001353, 1964899582,
    1584909359, 1862623793, 1534577643, 1258161414, 1425708266, 1601995369, 1523392596, 1349805212, 1137164783, 1182234891, 1532279492, 1521679786,
};

static const int8_t sensor_affect_n0_shift[24] = {
    -9, -10, -9, -9, -8, -8, -8, -8, -8, -8, -8, -9, -8, -9, -9, -9,
    -8, -9, -9, -9, -8, -9, -9, -9,
};

static const int8_t sensor_affect_n2_weights[384] = {
    -7, -16, 54, -40, 5, -86, -13, 20, -16, 32, 26, -55, 33, -127, 98, 10,
    84, 23, -69, 72, -85, 85, -40, -59, -4, -41, 18, 49, 127, -9, -33, 4,
    -36, -2, 34, 18, -2, 40, -23, 7, 60, 36, 0, -23, 10, 23, -1, -6,
    -12, -88, -14, -41, -8, -93, -89, -43, 69, -59, -26, -81, 32, 37, 118, 97,
    -127, 74, -92, 102, -51, -67, 110, 6, 1, 10, -37, -19, 48, -82, -24, -53,
    -126, 36, 6, 27, -60, -37, -5, 54, -57, 1, 9, -41, -59, 23, -10, -66,
    13, -126, -94, 35, -68, -87, -108, -96, -127, -27, 54, -23, 35, -9, 91, -20,
    -58, 50, 96, -63, -25, 44, 98, -51, -126, 9, -80, -44, -10, 7, -64, 99,
    56, -127, -40, 127, -102, -79, 17, -50, -72, -79, -8, -75, -105, 118, 111, -32,
    -12, -53, -48, 30, 78, 13, 67, 29, 127, 3, 112, -15, 25, -29, -15, -6,
    37, 1, 0, -56, 32, -42, 3, -13, 33, 16, -38, -49, -89, -42, 6, -59,
    -9, -54, -16, -41, 53, 12, -2, 11, 38, -58, 17, -127, 11, 20, 43, -14,
    -7, -53, 22, 16, 95, -1, -42, 64, -26, -4, 39, 127, 66, -53, -66, 0,
    -11, 27, 2, -1, -4, -65, 0, 31, 29, -30, 7, -80, -127, -15, -45, -11,
    -31, -19, 11, 68, -26, -32, 44, 38, -53, 64, -19, -15, -34, 40, 20, 20,
    -5, -98, 28, -44, -19, -29, -29, 8, -23, -127, 43, -12, 48, 56, -70, -31,
    23, -43, -30, -81, -73, 30, 38, -51, -32, -32, -63, -22, -96, -53, -14, 54,
    43, 11, -12, -107, -23, -74, -127, 10, 93, 23, -54, -60, -52, -9, -23, 44,
    48, -120, -28, 31, -127, -1, -56, 77, -25, 23, 50, -10, -74, -86, -58, -16,
    -17, 62, 69, 5, 44, 89, -72, -125, -4, -83, 55, -19, -29, -85, -36, -127,
    -40, 11, 29, 49, -45, -41, -8, 4, 117, 52, 4, -60, 113, -97, 47, -74,
    -9, -62, 15, -25, 58, -11, 11, 39, 40, 2, 10, -10, 41, 44, -14, 8,
    -11, 6, 2, 14, 127, -105, 7, -11, -33, 97, 22, -3, -13, -56, -7, 6,
    -25, -22, 4, 8, 10, 9, -37, 3, -43, -33, -19, -56, -20, 126, -5, -38,
};

static const float sensor_affect_n2_wscales[16] = {
    0.00477098301f, 0.0108642569f, 0.00370780542f, 0.00616212841f, 0.00472659292f, 0.00429848349f,
    0.00657326216f, 0.00619009743f, 0.00825551059f, 0.00802883133f, 0.00567840785f, 0.00789481867f,
    0.00691772951f, 0.0049934159f, 0.00912721641f, 0.0124048898f,
};

static const int32_t sensor_affect_n2_bias[16] = {
    -965, 309, -1853, -982, -923, -1416, -840, -1120, -12, -1210, -1061, -1677,
    -1030, 120, 1178, -396,
};

static const float sensor_affect_n2_bscales[16] = {
    7.77543755e-05f, 0.000177058595f, 6.04274028e-05f, 0.000100426361f, 7.70309343e-05f, 7.00538876e-05f,
    0.000107126754f, 0.000100882186f, 0.000134542948f, 0.000130848668f, 9.25429995e-05f, 0.000128664615f,
    0.000112740658f, 8.13794468e-05f, 0.000148749445f, 0.000202166833f,
};

static const int32_t sensor_affect_n2_mult[16] = {
    1792168645, 2040520877, 1392797426, 1157368807, 1775494027, 1614679219, 1234587773, 1162621870, 1550547117, 1507972207, 2133033079, 1482801965,
    1299285527, 1875723144, 1714270490, 1164940982,
};

static const int8_t sensor_affect_n2_shift[16] = {
    -8, -7, -8, -7, -8, -8, -7, -7, -7, -7, -8, -7, -7, -8, -7, -6,
};

static const int8_t sensor_affect_n4_weights[80] = {
    -108, 77, -39, -64, -23, -89, -63, -57, 81, -60, 1, 53, -127, 61, -91, 98,
    90, -108, 62, -56, 47, 15, 88, -82, -113, -108, -80, 7, 44, -62, 127, -46,
    18, 44, -39, -127, 4, -32, -17, -18, -24, 26, 34, -11, -28, 23, 42, -31,
    10, -89, -83, 38, -109, -15, -13, -8, 113, 51, -103, 32, 39, 124, 70, -80,
    51, 14, 30, -127, -20, -1, 99, 87, 23, 39, 60, -17, 3, -17, -67, 66,
};

static const float sensor_affect_n4_wscales[5] = {
    0.00669701863f, 0.00638932548f, 0.0104593737f, 0.00532628689f, 0.00601309538f,
};

static const int32_t sensor_affect_n4_bias[5] = {
    -3365, -2697, -1299, -2375, -3008,
};

static const float sensor_affect_n4_bscales[5] = {
    0.000159733972f, 0.00015239502f, 0.000249471806f, 0.000127039952f, 0.000143421377f,
};

static const int32_t sensor_affect_n4_mult[5] = {
    1399546491, 1335244593, 1092902655, 1113090248, 1256619820,
};

static const int8_t sensor_affect_n4_shift[5] = {
    -4, -4, -3, -4, -4,
};

static const nya_tensor_t sensor_affect_tensors[12] = {
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 14u }, .data = NULL, .arena_offset = NYA_ARENA_EXTERNAL, .quant = { .scale = 0.00392156886f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 24u }, .data = NULL, .arena_offset = 0u, .quant = { .scale = 0.0162973497f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 24u }, .data = NULL, .arena_offset = 32u, .quant = { .scale = 0.0162973497f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 16u }, .data = NULL, .arena_offset = 0u, .quant = { .scale = 0.0238515045f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 16u }, .data = NULL, .arena_offset = 16u, .quant = { .scale = 0.0238515045f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_U8, .rank = 1u, .shape = { 5u }, .data = NULL, .arena_offset = NYA_ARENA_EXTERNAL, .quant = { .scale = 0.00392156886f, .zero_point = 0 }, .channel_scales = NULL, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S8, .rank = 2u, .shape = { 24u, 14u }, .data = sensor_affect_n0_weights, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n0_wscales, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S32, .rank = 1u, .shape = { 24u }, .data = sensor_affect_n0_bias, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n0_bscales, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S8, .rank = 2u, .shape = { 16u, 24u }, .data = sensor_affect_n2_weights, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n2_wscales, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S32, .rank = 1u, .shape = { 16u }, .data = sensor_affect_n2_bias, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n2_bscales, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S8, .rank = 2u, .shape = { 5u, 16u }, .data = sensor_affect_n4_weights, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n4_wscales, .channel_zero_points = NULL },
    { .dtype = NYA_DTYPE_S32, .rank = 1u, .shape = { 5u }, .data = sensor_affect_n4_bias, .arena_offset = 0u, .quant = { .scale = 1.0f, .zero_point = 0 }, .channel_scales = sensor_affect_n4_bscales, .channel_zero_points = NULL }
};

static const nya_node_t sensor_affect_nodes[5] = {
    { .type = NYA_OP_DENSE, .input = 0u, .output = 1u, .weights = 6u, .bias = 7u, .requant_multipliers = sensor_affect_n0_mult, .requant_shifts = sensor_affect_n0_shift, .activation = NYA_ACT_NONE, .lut = NULL, .clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE },
    { .type = NYA_OP_ACTIVATION, .input = 1u, .output = 2u, .weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, .requant_multipliers = NULL, .requant_shifts = NULL, .activation = NYA_ACT_RELU, .lut = NULL, .clamp_min = 0, .clamp_max = 255, .input2 = NYA_TENSOR_NONE },
    { .type = NYA_OP_DENSE, .input = 2u, .output = 3u, .weights = 8u, .bias = 9u, .requant_multipliers = sensor_affect_n2_mult, .requant_shifts = sensor_affect_n2_shift, .activation = NYA_ACT_NONE, .lut = NULL, .clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE },
    { .type = NYA_OP_ACTIVATION, .input = 3u, .output = 4u, .weights = NYA_TENSOR_NONE, .bias = NYA_TENSOR_NONE, .requant_multipliers = NULL, .requant_shifts = NULL, .activation = NYA_ACT_RELU, .lut = NULL, .clamp_min = 0, .clamp_max = 255, .input2 = NYA_TENSOR_NONE },
    { .type = NYA_OP_DENSE, .input = 4u, .output = 5u, .weights = 10u, .bias = 11u, .requant_multipliers = sensor_affect_n4_mult, .requant_shifts = sensor_affect_n4_shift, .activation = NYA_ACT_NONE, .lut = NULL, .clamp_min = 0, .clamp_max = 0, .input2 = NYA_TENSOR_NONE }
};

const nya_model_t nya_model_sensor_affect = {
    .name = "sensor_affect",
    .version = NYA_MODEL_VERSION,
    .tensor_count = 12u,
    .tensors = sensor_affect_tensors,
    .node_count = 5u,
    .nodes = sensor_affect_nodes,
    .input = 0u,
    .output = 5u,
    .arena_bytes = 64u,
};
