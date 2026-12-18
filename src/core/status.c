#include "nya/status.h"

const char *nya_status_str(nya_status_t status)
{
    switch (status) {
    case NYA_OK:
        return "ok";
    case NYA_ERR_ARG:
        return "invalid argument";
    case NYA_ERR_UNSUPPORTED:
        return "unsupported";
    case NYA_ERR_ARENA_TOO_SMALL:
        return "arena too small";
    case NYA_ERR_ARENA_ALIGN:
        return "arena misaligned";
    case NYA_ERR_SHAPE:
        return "shape mismatch";
    case NYA_ERR_RANGE:
        return "value out of range";
    case NYA_ERR_MODEL:
        return "malformed model";
    default:
        return "unknown status";
    }
}
