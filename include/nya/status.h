#ifndef NYA_STATUS_H
#define NYA_STATUS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum nya_status {
    NYA_OK = 0,
    NYA_ERR_ARG = 1,
    NYA_ERR_UNSUPPORTED = 2,
    NYA_ERR_ARENA_TOO_SMALL = 3,
    NYA_ERR_ARENA_ALIGN = 4,
    NYA_ERR_SHAPE = 5,
    NYA_ERR_RANGE = 6,
    NYA_ERR_MODEL = 7
} nya_status_t;

const char *nya_status_str(nya_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* NYA_STATUS_H */
