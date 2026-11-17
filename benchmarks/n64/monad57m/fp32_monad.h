#ifndef FP32_MONAD_H
#define FP32_MONAD_H
#include <stddef.h>
#include <stdint.h>
typedef struct MonadCtx {
    int (*rd)(void *user, uint64_t byte_off, void *dst, uint32_t len); /* 0 on success */
    void *user;
    int window;        /* 0 = full context, else sliding window positions */
    float *cache;      /* (window or max_pos) * 64 * 2 * 256 floats */
    float x[256], xn[256], q[256], att[256], g[768], u[768];
    double sc[256];
    uint8_t buf[65536];
} MonadCtx;
int monad_step(MonadCtx *c, int tok, int pos, float *hidden);
int monad_argmax(MonadCtx *c, const float *hidden, int *best);
uint32_t monad_crc(uint32_t crc, const void *p, size_t n);
uint64_t monad_bank_bytes(void);
#endif
