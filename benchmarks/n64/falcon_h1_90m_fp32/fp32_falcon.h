#ifndef FP32_FALCON_H
#define FP32_FALCON_H
#include <stddef.h>
#include <stdint.h>
#define FALCON_LAYERS 24
#define FALCON_D 512
#define FALCON_KVD 128 /* 2 kv heads x 64 */
#define FALCON_NH 24   /* mamba heads (head dim 32, state 64) */
typedef struct FalconCtx {
    int (*rd)(void *user, uint64_t byte_off, void *dst, uint32_t len);          /* weights, 0 on success */
    int (*kv_load)(void *user, int layer, int n, float *dst);                   /* positions 0..n-1 of layer: n*256 floats (k128,v128) */
    int (*kv_store)(void *user, int layer, int pos, const float *src);         /* 256 floats */
    void *user;
    float *ssm;        /* FALCON_LAYERS * 24*32*64 floats, zero at start */
    float *conv;       /* FALCON_LAYERS * 896*3 floats, zero at start */
    float *kv;         /* scratch: max_pos*256 floats for one layer */
    float x[512], xn[512], y[512], ao[512], q[512], att[512], g[768], u[768];
    float proj[1688], bc[896], sy[768];
    double sc[256];
    uint8_t buf[65536];
} FalconCtx;
int falcon_step(FalconCtx *c, int tok, int pos, float *hidden);
int falcon_argmax(FalconCtx *c, const float *hidden, int *best);
uint32_t falcon_crc(uint32_t crc, const void *p, size_t n);
uint64_t falcon_bank_bytes(void);
#endif
