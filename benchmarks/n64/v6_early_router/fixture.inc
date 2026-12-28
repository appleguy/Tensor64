#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { D = 768, EXPERTS = 24, EARLY = 8, POST = 4, WBYTES = (1+EXPERTS)*D*4 };
static const char arms[] = "soosossopppp";
enum { CASES = 2*(sizeof arms-1) };

static _Alignas(64) float residual[D], normalized[D], logits[EXPERTS];
static _Alignas(64) uint8_t norm_weights[D*4], router_weights[EXPERTS][D*4];
static _Alignas(64) struct {
    unsigned rank[EARLY];
    float chosen[EARLY], prob[POST];
} result;
static float want_norm[D], want_score[EXPERTS];
static unsigned want_rank[EXPERTS];

static uint32_t bits(float f)
{
    uint32_t u;
    memcpy(&u,&f,sizeof u);
    return u;
}

static void store_be(uint8_t *p, float f)
{
    const uint32_t u = bits(f);
    for (unsigned i = 0; i < 4; ++i)
        p[i] = (uint8_t)(u >> (24-8*i));
}

static inline float load_be(const uint8_t *p)
{
    float value;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    memcpy(&value,p,sizeof value);
#else
    const uint32_t u = (uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 |
                       (uint32_t)p[2]<<8 | (uint32_t)p[3];
    memcpy(&value,&u,sizeof value);
#endif
    return value;
}

static uint32_t pattern(uint32_t i)
{
    i ^= i>>16;
    i *= UINT32_C(0x7feb352d);
    i ^= i>>15;
    i *= UINT32_C(0x846ca68b);
    return i ^ (i>>16);
}

static float val(uint32_t i, float scale)
{
    return ((int)(pattern(i)&2047)-1024)*scale;
}

static void prepare(bool ties)
{
    for (unsigned i = 0; i < D; ++i) {
        residual[i] = val(i+0x5726,0x1p-9f);
        const float norm = val(i+0xa470,0x1p-10f);
        store_be(norm_weights+4*i,norm);
    }
    residual[0] = 1.0f;
    residual[1] = -1.0f;
    residual[2] = 0.0f;
    residual[3] = -0.0f;
    store_be(norm_weights,1.0f);
    store_be(norm_weights+4,-1.0f);
    for (unsigned e = 0; e < EXPERTS; ++e)
        for (unsigned i = 0; i < D; ++i) {
            const float weight = ties
                ? (i == 0 ? (float)(3-(int)(e/3)) : ((e+i)&1 ? -0.0f : 0.0f))
                : val(e*D+i+0xecd4,0x1p-13f);
            store_be(router_weights[e]+4*i,weight);
        }
}

/* Scalar mathematical control with each FP32 operation committed explicitly.
 * Sort all IDs by score and ID independently of the timed repeated argmax. */
static void oracle(void)
{
    volatile float ss = 0.0f;
    for (unsigned i = 0; i < D; ++i) {
        volatile float square = residual[i]*residual[i];
        ss += square;
    }
    volatile float mean = ss/D;
    volatile float eps = mean+1e-5f;
    volatile float root = sqrtf(eps);
    volatile float inv = 1.0f/root;
    for (unsigned i = 0; i < D; ++i) {
        volatile float scaled = residual[i]*inv;
        want_norm[i] = scaled*load_be(norm_weights+4*i);
    }
    for (unsigned e = 0; e < EXPERTS; ++e) {
        volatile float sum = 0.0f;
        for (unsigned i = 0; i < D; ++i) {
            volatile float prod = want_norm[i]*load_be(router_weights[e]+4*i);
            sum += prod;
        }
        want_score[e] = sum;
        unsigned pos = e;
        while (pos && want_score[want_rank[pos-1]] < sum) {
            want_rank[pos] = want_rank[pos-1];
            --pos;
        }
        want_rank[pos] = e;
    }
}
