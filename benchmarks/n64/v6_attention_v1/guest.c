#include <libdragon.h>
#include "fixture.h"
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"

typedef struct {
    uint32_t start, end, qk, soft, av;
    unsigned groups, bad;
} sample;

static inline uint32_t count_read(void)
{
    uint32_t value;
    __asm__ volatile("mfc0 %0,$9" : "=r"(value) :: "memory");
    return value;
}

static __attribute__((noinline)) void scalar_lean(int live)
{
    tb_v6_scalar(query, keys, values, CAP, live, result, scores);
}

static __attribute__((noinline)) void grouped_lean(int live)
{
    tb_v6_grouped(query, keys, values, CAP, live, result, scores);
}

static __attribute__((noinline)) void scalar_stamped(int live, sample *s)
{
    for (int kv = 0; kv < KV_COUNT; ++kv) {
        const uint16_t *k = keys + kv * CAP * WIDTH;
        const uint16_t *v = values + kv * CAP * WIDTH;
        for (int h = kv * 3; h < kv * 3 + 3; ++h) {
            const uint32_t a = count_read();
            tb_v6_scalar_qk(query + h * WIDTH, k, live, scores);
            const uint32_t b = count_read();
            softmax(scores, live);
            const uint32_t c = count_read();
            tb_v6_scalar_av(v, live, result + h * WIDTH, scores);
            const uint32_t d = count_read();
            s->qk += b - a;
            s->soft += c - b;
            s->av += d - c;
        }
    }
    s->groups = QUERY_COUNT;
}

static __attribute__((noinline)) void grouped_stamped(int live, sample *s)
{
    for (int kv = 0; kv < KV_COUNT; ++kv) {
        const uint16_t *k = keys + kv * CAP * WIDTH;
        const uint16_t *v = values + kv * CAP * WIDTH;
        const uint32_t a = count_read();
        tb_v6_grouped_qk(query + kv * 3 * WIDTH, k, live, CAP, scores);
        const uint32_t b = count_read();
        tb_v6_grouped_softmax(scores, CAP, live);
        const uint32_t c = count_read();
        tb_v6_grouped_av(v, live, CAP, result + kv * 3 * WIDTH, scores);
        const uint32_t d = count_read();
        s->qk += b - a;
        s->soft += c - b;
        s->av += d - c;
    }
    s->groups = KV_COUNT;
}

static __attribute__((noinline)) void calibrate(uint32_t *lo, uint32_t *hi)
{
    *lo = UINT32_MAX;
    *hi = 0;
    for (int i = 0; i < 64; ++i) {
        const uint32_t a = count_read();
        const uint32_t dt = count_read() - a;
        if (dt < *lo) *lo = dt;
        if (dt > *hi) *hi = dt;
    }
}

static unsigned run_case(int live, unsigned *cases)
{
    sample samples[2][4] = {0};
    uint32_t pre_min, pre_max, post_min, post_max;
    unsigned errors = 0;

    prepare(CAP, 0x527d8b13u);
    oracle(query, keys, values, CAP, live, want, scores);
    calibrate(&pre_min, &pre_max);
    for (int mode = 0; mode < 2; ++mode) {
        /* Same untimed lead-in and ABBA order in both modes. */
        grouped_lean(live);
        scalar_lean(live);
        for (int rep = 0; rep < 4; ++rep) {
            sample *s = &samples[mode][rep];
            const bool grouped = rep == 1 || rep == 2;
            if (!mode) {
                if (grouped) {
                    s->start = count_read();
                    grouped_lean(live);
                    s->end = count_read();
                } else {
                    s->start = count_read();
                    scalar_lean(live);
                    s->end = count_read();
                }
            } else if (grouped) {
                s->start = count_read();
                grouped_stamped(live, s);
                s->end = count_read();
            } else {
                s->start = count_read();
                scalar_stamped(live, s);
                s->end = count_read();
            }
            s->bad = mismatches();
            errors += s->bad != 0;
            ++*cases;
        }
    }
    calibrate(&post_min, &post_max);
    debugf("ATTN,CAL,live=%d,pre_min=%u,pre_max=%u,post_min=%u,post_max=%u\n",
           live, (unsigned)pre_min, (unsigned)pre_max, (unsigned)post_min, (unsigned)post_max);
    for (int mode = 0; mode < 2; ++mode)
        for (int rep = 0; rep < 4; ++rep) {
            const sample *s = &samples[mode][rep];
            debugf("ATTN,TIME,live=%d,mode=%s,rep=%d,arm=%s,start=%u,end=%u,"
                   "wall=%u,qk=%u,soft=%u,av=%u,groups=%u,bad=%u\n",
                   live, mode ? "stamped" : "lean", rep,
                   rep == 1 || rep == 2 ? "grouped" : "scalar",
                   (unsigned)s->start, (unsigned)s->end, (unsigned)(s->end - s->start),
                   (unsigned)s->qk, (unsigned)s->soft, (unsigned)s->av, s->groups, s->bad);
        }
    return errors;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_attention_v1", "v6attn1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "FP16 attention"});
    debugf("ATTN,BOOT,build=v6attn1,ctx=128,heads=12,kv=4,dim=64,count_hz=46875000\n");
    unsigned cases = 0, errors = 0;
    for (unsigned i = 0; i < sizeof(live_cases) / sizeof(*live_cases); ++i)
        errors += run_case(live_cases[i], &cases);
    t64_status_update(&(t64_status_data){.phase = "Done", .verification = errors ? "FAIL" : "PASS"});
    debugf("ATTN,END,cases=%u,errors=%u\n", cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
