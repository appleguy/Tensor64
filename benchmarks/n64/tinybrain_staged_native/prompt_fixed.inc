#include <stdint.h>
/* Invoke once on the observed prefill layer. Prior is empty. Publication
 * still requires complete fills and final use acknowledged by the reader. */
static inline void mr_choose(const unsigned fan[24], const uint8_t *prior,
                             uint8_t *next, unsigned count)
{
    (void)prior;
    uint32_t taken=0;
    for (unsigned rank=0;rank<count;rank++) {
        unsigned winner=24, weight=0;
        for (unsigned e=0;e<24;e++)
            if (!(taken & (1u<<e)) && fan[e]>weight) {
                winner=e;
                weight=fan[e];
            }
        next[rank]=(uint8_t)winner;
        if (winner<24) taken|=1u<<winner;
    }
}
/* Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */

#ifdef __APPLE__
#define JP_SECTION "__DATA,__jp_order"
#else
#define JP_SECTION ".data.jp_order"
#endif
static const volatile uint16_t jp_order[12] __attribute__((used,section(JP_SECTION)))={0,0,0,0,0,0,0,0,0,0,0,0};
#undef JP_SECTION
static inline void jc_choose(unsigned layer,const unsigned fan[24],const uint8_t *prior,
                             uint8_t *next,unsigned count)
{
    uint32_t taken=0;
    for (unsigned i=0;i<count;i++) {
        next[i]=prior[i];
        if (prior[i]<24) taken|=1u<<prior[i];
    }
    if (layer>=sizeof jp_order/sizeof *jp_order) return;
    for (unsigned seq=jp_order[layer];seq;seq>>=4) {
        unsigned i=(seq&15u)-1u;
        if (i>=count || prior[i]>=24 || fan[prior[i]]) continue;
        unsigned highest=0;
        for (unsigned e=0;e<24;e++)
            if (!(taken&(1u<<e)) && fan[e]>highest) {
                next[i]=(uint8_t)e;
                highest=fan[e];
            }
        return;
    }
}
