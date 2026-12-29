#include <stdint.h>
/* Once on admitted prefill fanout. Empty on zero support. */
static inline void mr_choose(const unsigned fan[24], const uint8_t *prior,
                             uint8_t *next, unsigned count)
{
    (void)prior;
    uint32_t used[1]={0};
    for (unsigned rank=0;rank<count;++rank) {
        unsigned best=24, score=0;
        for (unsigned i=0;i<24;++i) {
            const unsigned e=i;
            if (fan[e]>score && !(used[e/32] & (1u<<(e%32)))) {
                score=fan[e];
                best=e;
            }
        }
        next[rank]=(uint8_t)best;
        if (best<24) used[best/32]|=1u<<(best%32);
    }
}
