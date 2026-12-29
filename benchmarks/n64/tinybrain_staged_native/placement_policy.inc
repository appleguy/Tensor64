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
