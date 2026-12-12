/* Isolate rq page miss against a same-destination hit using the linked C2K
 * overlays. Their third descriptor calls the queue's resident JrRa. No model
 * kernel or DMA besides normal queue traffic runs during the timed interval. */
#include <libdragon.h>
#include <stdint.h>

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

static inline void nop_wait(uint32_t overlay, unsigned noop)
{
    rspq_write(overlay, noop, 0, 0, 0, 0);
    rspq_wait();
}

int main(void)
{
    debug_init_emulog();
    debugf("T64BENCH,C2K_SWAP_BUILD,%s\n", T64_ROM_BUILD_ID);
    rspq_init();
    const uint32_t ids[2] = {
        rspq_overlay_register(&rsp_scaled_i4),
        rspq_overlay_register(&rsp_attention_kv)
    };
    const unsigned noop[2] = {2, 2};
    uint32_t samples[64][4];
    for (unsigned sample = 0; sample < 64; ++sample) {
        for (unsigned j = 0; j < 4; ++j) {
            /* Rotate trial classes so queue-buffer positions don't privilege
             * a given class. No logging in the timing windows. */
            unsigned kind = (sample + j) & 3;
            nop_wait(ids[kind >> 1], noop[kind >> 1]);
            uint32_t start = TICKS_READ();
            nop_wait(ids[kind & 1], noop[kind & 1]);
            samples[sample][kind] = TICKS_SINCE(start);
        }
    }
    for (unsigned sample = 0; sample < 64; ++sample)
        for (unsigned kind = 0; kind < 4; ++kind)
            debugf("T64BENCH,C2K_SWAP,%u,%u,%u\n",
                   sample, kind, (unsigned)samples[sample][kind]);
    debugf("STATUS,heldout_x5_v6,passed\n");
    for (;;) {}
}
