/* Boot never starts a list. The CART ISR echoes messages and increments
 * the counter. A retained register value or a poll is not an interrupt. */
static void tbrg_wait_start(void)
{
    debugf(TAG ",READY,aux=54425247\n");
    uint32_t seen=sc64aux_irq_count();
    for (;;) {
        uint32_t now=sc64aux_irq_count();
        if (now!=seen) {
            uint32_t message=sc64aux_last_message();
            if (now==sc64aux_irq_count()) {
                if (message==0x54425247u) break;
                seen=now;
            }
        }
        wait_ms(1);
    }
    debugf(TAG ",START,aux=54425247\n");
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
