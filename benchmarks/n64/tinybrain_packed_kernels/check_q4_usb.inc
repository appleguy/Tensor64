/* USB entry for the existing Q4S same-link comparison. No carrier, model,
 * SD commands or PI profile changes. Use the ordinary AUX IRQ handler. */
#include <rsp.h>

static unsigned qi_start(void)
{
    /* Ignore a previously latched command. Only a new IRQ can start the run.
     * Read the message between two observations of the same IRQ generation. */
    const unsigned token = 0x54425149u;
    unsigned seen = sc64aux_irq_count();
    debugf("TBQI,READY,aux=54425149\n");
    for (;;) {
        unsigned now = sc64aux_irq_count();
        if (seen != now) {
            unsigned word = sc64aux_last_message();
            if (now == sc64aux_irq_count()) {
                if (word == token) return sc64aux_pi_reset_count();
                seen = now;
            }
        }
        wait_ms(1);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_q4_issue", "tbqi29");
    const unsigned usb = sc64aux_ready();
    if (usb) debug_init_usblog();
    else debug_init_isviewer();
    t64_status_update(&(t64_status_data){.phase="Q4S issue"});
    /* Every AUX IRQ, including the start token, runs the common recovery
     * prologue. Count any EXTRA resets from acceptance through the drain. */
    const unsigned initial = usb ? qi_start() : sc64aux_pi_reset_count();
    if (usb) debugf("TBQI,START,aux=54425149\n");
    debugf("TBQI,PLAN,build=tbqi29,usb=%u,hz=%u,cases=8,packets=16,bytes=28416\n",
           usb, (unsigned)TICKS_PER_SECOND);

    unsigned bad = qi_checks();
    /* Successful epochs already paid their drains. On failure make a
     * bounded drain attempt and keep every static buffer in custody. */
    if (bad) (void)lean_drain(&sp);
    const unsigned mask = SP_STATUS_HALTED | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL;
    unsigned drain = !sp.loaded && (*SP_STATUS & mask) == SP_STATUS_HALTED;
    unsigned aux = sc64aux_ready(), resets = sc64aux_pi_reset_count() - initial;
    if (sp.failed || !drain || aux != usb || resets || qs_checked != 52 ||
        qs_integers != 18688 || qs_outputs != 3328) ++bad;
    if (bad)
        debugf("TBQI,FAIL,bad=%u,drain=%u,aux=%u,resets=%u\n", bad, drain, aux, resets);
    else
        debugf("TBQI,END,cases=8,bad=0,drain=1,aux=%u,resets=0\n", aux);
    t64_status_idle(NULL,"tinybrain_q4_issue","tbqi29",bad ? "FAILED" : "DONE");
    for (;;) {
        sc64aux_poll();
        wait_ms(1);
    }
}
