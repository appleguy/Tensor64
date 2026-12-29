/* Exercise the actual firmware wait loop with synthetic interrupt arrivals. */
#include <assert.h>
#include <stdint.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>

#define TAG "TBRG"
static const uint32_t start=0x54425247;
static uint32_t irq, message, step, ready, started;
static int inject;
static jmp_buf reboot;

static uint32_t sc64aux_irq_count(void) { return irq; }
static uint32_t sc64aux_last_message(void)
{
    uint32_t m=message;
    if (step==5) {
        /* Replace a matching message while the guest samples the IRQ. */
        ++irq;
        message=0xff000000u;
    }
    return m;
}
static void debugf(const char *s)
{
    if (!strcmp(s,"TBRG,READY,aux=54425247\n")) {
        assert(!ready++);
    } else {
        assert(!strcmp(s,"TBRG,START,aux=54425247\n"));
        assert(ready && inject && step==8 && !started++);
    }
}
static void wait_ms(unsigned n)
{
    assert(n==1 && ready && !started);
    ++step;
    if (step==2) { ++irq; message=0xff000000u; }
    if (step==3) message=start; /* old data without a fresh interrupt */
    if (step==5) { ++irq; message=start; }
    if (step==8 && inject) { ++irq; message=start; }
    if (step==12) longjmp(reboot,1);
}
#include "resident_follow_aux.inc"

int main(void)
{
    for (unsigned boot=0;boot<4;boot++) {
        irq=boot==3 ? UINT32_MAX : 0;
        message=start;
        ready=started=step=0;
        inject=boot&1;
        if (setjmp(reboot)==0) {
            tbrg_wait_start();
            assert(inject && started==1 && ready==1);
        } else {
            assert(!inject && started==0 && ready==1);
        }
    }
    puts("PASS cold and repeated boot, stale echo, unrelated IRQ, changed sample, fresh IRQ and wrap");
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
