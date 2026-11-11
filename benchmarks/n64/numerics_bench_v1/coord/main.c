#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_coord);
DEFINE_RSP_UCODE(rsp_irq);
enum { REPS = 31, LIMIT = 10000, POLLS = 256 };
typedef struct { uint32_t baseline_start, baseline_end, launch_start, launch_end;
    uint32_t signal_start, signal_end, poll_start, poll_end, empty_start, empty_end, status, ok; } sample_t;
static sample_t samples[REPS];
typedef struct { uint32_t base0, base1, wb0, wb1, in0, in1, out0, out1, inv0, inv1, ok; } cache_sample_t;
static cache_sample_t cache_samples[REPS];
static uint32_t src[1024] __attribute__((aligned(16)));
static uint32_t dst_storage[1032] __attribute__((aligned(16)));
static uint32_t transcript_crc;
static void emit(const char *fmt, ...) {
    char line[512];
    va_list ap; va_start(ap, fmt); int n=vsnprintf(line, sizeof(line), fmt, ap); va_end(ap);
    if (n<0 || n>=(int)sizeof(line)) return;
    uint32_t c=~transcript_crc;
    for (const unsigned char *p=(const unsigned char *)line; *p; p++) {
        c^=*p;
        for (unsigned j=0; j<8; j++) c=(c>>1) ^ (0xedb88320u & (uint32_t)-(int32_t)(c&1u));
    }
    transcript_crc=~c;
    debugf("%s", line);
}
static bool dma_idle(void) { for (unsigned i=0; i<LIMIT; i++) if (!*SP_DMA_BUSY && !*SP_DMA_FULL) return true; return false; }

static inline uint32_t count(void) { uint32_t v; __asm__ volatile("mfc0 %0,$9" : "=r"(v) :: "memory"); return v; }
typedef struct { uint32_t start, end, seen, ready, halted; } irq_sample_t;
static irq_sample_t irq_samples[REPS];
static volatile uint32_t irq_seen, irq_at;
static void irq_handler(void) { irq_at=count(); irq_seen++; *SP_STATUS=SP_WSTATUS_CLEAR_INTR; }
static bool wait_status(uint32_t bit) { for (unsigned i=0;i<LIMIT;i++) if (*SP_STATUS & bit) return true; return false; }

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("coord", T64_BUILD_SHA);
    bool usb = debug_init_usblog();
    bool emu = debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    emit("T64COORD,BOOT\n");
    rsp_init();
    rsp_load(&rsp_coord);
    emit("T64COORD,LOADED\n");
    unsigned errors=0;
    for (unsigned i=0;i<REPS;i++) {
        sample_t *s=&samples[i];
        disable_interrupts();
        *SP_STATUS = SP_WSTATUS_CLEAR_SIG0 | SP_WSTATUS_CLEAR_SIG1 | SP_WSTATUS_CLEAR_SIG2 | SP_WSTATUS_CLEAR_BROKE | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_INTR_BREAK;
        *SP_PC = 0;
        s->baseline_start=count(); s->baseline_end=count();
        s->launch_start=count();
        *SP_STATUS=SP_WSTATUS_CLEAR_HALT;
        bool launched=wait_status(SP_STATUS_SIG2);
        s->launch_end=count();
        s->signal_start=count();
        *SP_STATUS=SP_WSTATUS_SET_SIG0;
        bool signalled=wait_status(SP_STATUS_SIG1);
        s->signal_end=count();
        bool halted=wait_status(SP_STATUS_HALTED);
        s->status=*SP_STATUS;
        s->poll_start=count();
        for (unsigned j=0;j<POLLS;j++) __asm__ volatile("lw $zero,0(%0)" :: "r"(SP_STATUS) : "memory");
        s->poll_end=count();
        s->empty_start=count();
        for (unsigned j=0;j<POLLS;j++) __asm__ volatile("nop" ::: "memory");
        s->empty_end=count();
        s->ok=launched && signalled && halted && (s->status & SP_STATUS_BROKE);
        enable_interrupts();
        if (!s->ok) { errors++; break; }
    }
    for (unsigned rep=0; rep<REPS && !errors; rep++) {
        cache_sample_t *s=&cache_samples[rep];
        uint32_t *dst=dst_storage+4;
        for (unsigned j=0; j<1024; j++) { src[j]=0x13579bdfu ^ (j*0x01010101u) ^ rep; dst[j]=0; }
        for (unsigned j=0; j<4; j++) { dst_storage[j]=0x55aa1234u; dst_storage[1028+j]=0xa55a4321u; }
        data_cache_hit_writeback_invalidate(dst_storage, sizeof(dst_storage));
        disable_interrupts();
        s->base0=count(); s->base1=count();
        s->wb0=count(); data_cache_hit_writeback(src, sizeof(src)); s->wb1=count();
        s->in0=count(); rsp_load_data(src, sizeof(src), 0); bool in_ok=dma_idle(); s->in1=count();
        s->out0=count(); rsp_read_data(dst, 4096, 0); bool out_ok=dma_idle(); s->out1=count();
        s->inv0=count(); data_cache_hit_invalidate(dst, 4096); s->inv1=count();
        enable_interrupts();
        bool ok=in_ok && out_ok;
        for (unsigned j=0; j<1024; j++) if (dst[j] != (0x13579bdfu ^ (j*0x01010101u) ^ rep)) ok=false;
        for (unsigned j=0; j<4; j++) if (dst_storage[j]!=0x55aa1234u || dst_storage[1028+j]!=0xa55a4321u) ok=false;
        s->ok=ok;
        if (!ok) errors++;
    }
    rsp_load(&rsp_irq);
    register_SP_handler(irq_handler);
    set_SP_interrupt(1);
    for (unsigned rep=0; rep<REPS && !errors; rep++) {
        irq_sample_t *s=&irq_samples[rep];
        disable_interrupts();
        *SP_STATUS=SP_WSTATUS_CLEAR_SIG0 | SP_WSTATUS_CLEAR_SIG2 | SP_WSTATUS_CLEAR_BROKE | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_INTR_BREAK;
        *SP_PC=0;
        irq_seen=0; irq_at=0;
        *SP_STATUS=SP_WSTATUS_CLEAR_HALT;
        s->ready=wait_status(SP_STATUS_SIG2);
        enable_interrupts();
        s->start=count();
        *SP_STATUS=SP_WSTATUS_SET_SIG0;
        for (unsigned j=0; j<LIMIT && !irq_seen; j++) __asm__ volatile("" ::: "memory");
        s->end=irq_at; s->seen=irq_seen; s->halted=wait_status(SP_STATUS_HALTED);
        *SP_STATUS=SP_WSTATUS_CLEAR_INTR;
        if (!s->ready || s->seen!=1 || !s->halted) errors++;
    }
    set_SP_interrupt(0);
    unregister_SP_handler(irq_handler);
    emit("T64COORD,START,reps=%u,polls=%u,usb=%u,emu=%u\n", REPS, POLLS, usb, emu);
    for (unsigned i=0;i<REPS;i++) {
        sample_t *s=&samples[i];
        emit("T64COORD,SAMPLE,rep=%u,baseline=%" PRIu32 ":%" PRIu32 ",launch=%" PRIu32 ":%" PRIu32 ",signal=%" PRIu32 ":%" PRIu32 ",poll=%" PRIu32 ":%" PRIu32 ",empty=%" PRIu32 ":%" PRIu32 ",status=%" PRIu32 ",ok=%" PRIu32 "\n",i,s->baseline_start,s->baseline_end,s->launch_start,s->launch_end,s->signal_start,s->signal_end,s->poll_start,s->poll_end,s->empty_start,s->empty_end,s->status,s->ok);
    }
    for (unsigned i=0; i<REPS; i++) {
        cache_sample_t *s=&cache_samples[i];
        emit("T64CACHE,SAMPLE,rep=%u,base=%" PRIu32 ":%" PRIu32 ",wb=%" PRIu32 ":%" PRIu32 ",in=%" PRIu32 ":%" PRIu32 ",out=%" PRIu32 ":%" PRIu32 ",inv=%" PRIu32 ":%" PRIu32 ",ok=%" PRIu32 "\n",i,s->base0,s->base1,s->wb0,s->wb1,s->in0,s->in1,s->out0,s->out1,s->inv0,s->inv1,s->ok);
    }
    for (unsigned i=0; i<REPS; i++) {
        irq_sample_t *s=&irq_samples[i];
        emit("T64IRQ,SAMPLE,rep=%u,start=%" PRIu32 ",end=%" PRIu32 ",ready=%" PRIu32 ",seen=%" PRIu32 ",halted=%" PRIu32 "\n",i,s->start,s->end,s->ready,s->seen,s->halted);
    }
    debugf("T64COORD,DONE,errors=%u,crc32=%08" PRIx32 "\n",errors,transcript_crc);
    for (;;) { uint32_t m=sc64aux_poll(); if (m==T64_AUX_REBOOT_ALT || m==SC64_AUX_REBOOT) sc64aux_reboot(); wait_ms(5); }
}
