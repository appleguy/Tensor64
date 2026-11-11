#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"

DEFINE_RSP_UCODE(rsp_coord);
enum { REPS = 31, LIMIT = 10000, POLLS = 256 };
typedef struct { uint32_t baseline_start, baseline_end, launch_start, launch_end;
    uint32_t signal_start, signal_end, poll_start, poll_end, empty_start, empty_end, status, ok; } sample_t;
static sample_t samples[REPS];
static inline uint32_t count(void) { uint32_t v; __asm__ volatile("mfc0 %0,$9" : "=r"(v) :: "memory"); return v; }
static bool wait_status(uint32_t bit) { for (unsigned i=0;i<LIMIT;i++) if (*SP_STATUS & bit) return true; return false; }

int main(void) {
    t64_crash_recovery_install();
    bool usb = debug_init_usblog();
    bool emu = debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    debugf("T64COORD,BOOT\n");
    rsp_init();
    rsp_load(&rsp_coord);
    debugf("T64COORD,LOADED\n");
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
    debugf("T64COORD,START,reps=%u,polls=%u,usb=%u,emu=%u\n", REPS, POLLS, usb, emu);
    for (unsigned i=0;i<REPS;i++) {
        sample_t *s=&samples[i];
        debugf("T64COORD,SAMPLE,rep=%u,baseline=%" PRIu32 ":%" PRIu32 ",launch=%" PRIu32 ":%" PRIu32 ",signal=%" PRIu32 ":%" PRIu32 ",poll=%" PRIu32 ":%" PRIu32 ",empty=%" PRIu32 ":%" PRIu32 ",status=%" PRIu32 ",ok=%" PRIu32 "\n",i,s->baseline_start,s->baseline_end,s->launch_start,s->launch_end,s->signal_start,s->signal_end,s->poll_start,s->poll_end,s->empty_start,s->empty_end,s->status,s->ok);
    }
    debugf("T64COORD,DONE,errors=%u\n",errors);
    for (;;) { uint32_t m=sc64aux_poll(); if (m==T64_AUX_REBOOT_ALT || m==SC64_AUX_REBOOT) sc64aux_reboot(); wait_ms(5); }
}
