#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"

enum { REPS=9, SIZES=10, WORDS=1024, LIMIT=100000 };
typedef struct { uint32_t size, rep, direction, lower, upper, ok; } sample_t;
static sample_t rows[REPS*SIZES*2];
static uint32_t src[WORDS] __attribute__((aligned(16)));
static uint32_t dest[WORDS+8] __attribute__((aligned(16)));
static uint32_t crc;
typedef struct { uint32_t rep, t0, t1, t2, t3, t4, t5, busy1, full1, busy2, full2, polls, ok; } queue_sample_t;
static queue_sample_t queue_rows[31];
static inline uint32_t count(void) { uint32_t v; __asm__ volatile("mfc0 %0,$9":"=r"(v)::"memory"); return v; }
static bool idle(void) { for (unsigned i=0;i<LIMIT;i++) if (!*SP_DMA_BUSY && !*SP_DMA_FULL) return true; return false; }
static void emit(const char *fmt, ...) {
    char line[300]; va_list ap; va_start(ap,fmt); int n=vsnprintf(line,sizeof(line),fmt,ap); va_end(ap);
    if (n<0 || n>=(int)sizeof(line)) return;
    uint32_t c=~crc; for (const unsigned char *p=(unsigned char *)line;*p;p++) { c^=*p; for (unsigned j=0;j<8;j++) c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1u)); }
    crc=~c; debugf("%s",line);
}
static uint32_t pattern(unsigned i, unsigned rep) { return 0x1f2e3d4cu ^ (i*0x01020305u) ^ rep; }
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("dma_service", T64_BUILD_SHA);
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000); rsp_init();
    volatile uint32_t *dmem=(volatile uint32_t *)0xa4000000u;
    unsigned errors=0, seq=0;
    for (unsigned rep=0;rep<REPS && !errors;rep++) for (unsigned k=0;k<SIZES && !errors;k++) for (unsigned dir=0;dir<2 && !errors;dir++) {
        unsigned bytes=8u<<k, words=bytes/4; sample_t *r=&rows[seq++]; r->size=bytes; r->rep=rep; r->direction=dir;
        uint32_t low=0, high=2048, last_busy=0, first_done=0xffffffffu;
        bool ok=true;
        for (unsigned trial=0;trial<12 && ok;trial++) {
            for (unsigned j=0;j<WORDS;j++) { src[j]=pattern(j,rep); dmem[j]=dir ? pattern(j,rep) : 0xdeadbeefu; }
            for (unsigned j=0;j<WORDS+8;j++) dest[j]=0x9a6b4c3du;
            data_cache_hit_writeback(src,sizeof(src)); data_cache_hit_writeback_invalidate(dest,sizeof(dest));
            if (!idle()) { ok=false; break; }
            uint32_t delay = trial==0 ? high : (low+high)/2;
            disable_interrupts();
            *SP_DMA_SPADDR=0; *SP_DMA_RAMADDR=(uint32_t)(uintptr_t)(dir ? dest+4 : src) & 0x00ffffffu;
            uint32_t start=count(); if (dir) *SP_DMA_WRLEN=bytes-1; else *SP_DMA_RDLEN=bytes-1;
            uint32_t before; do { before=count(); } while ((uint32_t)(before-start)<delay);
            uint32_t busy=*SP_DMA_BUSY; uint32_t after=count();
            bool done=idle(); enable_interrupts();
            if (!done) { ok=false; break; }
            if (busy) { low=delay+1; if ((uint32_t)(before-start)>last_busy) last_busy=before-start; }
            else { high=delay; if ((uint32_t)(after-start)<first_done) first_done=after-start; }
            data_cache_hit_invalidate(dest,sizeof(dest));
            if (!dir) { for (unsigned j=0;j<WORDS;j++) if (dmem[j] != (j<words ? pattern(j,rep) : 0xdeadbeefu)) ok=false; }
            else { for (unsigned j=0;j<WORDS+8;j++) if (dest[j] != (j>=4 && j<4+words ? pattern(j-4,rep) : 0x9a6b4c3du)) ok=false; }
        }
        r->lower=last_busy; r->upper=first_done; r->ok=ok && first_done!=0xffffffffu;
        if (!r->ok) errors++;
    }
    emit("T64DMA,START,reps=%u,sizes=%u\n",REPS,SIZES);
    for (unsigned i=0;i<seq;i++) { sample_t *r=&rows[i]; emit("T64DMA,SAMPLE,seq=%u,rep=%" PRIu32 ",size=%" PRIu32 ",dir=%" PRIu32 ",lower=%" PRIu32 ",upper=%" PRIu32 ",ok=%" PRIu32 "\n",i,r->rep,r->size,r->direction,r->lower,r->upper,r->ok); }
    debugf("T64DMA,DONE,samples=%u,errors=%u,crc32=%08" PRIx32 "\n",seq,errors,crc);
    crc=0; errors=0; unsigned completed=0;
    for (unsigned rep=0;rep<31 && !errors;rep++) {
        queue_sample_t *r=&queue_rows[rep]; r->rep=rep;
        for (unsigned j=0;j<WORDS;j++) { src[j]=pattern(j,rep); dmem[j]=0xdeadbeefu; }
        data_cache_hit_writeback(src,sizeof(src));
        if (!idle()) { errors++; break; }
        uint32_t phys=(uint32_t)(uintptr_t)src & 0x00ffffffu;
        disable_interrupts();
        *SP_DMA_SPADDR=0; *SP_DMA_RAMADDR=phys;
        r->t0=count(); *SP_DMA_RDLEN=2047; r->t1=count();
        r->busy1=*SP_DMA_BUSY; r->full1=*SP_DMA_FULL;
        *SP_DMA_SPADDR=2048; *SP_DMA_RAMADDR=phys+2048;
        *SP_DMA_RDLEN=1023; r->t2=count();
        r->busy2=*SP_DMA_BUSY; r->full2=*SP_DMA_FULL;
        r->t3=count(); unsigned polls=0; while (*SP_DMA_FULL && polls<LIMIT) polls++; r->polls=polls; r->t4=count();
        bool ready=polls<LIMIT;
        if (ready) { *SP_DMA_SPADDR=3072; *SP_DMA_RAMADDR=phys+3072; *SP_DMA_RDLEN=1023; }
        bool done=ready && idle(); r->t5=count(); enable_interrupts();
        bool ok=done; for (unsigned j=0;j<WORDS;j++) if (dmem[j]!=pattern(j,rep)) ok=false;
        r->ok=ok; completed++; if (!ok) errors++;
    }
    emit("T64QUEUE,START,reps=%u\n",31);
    for (unsigned i=0;i<completed;i++) { queue_sample_t *r=&queue_rows[i]; emit("T64QUEUE,SAMPLE,rep=%" PRIu32 ",t0=%" PRIu32 ",t1=%" PRIu32 ",t2=%" PRIu32 ",t3=%" PRIu32 ",t4=%" PRIu32 ",t5=%" PRIu32 ",busy1=%" PRIu32 ",full1=%" PRIu32 ",busy2=%" PRIu32 ",full2=%" PRIu32 ",polls=%" PRIu32 ",ok=%" PRIu32 "\n",r->rep,r->t0,r->t1,r->t2,r->t3,r->t4,r->t5,r->busy1,r->full1,r->busy2,r->full2,r->polls,r->ok); }
    debugf("T64QUEUE,DONE,samples=%u,errors=%u,crc32=%08" PRIx32 "\n",completed,errors,crc);
    for (;;) { uint32_t m=sc64aux_poll(); if (m==T64_AUX_REBOOT_ALT || m==SC64_AUX_REBOOT) sc64aux_reboot(); wait_ms(5); }
}
