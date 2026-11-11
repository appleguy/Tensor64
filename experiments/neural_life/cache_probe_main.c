/* Controlled VR4300 CACHE 0x0D versus ordinary 64-bit stores.
 * KSEG0 aligned, fully overwrite each 16-byte line before consumers;
 * verify KSEG1 uncached output and separate guard lines. Ares only pending
 * real physical console clearance. NEVER apply to partially dirty VI lines.
 */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "../../benchmarks/n64/crash_recovery.h"
#define SCRATCH 2048
#define TRIALS 9
static uint32_t samples[2][TRIALS];
static void sort_u32(uint32_t a[TRIALS]){
    for(int i=0;i<TRIALS;i++)for(int j=i+1;j<TRIALS;j++)
        if(a[j]<a[i]){uint32_t t=a[i];a[i]=a[j];a[j]=t;}
}
static void run(bool cde,uint8_t *cached,uint8_t *raw,int iter,int *errors){
    uint8_t *producer=cached+16;
    uint8_t *consumer=raw+16;
    memset(raw,0x5a,SCRATCH+32);  /* uncached alias, BEFORE invalidation */
    data_cache_hit_invalidate(producer,SCRATCH);
    uint64_t w0=0x123456789abcdef0ull + (uint64_t)iter;
    uint64_t w1=0x0987654321123456ull ^ (uint64_t)iter;
    uint32_t start=TICKS_READ();
    for(int i=0;i<SCRATCH;i+=16){
        void *p=producer+i;
        if(cde){
            /* CACHE 0x0D creates dirty exclusive D line, then all 16 bytes
               are filled by consecutive 64-bit stores. The real CPU
               interrupt/preemption edge must be assessed separately. */
            __asm__ volatile(
                "cache 0x0d, 0(%0)\n\t"
                "sd %1, 0(%0)\n\t"
                "sd %2, 8(%0)\n\t"
                :: "r"(p),"r"(w0),"r"(w1):"memory");
        }else{
            volatile uint64_t *q=(volatile uint64_t *)p;
            q[0]=w0;q[1]=w1;
        }
    }
    data_cache_hit_writeback(producer,SCRATCH);
    samples[cde?1:0][iter]=(uint32_t)(TICKS_READ()-start);
    /* Read uncached physical memory and guard areas after producer sync. */
    for(int i=0;i<SCRATCH;i+=16){
        uint64_t got0,got1;
        memcpy(&got0,consumer+i,8);memcpy(&got1,consumer+i+8,8);
        if(got0!=w0 || got1!=w1)++*errors;
    }
    for(int i=0;i<16;i++){
        if(raw[i]!=0x5a || raw[16+SCRATCH+i]!=0x5a)++*errors;
    }
}
int main(void){
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_USB | DEBUG_FEATURE_LOG_EMU);
    timer_init();
    uint8_t *raw=malloc_uncached_aligned(16,SCRATCH+32);
    if(!raw){debugf("LIFE_CACHE,FAIL,alloc\n");for(;;)wait_ms(1000);}
    uint8_t *cached=CachedAddr(raw);
    wait_ms(1200);
    int errors=0;
    for(int k=0;k<TRIALS;k++)run(false,cached,raw,k,&errors);
    for(int k=0;k<TRIALS;k++)run(true,cached,raw,k,&errors);
    sort_u32(samples[0]);sort_u32(samples[1]);
    debugf("LIFE_CACHE,RESULT,bytes=%d,trials=%d,ordinary_median=%lu,cde_median=%lu,errors=%d\n",
        SCRATCH,TRIALS,(unsigned long)samples[0][TRIALS/2],
        (unsigned long)samples[1][TRIALS/2],errors);
    debugf("LIFE_CACHE,%s\n",errors?"FAIL":"PASS");
    for(;;)wait_ms(500);
}
