#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"
#define VI_CURRENT (*(volatile uint32_t *)0xa4400010u)
static uint32_t crc;
static void emit(const char *fmt,...){char b[240];va_list a;va_start(a,fmt);int n=vsnprintf(b,sizeof(b),fmt,a);va_end(a);if(n<0||n>=(int)sizeof(b))return;uint32_t c=~crc;for(int i=0;i<n;i++){c^=(uint8_t)b[i];for(int j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));}crc=~c;debugf("%s",b);}
static inline uint32_t count(void){uint32_t n;__asm__ volatile("mfc0 %0,$9":"=r"(n)::"memory");return n;}
/* Fixed 512 dependent integer adds; ratio assumes one add issues per PClock. */
static uint32_t __attribute__((noinline)) run(void){uint32_t x=0;__asm__ volatile(".set push\n.set noreorder\n.rept 512\naddiu %0,%0,1\n.endr\n.set pop":"+r"(x));return x;}
static uint32_t __attribute__((noinline)) run256(void){uint32_t x=0;__asm__ volatile(".set push\n.set noreorder\n.rept 256\naddiu %0,%0,1\n.endr\n.set pop":"+r"(x));return x;}
int main(void){
 t64_crash_recovery_install();debug_init_usblog();debug_init_emulog();sc64aux_init(NULL);wait_ms(3000);
 t64_status_init("cycle_base", T64_BUILD_SHA);
 display_init(RESOLUTION_320x240,DEPTH_16_BPP,2,GAMMA_NONE,FILTERS_RESAMPLE);
 uint32_t tv=get_tv_type(), prev=VI_CURRENT & 1023u, start=count(), last=prev; unsigned wraps=0;
 while(wraps<121 && (uint32_t)(count()-start)<160000000u){uint32_t cur=VI_CURRENT & 1023u;if(cur<prev && prev>400){wraps++;if(wraps==1)start=count();}prev=cur;last=cur;}
 uint32_t end=count();
 /* A fixed 100,000-call loop, observed simultaneously by Count and VI.
    VI wraps quantize its duration to within one field at either endpoint. */
 const unsigned loops=100000; unsigned loop_wraps=0; uint32_t sum=0;
 prev=VI_CURRENT & 1023u; uint32_t loop_start=count();
 for(unsigned i=0;i<loops;i++){sum+=run();uint32_t cur=VI_CURRENT & 1023u;if(cur<prev && prev>400)loop_wraps++;prev=cur;}
 uint32_t loop_end=count();
 uint32_t a[11],b[11],v[11],c[11],d[11],w[11];run();run256();disable_interrupts();for(int i=0;i<11;i++){c[i]=count();w[i]=run256();d[i]=count();a[i]=count();v[i]=run();b[i]=count();}enable_interrupts();
 emit("T64CYCLE,START,tv=%" PRIu32 ",wraps=%u,vi_start=%" PRIu32 ",vi_end=%" PRIu32 ",vi_last=%" PRIu32 "\n",tv,wraps,start,end,last);
 emit("T64CYCLE,LOOP,iterations=%u,sum=%" PRIu32 ",start=%" PRIu32 ",end=%" PRIu32 ",wraps=%u\n",loops,sum,loop_start,loop_end,loop_wraps);
 for(int i=0;i<11;i++)emit("T64CYCLE,SAMPLE,seq=%d,start=%" PRIu32 ",end=%" PRIu32 ",value=%" PRIu32 ",short_start=%" PRIu32 ",short_end=%" PRIu32 ",short_value=%" PRIu32 "\n",i,a[i],b[i],v[i],c[i],d[i],w[i]);
 debugf("T64CYCLE,DONE,rows=11,crc32=%08" PRIx32 "\n",crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
