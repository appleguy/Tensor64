/* Host-monotonic cross-check of Count frequency; USB latency is unbounded. */
#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"
static uint32_t crc;
static void emit(const char *fmt,...){char b[200];va_list a;va_start(a,fmt);int n=vsnprintf(b,sizeof(b),fmt,a);va_end(a);if(n<0||n>=(int)sizeof(b))return;uint32_t c=~crc;for(int i=0;i<n;i++){c^=(uint8_t)b[i];for(int j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));}crc=~c;debugf("%s",b);}
static uint32_t count(void){uint32_t n;__asm__ volatile("mfc0 %0,$9":"=r"(n)::"memory");return n;}
int main(void){
 t64_crash_recovery_install();debug_init_usblog();debug_init_emulog();sc64aux_init(NULL);wait_ms(3000);
 t64_status_init("clock", T64_BUILD_SHA);
 uint32_t prid;__asm__ volatile("mfc0 %0,$15":"=r"(prid));
 emit("T64CLOCK,START,samples=21,prid=%08" PRIx32 "\n",prid);
 for(unsigned i=0;i<21;i++){uint32_t c=count();emit("T64CLOCK,SAMPLE,seq=%u,count=%" PRIu32 "\n",i,c);if(i<20)wait_ms(500);}
 debugf("T64CLOCK,DONE,rows=21,crc32=%08" PRIx32 "\n",crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
