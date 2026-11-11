#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"
DEFINE_RSP_UCODE(rsp_status);
DEFINE_RSP_UCODE(rsp_sema);
DEFINE_RSP_UCODE(rsp_mail);
enum { REPS=11, LIMIT=100000, MODES=3 };
typedef struct { uint32_t lo, hi, ok; } row_t;
static row_t rows[MODES][REPS];
static uint32_t crc;
static inline uint32_t count(void) { uint32_t v; __asm__ volatile("mfc0 %0,$9":"=r"(v)::"memory"); return v; }
static void emit(const char *fmt, ...) {
 char line[256]; va_list ap; va_start(ap,fmt); int n=vsnprintf(line,sizeof(line),fmt,ap); va_end(ap);
 if(n<0 || n>=(int)sizeof(line)) return;
 uint32_t c=~crc; for(int i=0;i<n;i++){c^=(uint8_t)line[i]; for(unsigned j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));} crc=~c; debugf("%s",line);
}
static bool wait_bit(uint32_t bit) { for(unsigned i=0;i<LIMIT;i++) if(*SP_STATUS&bit) return true; return false; }
int main(void) {
 t64_crash_recovery_install();
 t64_status_init("coord_spin", T64_BUILD_SHA);
 debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000); rsp_init();
 rsp_ucode_t *code[MODES]={&rsp_status,&rsp_sema,&rsp_mail}; volatile uint32_t *mail=(volatile uint32_t *)0xa4000000u;
 unsigned errors=0,done=0;
 for(unsigned mode=0;mode<MODES && !errors;mode++) {
  rsp_load(code[mode]);
  for(unsigned rep=0;rep<REPS && !errors;rep++) {
   uint32_t low=0,high=2048,lo=0,hi=0xffffffffu; bool ok=true;
   for(unsigned trial=0;trial<12 && ok;trial++) {
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_SIG0|SP_WSTATUS_CLEAR_SIG1|SP_WSTATUS_CLEAR_SIG2|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_INTR_BREAK;
    mail[0]=0; mail[1]=0; *SP_SEMAPHORE=0; uint32_t held=*SP_SEMAPHORE; (void)held;
    *SP_PC=0; *SP_STATUS=SP_WSTATUS_CLEAR_HALT;
    if(!wait_bit(SP_STATUS_SIG2)) {ok=false; break;}
    uint32_t delay=trial==0?high:(low+high)/2;
    disable_interrupts(); uint32_t start=count();
    if(mode==0) *SP_STATUS=SP_WSTATUS_SET_SIG0; else if(mode==1) *SP_SEMAPHORE=0; else mail[0]=1;
    uint32_t before; do {before=count();} while((uint32_t)(before-start)<delay);
    uint32_t ack=mode==2 ? mail[1] : (*SP_STATUS & SP_STATUS_SIG1);
    uint32_t after=count();
    if(ack) {high=delay; if(after-start<hi)hi=after-start;}
    else {low=delay+1; if(before-start>lo)lo=before-start;}
    if(mode==2) { unsigned n=0; while(!mail[1] && n++<LIMIT) {} if(n>=LIMIT) ok=false; }
    else if(!wait_bit(SP_STATUS_SIG1)) ok=false;
    if(!wait_bit(SP_STATUS_HALTED)) ok=false;
    enable_interrupts();
   }
   rows[mode][rep]=(row_t){lo,hi,ok && hi!=0xffffffffu}; done++;
   if(!rows[mode][rep].ok) errors++;
  }
 }
 emit("T64HAND,START,modes=%u,reps=%u\n",MODES,REPS);
 for(unsigned m=0;m<MODES;m++) for(unsigned i=0;i<REPS;i++) emit("T64HAND,SAMPLE,mode=%u,rep=%u,lo=%" PRIu32 ",hi=%" PRIu32 ",ok=%" PRIu32 "\n",m,i,rows[m][i].lo,rows[m][i].hi,rows[m][i].ok);
 debugf("T64HAND,DONE,rows=%u,errors=%u,crc32=%08" PRIx32 "\n",done,errors,crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
