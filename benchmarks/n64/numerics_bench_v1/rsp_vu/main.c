/* Diagnostic stopwatch. Output words are raw, not an arithmetic oracle. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "images.h"
#include "../../common/t64_status.h"
#define DMEM ((volatile uint32_t *)0xa4000000u)
#define IMEM ((volatile uint32_t *)0xa4001000u)
enum { REPS=7, TIMEOUT=10000000, OUTPUT_WORDS=44 };
typedef struct { uint32_t start,end,status,pc,load_ok,output[OUTPUT_WORDS]; } row;
static row rows[REPS][VU_CASES][2];
static uint32_t crc;
static void emit(const char *fmt, ...) {
 char line[600]; va_list ap; va_start(ap,fmt); int n=vsnprintf(line,sizeof(line),fmt,ap); va_end(ap);
 if(n<0 || n >= (int)sizeof(line)) return;
 uint32_t c=~crc; for(int i=0;i<n;i++){c^=(uint8_t)line[i]; for(int j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));} crc=~c;
 debugf("%s",line);
}
static uint32_t input(unsigned i) {
 if (i>=124 && i<128) return 0; /* v31: zero seed for accumulator */
 return i<128 ? ((i*109u+17u)&0xffffu)<<16 | ((i*43u+23u)&0xffffu) : 0;
}
static inline uint32_t count(void) { uint32_t n; __asm__ volatile("mfc0 %0,$9":"=r"(n)::"memory");return n; }
static inline void barrier(void) { __asm__ volatile("sync" ::: "memory"); }
static bool measure(unsigned id,unsigned role,row *r) {
 *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_INTR_BREAK;
 barrier(); if (!(*SP_STATUS & SP_STATUS_HALTED)) return false;
 for(unsigned i=0;i<VU_WORDS;i++){ IMEM[i]=vu_cases[id].code[role][i]; DMEM[i]=input(i); }
 barrier(); r->load_ok=1;
 for(unsigned i=0;i<VU_WORDS;i++) if(IMEM[i]!=vu_cases[id].code[role][i] || DMEM[i]!=input(i)) r->load_ok=0;
 if(!r->load_ok) return false;
 *SP_PC=0; barrier(); disable_interrupts(); r->start=count(); *SP_STATUS=SP_WSTATUS_CLEAR_HALT; barrier();
 while(!((r->status=*SP_STATUS)&SP_STATUS_HALTED)) if((uint32_t)(count()-r->start)>TIMEOUT) break;
 r->end=count(); enable_interrupts();
 if(!(r->status&SP_STATUS_HALTED)) { *SP_STATUS=SP_WSTATUS_SET_HALT; barrier(); return false; }
 barrier(); r->pc=*SP_PC & 0xffc;
 for(unsigned i=0;i<32;i++)r->output[i]=DMEM[0x400/4+i];
 for(unsigned i=0;i<12;i++)r->output[32+i]=DMEM[0x500/4+i];
 return r->pc == 0x338 && (r->status & (SP_STATUS_HALTED|SP_STATUS_BROKE)) == (SP_STATUS_HALTED|SP_STATUS_BROKE) && (r->end-r->start)>0 && (r->end-r->start)<=TIMEOUT;
}
int main(void) {
 t64_crash_recovery_install();
 t64_status_init("rsp_vu", T64_BUILD_SHA);
 debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000); rsp_init();
 unsigned done=0, errors=0;
 for(unsigned rep=0;rep<REPS && !errors;rep++) for(unsigned id=0;id<VU_CASES && !errors;id++) for(unsigned order=0;order<2;order++) {
  unsigned role=(rep+id+order)&1; row *r=&rows[rep][id][role];
  if(!measure(id,role,r)){errors++;break;} done++;
 }
 emit("T64VU,START,cases=%u,reps=%u,words=128,oracle=none\n",VU_CASES,REPS);
 for(unsigned rep=0;rep<REPS;rep++)for(unsigned id=0;id<VU_CASES;id++)for(unsigned role=0;role<2;role++) {
  row *r=&rows[rep][id][role]; if(!r->load_ok)continue;
  char out[OUTPUT_WORDS*8+1];
  for(unsigned i=0;i<OUTPUT_WORDS;i++) { snprintf(out+8*i,9,"%08" PRIx32,r->output[i]); }
  emit("T64VU,SAMPLE,rep=%u,id=%u,name=%s,role=%u,start=%" PRIu32 ",end=%" PRIu32 ",status=%" PRIx32 ",pc=%" PRIx32 ",out=%s\n",rep,id,vu_cases[id].name,role,r->start,r->end,r->status,r->pc,out);
 }
 debugf("T64VU,DONE,rows=%u,errors=%u,crc32=%08" PRIx32 "\n",done,errors,crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
