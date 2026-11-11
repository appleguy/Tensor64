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
 uint32_t low=0, high=4096, busy_end=0, idle_end=0xffffffffu;
 uint32_t saved[OUTPUT_WORDS];
 for(unsigned trial=0;trial<13;trial++) {
  *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_BROKE|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_INTR_BREAK;
  barrier(); if (!(*SP_STATUS & SP_STATUS_HALTED)) return false;
  for(unsigned i=0;i<VU_WORDS;i++){ IMEM[i]=vu_cases[id].code[role][i]; DMEM[i]=input(i); }
  barrier();
  for(unsigned i=0;i<VU_WORDS;i++) if(IMEM[i]!=vu_cases[id].code[role][i] || DMEM[i]!=input(i)) return false;
  *SP_PC=0; barrier(); uint32_t delay=trial==0?high:(low+high)/2;
  disable_interrupts(); uint32_t start=count(); *SP_STATUS=SP_WSTATUS_CLEAR_HALT;
  uint32_t before; do { before=count(); } while ((uint32_t)(before-start)<delay);
  uint32_t status=*SP_STATUS; uint32_t after=count();
  while(!(*SP_STATUS&SP_STATUS_HALTED)) if((uint32_t)(count()-start)>TIMEOUT) { enable_interrupts(); *SP_STATUS=SP_WSTATUS_SET_HALT; return false; }
  r->status=*SP_STATUS; enable_interrupts();
  if(status&SP_STATUS_HALTED) { high=delay; if(after-start<idle_end) idle_end=after-start; }
  else { low=delay+1; if(before-start>busy_end) busy_end=before-start; }
  barrier(); r->pc=*SP_PC & 0xffc;
  if(r->pc != (role?0x538:0x338) || (r->status & 3)!=3) return false;
  for(unsigned i=0;i<OUTPUT_WORDS;i++) {
   uint32_t value=i<32?DMEM[0x400/4+i]:DMEM[0x500/4+i-32];
   if(trial && value!=saved[i]) return false;
   saved[i]=value;
  }
 }
 r->start=busy_end; r->end=idle_end; r->load_ok=1;
 for(unsigned i=0;i<OUTPUT_WORDS;i++) r->output[i]=saved[i];
 return idle_end!=0xffffffffu;
}
int main(void) {
 t64_crash_recovery_install();
 t64_status_init("rsp_stream", T64_BUILD_SHA);
 debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000); rsp_init();
 unsigned done=0, errors=0;
 for(unsigned rep=0;rep<REPS && !errors;rep++) for(unsigned id=0;id<VU_CASES && !errors;id++) for(unsigned order=0;order<2;order++) {
  unsigned role=(rep+id+order)&1; row *r=&rows[rep][id][role];
  if(!measure(id,role,r)){errors++;break;} done++;
 }
 emit("T64VU,START,cases=%u,reps=%u,words=128_256,oracle=repeat\n",VU_CASES,REPS);
 for(unsigned rep=0;rep<REPS;rep++)for(unsigned id=0;id<VU_CASES;id++)for(unsigned role=0;role<2;role++) {
  row *r=&rows[rep][id][role]; if(!r->load_ok)continue;
  char out[OUTPUT_WORDS*8+1];
  for(unsigned i=0;i<OUTPUT_WORDS;i++) { snprintf(out+8*i,9,"%08" PRIx32,r->output[i]); }
  emit("T64VU,SAMPLE,rep=%u,id=%u,name=%s,role=%u,start=%" PRIu32 ",end=%" PRIu32 ",status=%" PRIx32 ",pc=%" PRIx32 ",out=%s\n",rep,id,vu_cases[id].name,role,r->start,r->end,r->status,r->pc,out);
 }
 debugf("T64VU,DONE,rows=%u,errors=%u,crc32=%08" PRIx32 "\n",done,errors,crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
