#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"

enum { REPS=7, PI_WORDS=16384, SP_WORDS=1024, LIMIT=1000000, MAX_SP=10000 };
typedef struct { uint32_t rep, mode, p0, p1, s0, s1, transfers, busy_seen, ok; } sample_t;
static sample_t rows[REPS*3];
static uint32_t pi_ref[PI_WORDS] __attribute__((aligned(16)));
static uint32_t pi_buf[PI_WORDS+8] __attribute__((aligned(16)));
static uint32_t sp_src[SP_WORDS] __attribute__((aligned(16)));
static uint32_t sp_dst[SP_WORDS+8] __attribute__((aligned(16)));
static uint32_t crc;
static inline uint32_t count(void) { uint32_t v; __asm__ volatile("mfc0 %0,$9":"=r"(v)::"memory"); return v; }
static bool sp_idle(void) { for (unsigned i=0;i<LIMIT;i++) if (!*SP_DMA_BUSY && !*SP_DMA_FULL) return true; return false; }
static bool pi_idle(void) { for (unsigned i=0;i<LIMIT;i++) if (!(*PI_STATUS & 1u)) return true; return false; }
static uint32_t phys(const void *p) { return (uint32_t)(uintptr_t)p & 0x00ffffffu; }
static void pi_start(void *p) { *PI_DRAM_ADDR=phys(p); *PI_CART_ADDR=0x10000000u; *PI_WR_LEN=PI_WORDS*4-1; }
static uint32_t pat(unsigned j, unsigned rep) { return 0x1f2e3d4cu ^ (j*0x01020305u) ^ rep; }
static void emit(const char *fmt, ...) {
 char line[350]; va_list ap; va_start(ap,fmt); int n=vsnprintf(line,sizeof(line),fmt,ap); va_end(ap); if(n<0||n>=(int)sizeof(line))return;
 uint32_t c=~crc; for(const unsigned char *p=(unsigned char *)line;*p;p++){c^=*p;for(unsigned j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1u));} crc=~c; debugf("%s",line);
}
int main(void) {
 t64_crash_recovery_install();
 t64_status_init("dma_contend", T64_BUILD_SHA);
 debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000); rsp_init();
 volatile uint32_t *dmem=(volatile uint32_t *)0xa4000000u;
 data_cache_hit_writeback_invalidate(pi_ref,sizeof(pi_ref)); pi_start(pi_ref); bool ref_ok=pi_idle(); data_cache_hit_invalidate(pi_ref,sizeof(pi_ref));
 unsigned errors=!ref_ok, seq=0;
 for(unsigned rep=0;rep<REPS && !errors;rep++) for(unsigned mode=0;mode<3 && !errors;mode++) {
  sample_t *r=&rows[seq++]; r->rep=rep;r->mode=mode;
  for(unsigned j=0;j<PI_WORDS+8;j++)pi_buf[j]=0x9a6b4c3du;
  for(unsigned j=0;j<SP_WORDS;j++){sp_src[j]=pat(j,rep);dmem[j]=mode==2?pat(j,rep):0xdeadbeefu;}
  for(unsigned j=0;j<SP_WORDS+8;j++)sp_dst[j]=0x7cab45deu;
  data_cache_hit_writeback_invalidate(pi_buf,sizeof(pi_buf)); data_cache_hit_writeback(sp_src,sizeof(sp_src)); data_cache_hit_writeback_invalidate(sp_dst,sizeof(sp_dst));
  if(!pi_idle()||!sp_idle()){errors++;break;}
  disable_interrupts(); r->p0=count(); pi_start(pi_buf+4); r->busy_seen=(*PI_STATUS & 1u)!=0;
  bool ok=true;
  if(mode) {
   r->s0=count();
   do {
    *SP_DMA_SPADDR=0; *SP_DMA_RAMADDR=phys(mode==1?sp_src:sp_dst+4);
    if(mode==1)*SP_DMA_RDLEN=4095; else *SP_DMA_WRLEN=4095;
    if(!sp_idle()){ok=false;break;}
    r->transfers++;
   } while((*PI_STATUS & 1u) && r->transfers<MAX_SP);
   r->s1=count(); if(r->transfers==MAX_SP)ok=false;
  }
  ok=pi_idle()&&ok; r->p1=count(); enable_interrupts();
  data_cache_hit_invalidate(pi_buf,sizeof(pi_buf)); data_cache_hit_invalidate(sp_dst,sizeof(sp_dst));
  for(unsigned j=0;j<PI_WORDS;j++)if(pi_buf[j+4]!=pi_ref[j])ok=false;
  for(unsigned j=0;j<4;j++)if(pi_buf[j]!=0x9a6b4c3du||pi_buf[PI_WORDS+4+j]!=0x9a6b4c3du||sp_dst[j]!=0x7cab45deu||sp_dst[SP_WORDS+4+j]!=0x7cab45deu)ok=false;
  if(mode==1)for(unsigned j=0;j<SP_WORDS;j++)if(dmem[j]!=pat(j,rep))ok=false;
  if(mode==2)for(unsigned j=0;j<SP_WORDS;j++)if(sp_dst[j+4]!=pat(j,rep))ok=false;
  r->ok=ok && r->busy_seen; if(!r->ok)errors++;
 }
 emit("T64CONTEND,START,reps=%u,pi_bytes=%u,sp_bytes=%u\n",REPS,PI_WORDS*4,SP_WORDS*4);
 for(unsigned i=0;i<seq;i++){sample_t*r=&rows[i];emit("T64CONTEND,SAMPLE,seq=%u,rep=%" PRIu32 ",mode=%" PRIu32 ",p0=%" PRIu32 ",p1=%" PRIu32 ",s0=%" PRIu32 ",s1=%" PRIu32 ",transfers=%" PRIu32 ",busy=%" PRIu32 ",ok=%" PRIu32 "\n",i,r->rep,r->mode,r->p0,r->p1,r->s0,r->s1,r->transfers,r->busy_seen,r->ok);}
 debugf("T64CONTEND,DONE,samples=%u,errors=%u,crc32=%08" PRIx32 "\n",seq,errors,crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
