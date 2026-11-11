/* Dependent 4/64-byte-stride pointer chase; Count includes loop and address arithmetic. */
#include <libdragon.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"
enum { N=1024, STRIDE=16, REPS=7 };
static uint32_t nodes[N*STRIDE] __attribute__((aligned(64)));
static uint32_t perm[N];
typedef struct {uint32_t rep,mode,start,end,first,last,ok;} row;
static row rows[REPS*8]; static uint32_t crc;
static uint32_t rng(uint32_t x){x^=x<<13;x^=x>>17;return x^(x<<5);}
static uint32_t count(void){uint32_t n;__asm__ volatile("mfc0 %0,$9":"=r"(n)::"memory");return n;}
static void emit(const char *fmt,...){char b[300];va_list a;va_start(a,fmt);int n=vsnprintf(b,sizeof(b),fmt,a);va_end(a);if(n<0||n>=(int)sizeof(b))return;uint32_t c=~crc;for(int i=0;i<n;i++){c^=(uint8_t)b[i];for(int j=0;j<8;j++)c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));}crc=~c;debugf("%s",b);}
int main(void){
 t64_crash_recovery_install();debug_init_usblog();debug_init_emulog();sc64aux_init(NULL);wait_ms(3000);
 t64_status_init("chase_stride", T64_BUILD_SHA);
 unsigned errors=0,seq=0;
 for(unsigned rep=0;rep<REPS;rep++)for(unsigned mode=0;mode<8;mode++){
  unsigned stride=(mode&4)?1:STRIDE;
  for(unsigned i=0;i<N;i++)perm[i]=i;
  if(mode&1){uint32_t s=0x72a54c19u;for(unsigned i=N-1;i>0;i--){s=rng(s);unsigned j=s%(i+1);uint32_t t=perm[i];perm[i]=perm[j];perm[j]=t;}}
  for(unsigned i=0;i<N*STRIDE;i++)nodes[i]=0x9a6b4c3d;
  for(unsigned i=0;i<N;i++)nodes[perm[i]*stride]=perm[(i+1)%N];
  data_cache_hit_writeback_invalidate(nodes,sizeof(nodes));
  volatile uint32_t *p=(volatile uint32_t *)((uintptr_t)nodes | ((mode&2)?0x20000000u:0));
  row *r=&rows[seq++];r->rep=rep;r->mode=mode;r->first=perm[0];uint32_t index=r->first;
  disable_interrupts();r->start=count();for(unsigned i=0;i<N;i++)index=p[index*stride];r->end=count();enable_interrupts();r->last=index;
  r->ok=index==r->first;data_cache_hit_invalidate(nodes,sizeof(nodes));
  for(unsigned i=0;i<N;i++){if(nodes[perm[i]*stride]!=perm[(i+1)%N])r->ok=0;for(unsigned j=1;j<stride;j++)if(nodes[perm[i]*stride+j]!=0x9a6b4c3d)r->ok=0;}
  for(unsigned j=N*stride;j<N*STRIDE;j++)if(nodes[j]!=0x9a6b4c3d)r->ok=0;
  if(!r->ok)errors++;
 }
 emit("T64STRIDE,START,reps=%u,nodes=%u,strides=64:4\n",REPS,N);
 for(unsigned i=0;i<seq;i++){row*r=&rows[i];emit("T64STRIDE,SAMPLE,seq=%u,rep=%" PRIu32 ",mode=%" PRIu32 ",start=%" PRIu32 ",end=%" PRIu32 ",first=%" PRIu32 ",last=%" PRIu32 ",ok=%" PRIu32 "\n",i,r->rep,r->mode,r->start,r->end,r->first,r->last,r->ok);}
 debugf("T64STRIDE,DONE,rows=%u,errors=%u,crc32=%08" PRIx32 "\n",seq,errors,crc);
 for(;;){uint32_t m=sc64aux_poll();if(m==T64_AUX_REBOOT_ALT||m==SC64_AUX_REBOOT)sc64aux_reboot();wait_ms(5);}
}
