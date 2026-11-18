#include <libdragon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include "../../crash_recovery.h"
#include "../../sc64aux.h"
#include "../../common/t64_status.h"
#include "../../../../codesign/numerics_v1/epilogue_candidate.h"
enum { N=128, LOOPS=64, REPS=21, ARMS=4, SCALES=3 };
static int32_t dots[N], fixed[N], control[N];
static float output[N];
static volatile uint32_t scale_q31=2097152;
static const uint32_t scales[SCALES]={1259513,2097152,3212391};
static uint32_t ticks[SCALES][REPS][ARMS], checks[SCALES][REPS][ARMS], crc;
static inline uint32_t count(void) { uint32_t x; __asm__ volatile("mfc0 %0,$9":"=r"(x)::"memory"); return x; }
__attribute__((noinline)) static void run_control(void) { for (unsigned r=0;r<LOOPS;r++) { __asm__ volatile("" ::: "memory"); for(unsigned i=0;i<N;i++) control[i]=dots[i]; } }
__attribute__((noinline)) static void run_float(void) { float f=(float)scale_q31 * (1.0f/2147483648.0f) / 64.0f; for (unsigned r=0;r<LOOPS;r++) { __asm__ volatile("" ::: "memory"); for(unsigned i=0;i<N;i++) output[i]=(float)dots[i]*f; } }
__attribute__((noinline)) static void run_fixed(void) { uint32_t s=scale_q31; for(unsigned r=0;r<LOOPS;r++) { __asm__ volatile("" ::: "memory"); for(unsigned i=0;i<N;i++) { int32_t q; if (!t64_epilogue_q16(dots[i],s,&q)) q=0x12345678; fixed[i]=q; } } }
__attribute__((noinline)) static void run_abi(void) { uint32_t s=scale_q31; for(unsigned r=0;r<LOOPS;r++) { __asm__ volatile("" ::: "memory"); for(unsigned i=0;i<N;i++) { int32_t q; if (!t64_epilogue_q16(dots[i],s,&q)) q=0x12345678; output[i]=(float)q*(1.0f/65536.0f); } } }
static uint32_t hash(const void *p) { const uint32_t *a=p; uint32_t h=2166136261u; for(unsigned i=0;i<N;i++) h=(h^a[i])*16777619u; return h; }
static void emit(const char *fmt,...) { char b[256]; va_list a; va_start(a,fmt); int n=vsnprintf(b,sizeof b,fmt,a); va_end(a); if(n<0 || n>=(int)sizeof b) return; uint32_t c=~crc; for(int i=0;i<n;i++) {c^=(unsigned char)b[i]; for(unsigned j=0;j<8;j++) c=(c>>1)^(0xedb88320u & (uint32_t)-(int32_t)(c&1));} crc=~c; debugf("%s",b); }
int main(void) {
 t64_crash_recovery_install();
 t64_status_init("epilogue", T64_BUILD_SHA);
 bool usb=debug_init_usblog(); bool emu=debug_init_emulog(); sc64aux_init(NULL); wait_ms(3000);
 unsigned errors=!(usb||emu) || get_memory_size()!=8u*1024u*1024u;
 for(unsigned i=0;i<N;i++) dots[i]=(int32_t)((i*21731u)%2770255u)-1386871;
 void (*arms[ARMS])(void)={run_control,run_float,run_fixed,run_abi};
 struct edge { int32_t d; uint32_t s; int32_t q; bool ok; } edges[] = {
 {-2147483647-1,2147483647,0,false},{2147483647,2147483647,0,false},
 {-2147483647-1,2097152,-2147483647-1,true},{2147483647,2097152,2147483647,true},
 {-3,1048576,-2,true},{-1,1048576,-1,true},{1,1048576,1,true},{3,1048576,2,true},
 {1,1048575,0,true},{1,1048577,1,true},{123456,2147483648u,0,false}};
 for(unsigned i=0;i<sizeof(edges)/sizeof(edges[0]);i++) { int32_t q=1234567; bool ok=t64_epilogue_q16(edges[i].d,edges[i].s,&q); if(ok!=edges[i].ok || (ok && q!=edges[i].q) || (!ok && q!=1234567)) errors++; }
 for(unsigned z=0;z<SCALES;z++) { t64_status_data progress={.phase="scale",.token=z+1,.tokens=SCALES}; t64_status_update(&progress); scale_q31=scales[z];
 for(unsigned a=0;a<ARMS;a++) arms[a]();
 for(unsigned rep=0;rep<REPS;rep++) for(unsigned k=0;k<ARMS;k++) { unsigned a=(k+rep)%ARMS; disable_interrupts(); uint32_t b=count(); arms[a](); uint32_t e=count(); enable_interrupts(); ticks[z][rep][a]=e-b; checks[z][rep][a]=hash(a==0?(void*)control:a==2?(void*)fixed:(void*)output); if(!ticks[z][rep][a] || ticks[z][rep][a]>=0x40000000u) errors++; }
 }
 emit("T64EPI,START,n=%u,loops=%u,reps=%u,scales=%u,usb=%u,emu=%u\n",N,LOOPS,REPS,SCALES,usb,emu);
 for(unsigned z=0;z<SCALES;z++) for(unsigned r=0;r<REPS;r++) emit("T64EPI,SAMPLE,scale=%u,rep=%u,t=%u:%u:%u:%u,h=%08x:%08x:%08x:%08x\n",(unsigned)scales[z],r,(unsigned)ticks[z][r][0],(unsigned)ticks[z][r][1],(unsigned)ticks[z][r][2],(unsigned)ticks[z][r][3],(unsigned)checks[z][r][0],(unsigned)checks[z][r][1],(unsigned)checks[z][r][2],(unsigned)checks[z][r][3]);
 debugf("T64EPI,DONE,errors=%u,crc32=%08x\n",errors,(unsigned)crc); fflush(stderr); for(;;) { sc64aux_poll(); }
}
