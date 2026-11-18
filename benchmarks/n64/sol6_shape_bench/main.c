#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../kernels/t64_kernels.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sol5_pipeline_v1/sol6_adapter.h"

DEFINE_RSP_UCODE(rsp_gemv);
/* T64SHAPE lines go to SRAM telemetry and USB: the probe runner stops on the USB done-prefix (first run 14:40 timed out). */
static void shape_log(const char *fmt, ...) { char b[512]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); t64_hwtelemetry_logf("%s", b); debugf("%s", b); }
#define SHAPE_LOG shape_log
enum { GUARD=64, RAW_BYTES=65536, SHAPES=6 };
static const unsigned dims[SHAPES][2]={{512,512},{128,512},{1024,512},{512,1024},{8192,128},{8192,512}};
static uint32_t overlay_id;
static uint8_t *guarded; static uint16_t *raw;
static uint32_t rng=0x6a09e667u;
static bool all_exact=true, all_guards=true;
static uint32_t next_rand(void){rng=rng*1664525u+1013904223u;return rng;}
static uint32_t phys24(const void*p){return PhysicalAddr(p)&0xffffffu;}
static void unpack(const uint16_t*r,unsigned rows,int32_t*out){for(unsigned i=0;i<rows;i+=8){const uint16_t*d=r+(i/8)*16;for(unsigned j=0;j<8;j++){uint32_t u=((uint32_t)d[8+j]<<16)|d[j];memcpy(out+i+j,&u,4);}}}
static bool guards(void){const uint8_t*p=UncachedAddr(guarded);for(unsigned i=0;i<GUARD;i++)if(p[i]!=0xa5||p[GUARD+RAW_BYTES+i]!=0xa5)return false;return true;}
static uint32_t last_rsp_ticks; /* rspq_write..rspq_wait only (excludes cache ops + CPU unpack) */
static bool rsp(const t64_mat*m,const t64_quant*q,int32_t*out){data_cache_hit_writeback(q->act,m->cols*2);data_cache_hit_writeback(q->sums,(m->cols/64)*4);uint32_t r0=TICKS_READ();rspq_write(overlay_id,1,phys24(m->codes),phys24(q->act),phys24(raw),m->rows,phys24(m->scales),phys24(q->sums),m->cols/64,0);rspq_flush();rspq_wait();last_rsp_ticks=TICKS_READ()-r0;data_cache_hit_invalidate(raw,m->rows*4);unpack(raw,m->rows,out);return true;}
static int cmp_u32(const void*a,const void*b){uint32_t x=*(const uint32_t*)a,y=*(const uint32_t*)b;return (x>y)-(x<y);}
static uint32_t crc32(const void*buf,size_t n){const uint8_t*p=buf;uint32_t c=~0u;while(n--){c^=*p++;for(unsigned b=0;b<8;b++)c=(c>>1)^(0xedb88320u&-(c&1));}return ~c;}
static void run_shape(unsigned si){unsigned rows=dims[si][0],cols=dims[si][1];size_t cb=(size_t)rows*cols/2,sb=(size_t)(rows/8)*(cols/64)*2;uint8_t*codes=memalign(64,cb),*scales=memalign(64,sb),*packed=memalign(8,sb);int16_t*act=memalign(16,cols*2);int32_t*sums=memalign(16,(cols/64)*4),*out=memalign(16,rows*4),*ref=memalign(16,rows*4);if(!codes||!scales||!packed||!act||!sums||!out||!ref)goto fail;
 rng=0x6a09e667u^(si*0x9e3779b9u);for(size_t i=0;i<cb;i++)codes[i]=(uint8_t)next_rand();for(size_t i=0;i<sb;i+=2){unsigned v=1+next_rand()%32767;scales[i]=v>>8;scales[i+1]=v;}scales[0]=0;scales[1]=1;scales[sb-2]=0x7f;scales[sb-1]=0xff;for(unsigned i=0;i<cols;i++)act[i]=(int16_t)((int)(next_rand()%16383)-8191);act[0]=-8191;act[1]=8191;for(unsigned g=0;g<cols/64;g++){sums[g]=0;for(unsigned j=0;j<64;j++)sums[g]+=act[g*64+j];}
 t64_mat m={rows,cols,codes,scales};t64_quant q={act,sums,0,cols};
#ifdef SOL6_GEMV
 sol6_repack_scales(packed,scales,rows,cols);
#else
 memcpy(packed,scales,sb);
#endif
 data_cache_hit_writeback(packed,sb);data_cache_hit_writeback(codes,cb);if(!t64_gemv_i4_q6(&m,&q,ref))goto fail;t64_mat backend=m;backend.scales=packed;rsp(&backend,&q,out);if(!guards())goto fail;
 uint32_t probe0=TICKS_READ();rsp(&backend,&q,out);uint32_t per=TICKS_READ()-probe0;if(!per)per=1;unsigned reps=(unsigned)((TICKS_PER_SECOND/2)/per);if(reps<1)reps=1;if(reps>256)reps=256;uint32_t*ticks=malloc(reps*4),*rticks=malloc(reps*4);if(!ticks||!rticks)goto fail;for(unsigned i=0;i<reps;i++){uint32_t a=TICKS_READ();rsp(&backend,&q,out);ticks[i]=TICKS_READ()-a;rticks[i]=last_rsp_ticks;}qsort(ticks,reps,4,cmp_u32);qsort(rticks,reps,4,cmp_u32);unsigned mismatch=0,first=-1;for(unsigned i=0;i<rows;i++)if(out[i]!=ref[i]){if(!mismatch)first=i;mismatch++;}uint32_t med=ticks[reps/2];double mmac=med?((double)rows*cols*46.875)/(double)med:0.0;SHAPE_LOG("T64SHAPE,GEMV,variant=%s,rows=%u,cols=%u,k=%u,reps=%u,ticks_min=%u,ticks_med=%u,ticks_max=%u,mmac_med=%.3f,ticks_rsp_med=%u,mismatch_rows=%u,first_bad_row=%d,crc32=%08x,guards=%u\n",
#ifdef SOL6_GEMV
 "sol6",
#else
 "sol5",
#endif
 rows,cols,cols/64,reps,ticks[0],ticks[reps/2],ticks[reps-1],mmac,rticks[reps/2],mismatch,mismatch? (int)first:-1,crc32(out,rows*4),guards());if(mismatch)all_exact=false;if(!guards())all_guards=false;free(ticks);free(rticks);free(codes);free(scales);free(packed);free(act);free(sums);free(out);free(ref);return;
fail:all_exact=false;all_guards=false;SHAPE_LOG("T64SHAPE,ERROR,shape=%u\n",si);
}
static void edge_case(void){unsigned rows=32,cols=1024;size_t cb=rows*cols/2,sb=(rows/8)*(cols/64)*2;uint8_t*codes=memalign(64,cb),*scales=memalign(8,sb),*packed=memalign(8,sb);int16_t*act=memalign(16,cols*2);static int32_t sums[16] __attribute__((aligned(16)));int32_t out[32],ref[32]; /* RSP DMA needs 8-byte alignment */memset(codes,0,cb);for(unsigned r=0;r<rows;r++)for(unsigned g=0;g<16;g++)for(unsigned j=0;j<64;j++){unsigned c=g*64+j;unsigned nib=g<9?0:15;size_t t=(size_t)(c/64)*(rows/8)+r/8,p=t*256+((c%64)/4)*16+(r%8)*2;uint16_t w=((uint16_t)codes[p]<<8)|codes[p+1];w=(w&~(15u<<(4*(c%4))))|(nib<<(4*(c%4)));codes[p]=w>>8;codes[p+1]=w;}for(unsigned i=0;i<sb;i+=2){scales[i]=0x7f;scales[i+1]=0xff;}for(unsigned i=0;i<cols;i++)act[i]=8191;for(unsigned g=0;g<16;g++)sums[g]=64*8191;t64_mat m={rows,cols,codes,scales};t64_quant q={act,sums,0,cols};data_cache_hit_writeback(codes,cb);t64_gemv_i4_q6(&m,&q,ref);
#ifdef SOL6_GEMV
 sol6_repack_scales(packed,scales,rows,cols);
#else
 memcpy(packed,scales,sb);
#endif
 data_cache_hit_writeback(packed,sb);t64_mat backend=m;backend.scales=packed;rsp(&backend,&q,out);unsigned mismatch=0;for(unsigned r=0;r<rows;r++)mismatch+=ref[r]!=out[r];SHAPE_LOG("T64SHAPE,EDGE,variant=%s,expected=%d,got=%d,mismatch_rows=%u\n",
#ifdef SOL6_GEMV
 "sol6",
#else
 "sol5",
#endif
 ref[0],out[0],mismatch);}
int main(void){t64_crash_recovery_install();
t64_status_init("sol6_shape_bench", "");
debug_init_usblog();sc64aux_init(NULL);t64_hwtelemetry_init();t64_hwtelemetry_logf("META,schema=sol6_shape_bench_v3\n");guarded=memalign(64,RAW_BYTES+2*GUARD);if(!guarded)goto done;memset(guarded,0xa5,RAW_BYTES+2*GUARD);data_cache_hit_writeback_invalidate(guarded,RAW_BYTES+2*GUARD);raw=(uint16_t*)(guarded+GUARD);rspq_init();overlay_id=rspq_overlay_register(&rsp_gemv);/* hold 3 s so the deployer debug listener attaches before the first T64SHAPE line (v6 lost 512x512+128x512 on USB) */wait_ms(3000);for(unsigned i=0;i<SHAPES;i++)run_shape(i);edge_case();{bool pass=all_exact&&all_guards&&guards();SHAPE_LOG("T64SHAPE,DONE,pass=%u\n",pass?1:0);}done:t64_hwtelemetry_flush(true);for(;;){sc64aux_poll();wait_ms(10);}return 0;}
