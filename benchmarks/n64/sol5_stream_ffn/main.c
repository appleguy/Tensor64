/* Synthetic knowledge-layer insertion into the source-pinned trained resident core. */
#include "stream_contract.h"
#include "stream_expected.h"
#include "stream_dma_expected.h"
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "e2e_core.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "sol5_video.h"
#ifdef SOL6_GEMV
#include "sol6_adapter.h"
#endif

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
static uint32_t scaled_overlay, kv_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64 };
static uint8_t *guard_mem;
static uint16_t *raw;
static e_state *g_state;
static unsigned heap_peak, heap_total, rdram_peak, heap_samples;

static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s; sys_get_heap_stats(&s); heap_samples++;
    unsigned accounted = (unsigned)get_memory_size() - (unsigned)s.total + (unsigned)s.used;
    if ((unsigned)s.used > heap_peak) heap_peak = (unsigned)s.used;
    if (accounted > rdram_peak) rdram_peak = accounted;
    heap_total = (unsigned)s.total;
}
static inline void unpack_dots(const uint16_t *r, unsigned rows, int32_t *out) {
    for (unsigned i = 0; i < rows; i += 8) {
        const uint16_t *d = r + (i / 8) * 16;
        out[i + 0] = (int32_t)(((uint32_t)d[8] << 16) | d[0]);
        out[i + 1] = (int32_t)(((uint32_t)d[9] << 16) | d[1]);
        out[i + 2] = (int32_t)(((uint32_t)d[10] << 16) | d[2]);
        out[i + 3] = (int32_t)(((uint32_t)d[11] << 16) | d[3]);
        out[i + 4] = (int32_t)(((uint32_t)d[12] << 16) | d[4]);
        out[i + 5] = (int32_t)(((uint32_t)d[13] << 16) | d[5]);
        out[i + 6] = (int32_t)(((uint32_t)d[14] << 16) | d[6]);
        out[i + 7] = (int32_t)(((uint32_t)d[15] << 16) | d[7]);
    }
}
static bool guards_ok(void) {
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) return false;
    return true;
}
static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }

#ifdef SOL6_GEMV
/* Resident layer matrices need SOL6's repacked scales too (the head is omitted
 * here); same arena-and-lookup scheme as sol5_pipeline_v1/main.c. */
enum { SOL6_MAT_COUNT = E_LAYERS * E_NMAT };
static const e_mat *sol6_mats[SOL6_MAT_COUNT];
static const uint8_t *sol6_scales[SOL6_MAT_COUNT];
static bool sol6_prepare_resident_scales(const e_model *model) {
    size_t total = 0, off = 0;
    for (unsigned l = 0; l < E_LAYERS; ++l)
        for (unsigned i = 0; i < E_NMAT; ++i) {
            const e_mat *m = &model->w[l][i];
            if (m->rows % 32 || m->cols % 64) return false;
            total += sol6_scale_bytes(m->rows, m->cols);
        }
    uint8_t *arena = memalign(8, total);
    if (!arena) return false;
    for (unsigned l = 0, n = 0; l < E_LAYERS; ++l)
        for (unsigned i = 0; i < E_NMAT; ++i, ++n) {
            const e_mat *m = &model->w[l][i];
            sol6_mats[n] = m; sol6_scales[n] = arena + off;
            sol6_repack_scales(arena + off, m->scales, m->rows, m->cols);
            off += sol6_scale_bytes(m->rows, m->cols);
        }
    data_cache_hit_writeback(arena, total);
    return true;
}
static const uint8_t *sol6_scale_for(const e_mat *m) {
    for (unsigned i = 0; i < SOL6_MAT_COUNT; ++i)
        if (sol6_mats[i] == m) return sol6_scales[i];
    return NULL;
}
#endif

static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) return false;
    const uint8_t *scales = m->scales;
#ifdef SOL6_GEMV
    scales = sol6_scale_for(m);
    if (!scales) return false;
#endif
    data_cache_hit_writeback((void *)q->act, m->cols * sizeof(int16_t));
    data_cache_hit_writeback((void *)q->sums, (m->cols / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1,
               phys24(m->codes),
               phys24(q->act),
               phys24(raw),
               m->rows,
               phys24(scales),
               phys24(q->sums),
               (uint32_t)(m->cols / 64),
               0);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, phys24(s->kc[l][h / 4]), phys24(qc + h * E_HD), phys24(raw + h * E_CTX * 2), E_CTX);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, phys24(s->vc[l][h / 4]), phys24(wc + h * E_CTX), phys24(raw + h * E_HD * 2), E_CTX);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; data_cache_hit_writeback((void *)p, n); }
static const e_backend rsp_backend = {NULL, rsp_gemv, rsp_key, rsp_val, rsp_sync};

#define PI_LAT (*(volatile uint32_t*)0xa4600014u)
#define PI_PWD (*(volatile uint32_t*)0xa4600018u)
#define PI_PGS (*(volatile uint32_t*)0xa460001cu)
#define PI_RLS (*(volatile uint32_t*)0xa4600020u)
static sol5_wide *wide;
static uint8_t *bank;
static uint32_t bank_rom[3];
static unsigned active_case,overlap;
static uint64_t dma_wait_ticks,knowledge_ticks,prefetch_window_ticks;
static uint32_t transfer_start;
static bool pending;
#ifdef SOL6_GEMV
static uint8_t sol6_scale_scratch[8192] __attribute__((aligned(8)));
static bool sol6_repack_wide_bank(unsigned width) {
    unsigned off = 0;
    for (unsigned i = 0; i < 3; ++i) {
        unsigned rows = i < 2 ? width : 512;
        unsigned cols = i < 2 ? 512 : width;
        size_t code_bytes = (size_t)rows * cols / 2;
        size_t scale_bytes = sol6_scale_bytes(rows, cols);
        uint8_t *scales = bank + off + code_bytes;
        if (scale_bytes > sizeof(sol6_scale_scratch)) return false;
        sol6_repack_scales(sol6_scale_scratch, scales, rows, cols);
        memcpy(scales, sol6_scale_scratch, scale_bytes);
        off += code_bytes + scale_bytes;
    }
    data_cache_hit_writeback(bank, off);
    return true;
}
#endif
static bool wide_rsp(const e_mat *m,const t64_quant *q,int32_t *out){
    if(m->rows%32||m->cols%64||m->cols>4096||m->rows*4>DOT_BYTES)return false;
    data_cache_hit_writeback(q->act,m->cols*2);
    data_cache_hit_writeback(q->sums,m->cols/64*4);
    rspq_write(scaled_overlay,1,phys24(m->codes),phys24(q->act),phys24(raw),m->rows,
        phys24(m->scales),phys24(q->sums),m->cols/64,0);
    rspq_flush();rspq_wait();data_cache_hit_invalidate(raw,m->rows*4);
    unpack_dots(raw,m->rows,out);return true;
}
static void prefetch(unsigned b){
    size_t n=b?SOL5_BANK_MAX:SOL5_BANK_SMALL;
    data_cache_hit_writeback_invalidate(bank,(n+63)&~63u);
    transfer_start=TICKS_READ();dma_read_async(bank,bank_rom[b],n);pending=true;
}
static bool consume(e_state *s,unsigned b){
    if(!pending)return false;
    uint32_t t=TICKS_READ();prefetch_window_ticks+=(uint32_t)(t-transfer_start);
    dma_wait();dma_wait_ticks+=(uint32_t)(TICKS_READ()-t);pending=false;
    data_cache_hit_invalidate(bank,b?SOL5_BANK_MAX:SOL5_BANK_SMALL);
#ifdef SOL6_GEMV
    if (!sol6_repack_wide_bank(b ? 4096 : 2048)) return false;
#endif
    t=TICKS_READ();bool ok=sol5_knowledge(s,wide,bank,b?4096:2048,wide_rsp);
    knowledge_ticks+=(uint32_t)(TICKS_READ()-t);return ok;
}
bool sol5_after_pass(e_state *s,unsigned p){
    if(!active_case)return true;
    if(p==6){
        unsigned b=active_case==1?0:1;
        if(!overlap)prefetch(b);
        if(!consume(s,b))return false;
        if(active_case==3&&overlap)prefetch(2);
    }
    if(p==12&&active_case==3){if(!overlap)prefetch(2);if(!consume(s,2))return false;}
    return true;
}
static bool load_asset(const char *name,void **out,size_t *n){
    uint32_t addr=dfs_rom_addr(name);int z=dfs_rom_size(name);if(!addr||z<=0)return false;
    void *p=memalign(64,((unsigned)z+63)&~63u);if(!p)return false;
    dma_read(p,addr,z);data_cache_hit_invalidate(p,((unsigned)z+63)&~63u);*out=p;*n=z;return true;
}
/* Untimed failure discriminator. Never substitutes a PWD=7 result for PWD=5. */
static void diagnose_bank(unsigned b,unsigned bytes){
    for(unsigned profile=0;profile<2;profile++)for(unsigned chunked=0;chunked<2;chunked++){
        unsigned pwd=profile?5:7;PI_PWD=pwd;
        data_cache_hit_writeback_invalidate(bank,(bytes+63)&~63u);
        uint32_t start=TICKS_READ();
        unsigned block=chunked?65536:bytes;
        for(unsigned off=0;off<bytes;off+=block){
            unsigned n=bytes-off;if(n>block)n=block;
            dma_read_async(bank+off,bank_rom[b]+off,n);dma_wait();
        }
        uint32_t ticks=TICKS_READ()-start;
        data_cache_hit_invalidate(bank,bytes);
        unsigned crc=e_crc32(0,bank,bytes),first_bad=bytes;
        for(unsigned off=0;off<bytes;off+=65536){
            unsigned n=bytes-off;if(n>65536)n=65536;
            if(e_crc32(0,bank+off,n)!=sol5_bank_chunk_crc[b][off/65536]){first_bad=off;break;}
        }
        t64_hwtelemetry_logf("T64BENCH,SOL5_DMA_DIAG,b=%u,pwd=%u,chunk_bytes=%u,bytes=%u,src=%08x,dst=%08x,crc=%08x,expected=%08x,first_bad_chunk=%u,ticks=%u\n",b,pwd,block,bytes,bank_rom[b],phys24(bank),crc,sol5_bank_crc[b],first_bad,ticks);
        if(first_bad<bytes){
            for(unsigned j=0;j<4;j++){
                unsigned off=first_bad+j*4;
                uint32_t got;memcpy(&got,bank+off,4);
                uint32_t cart=io_read(bank_rom[b]+off);
                t64_hwtelemetry_logf("T64BENCH,SOL5_DMA_WORD,off=%u,ram=%08x,cart=%08x\n",off,got,cart);
            }
        }
        sc64aux_poll();
    }
    if (t64_pwd0_arm()) { PI_LAT=40; PI_PWD=0; PI_PGS=15; PI_RLS=0; } else { PI_LAT=5; PI_PWD=5; PI_PGS=15; PI_RLS=1; }
}
static void idle(void){for(;;){sc64aux_poll();wait_ms(10);}}
int main(void){
    t64_crash_recovery_install();
    debug_init_usblog();sc64aux_init(NULL);t64_hwtelemetry_init();
    sol5_video_init();
    t64_hwtelemetry_logf("META,schema=sol5_stream_ffn_v1\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,ticks_per_sec=%u\n",(unsigned)get_memory_size(),(unsigned)TICKS_PER_SECOND);
    t64_hwtelemetry_logf("T64BENCH,SOL5_STREAM_CONTRACT,context=128,passes=12,head=omitted,embedding_rows=8,kv=synthetic_full128,insert_passes=6_12,gamma=unit,scale_q=15,repetitions=3\n");
    bool ok=get_memory_size()==8388608;void *core=NULL;size_t n=0;
    if(!ok||dfs_init(DFS_DEFAULT_LOCATION)!=DFS_ESUCCESS||!load_asset("core.bin",&core,&n))goto failed;
    e_model *model=memalign(64,sizeof(*model));g_state=memalign(64,sizeof(*g_state));wide=memalign(64,sizeof(*wide));
    bank=memalign(64,SOL5_BANK_MAX);guard_mem=memalign(64,DOT_BYTES+2*GUARD_BYTES);
    if(!model||!g_state||!wide||!bank||!guard_mem||!sol5_core_load(model,core,n))goto failed;
#ifdef SOL6_GEMV
    if(!sol6_prepare_resident_scales(model)){t64_hwtelemetry_logf("ERROR,sol5_stream_ffn,sol6_scale_repack\n");goto failed;}
#endif
    memset(g_state,0,sizeof(*g_state));memset(guard_mem,0xa5,DOT_BYTES+2*GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem,DOT_BYTES+2*GUARD_BYTES);raw=(uint16_t*)(guard_mem+GUARD_BYTES);
    rspq_init();scaled_overlay=rspq_overlay_register(&rsp_scaled_i4);kv_overlay=rspq_overlay_register(&rsp_attention_kv);
    dma_wait();if(!t64_pwd0_arm())goto failed;PI_LAT=40;PI_PWD=0;PI_PGS=15;PI_RLS=0;
    if(PI_LAT!=40||PI_PWD!=0||PI_PGS!=15||PI_RLS!=0)goto failed;
    t64_hwtelemetry_logf("T64BENCH,SOL5_PI,lat=%u,pwd=%u,pgs=%u,rls=%u\n",PI_LAT,PI_PWD,PI_PGS,PI_RLS);
    t64_hwtelemetry_logf("T64BENCH,SOL5_CORE,bytes=%u,crc=%08x\n",(unsigned)n,e_crc32(0,core,n));
    /* Full-bank transfer CRCs and wide GEMV canaries are outside every measured case. */
    for(unsigned b=0;b<3;b++){
        char name[32];snprintf(name,sizeof(name),"bank%u.bin",b);
        /* DragonFS returns a KSEG1 CPU alias. Unlike dma_read(), async DMA
         * does not force it into the physical ROM window. */
        uint32_t rom_alias=dfs_rom_addr(name);
        bank_rom[b]=rom_alias&0x1fffffffu;
        unsigned bytes=b?SOL5_BANK_MAX:SOL5_BANK_SMALL;
        if(!rom_alias||bank_rom[b]<0x10000000u||bank_rom[b]>=0x20000000u||dfs_rom_size(name)!=(int)bytes)goto failed;
        prefetch(b);dma_wait();pending=false;data_cache_hit_invalidate(bank,bytes);
        unsigned crc=e_crc32(0,bank,bytes);
        t64_hwtelemetry_logf("T64BENCH,SOL5_BANK,b=%u,bytes=%u,crc=%08x,expected=%08x\n",b,bytes,crc,sol5_bank_crc[b]);
        if(crc!=sol5_bank_crc[b]){diagnose_bank(b,bytes);goto failed;}
        sc64aux_poll();
    }
    /* Validate the 4096-column down projection, beyond the old 1024-column ABI limit. */
    {
        unsigned width=4096,off=2*(width*512/2+width*512/256);
        e_mat m={512,width,bank+off,bank+off+512*width/2,0};
        t64_quant q={wide->act,wide->sums,1,width};
        memset(wide->sums,0,sizeof(wide->sums));
        for(unsigned i=0;i<width;i++){int a=(int)(i*37%16383)-8191;wide->act[i]=a;wide->sums[i/64]+=a;}
        if(!sol5_cpu_wide(&m,&q,wide->q6))goto failed;
#ifdef SOL6_GEMV
        if (!sol6_repack_wide_bank(width)) goto failed;
#endif
        volatile uint8_t *tail=(volatile uint8_t*)UncachedAddr(raw)+512*4;
        for(unsigned i=0;i<64;i++)tail[i]=0x5a;
        if(!wide_rsp(&m,&q,g_state->q6))goto failed;
        bool tail_ok=true;for(unsigned i=0;i<64;i++)if(tail[i]!=0x5a)tail_ok=false;
        unsigned bad=0;for(unsigned i=0;i<512;i++)bad+=wide->q6[i]!=g_state->q6[i];
        t64_hwtelemetry_logf("T64BENCH,SOL5_WIDE_CANARY,bad=%u,guards=%u,tail_guard=%u\n",bad,guards_ok(),tail_ok);
        if(bad||!guards_ok()||!tail_ok)goto failed;
    }
    sample_heap();
    for(unsigned rep=0;rep<3;rep++)for(unsigned c=0;c<4;c++)for(unsigned mode=0;mode<(c?2u:1u);mode++){
        sol5_video_progress(c,rep*2+mode+1,6);
        active_case=c;overlap=mode;pending=false;dma_wait_ticks=knowledge_ticks=prefetch_window_ticks=0;
        memset(wide,0,sizeof(*wide));sol5_initial_state(g_state);g_state->clock=clock_read;
        data_cache_hit_writeback(g_state->kc,sizeof(g_state->kc));data_cache_hit_writeback(g_state->vc,sizeof(g_state->vc));
        uint32_t start=TICKS_READ();if(c&&mode)prefetch(c==1?0:1);
        int rc=e_step(model,g_state,&rsp_backend,0,false);uint32_t end=TICKS_READ();
        if(rc<0||pending)goto failed;
        unsigned crc=e_crc32_be_floats(g_state->x,512);sample_heap();
        uint64_t stage=0;for(unsigned i=0;i<S_NSTAGE;i++)stage+=g_state->ticks[i];
        t64_hwtelemetry_logf("T64BENCH,SOL5_STREAM_CASE,rep=%u,case=%u,mode=%s,bytes=%u,crc=%08x,start=%u,end=%u,total_ticks=%u,wait_ticks=%llu,knowledge_ticks=%llu,prefetch_window_ticks=%llu,resident_stage_ticks=%llu,kn_norm_ticks=%llu,kn_quant_ticks=%llu,kn_gemv_ticks=%llu,kn_epilogue_ticks=%llu,kn_act_ticks=%llu\n",rep,c,mode?"overlap":"serial",c==1?SOL5_BANK_SMALL:c==2?SOL5_BANK_MAX:c==3?2*SOL5_BANK_MAX:0,crc,start,end,(uint32_t)(end-start),(unsigned long long)dma_wait_ticks,(unsigned long long)knowledge_ticks,(unsigned long long)prefetch_window_ticks,(unsigned long long)stage,(unsigned long long)wide->norm_ticks,(unsigned long long)wide->quant_ticks,(unsigned long long)wide->gemv_ticks,(unsigned long long)wide->epilogue_ticks,(unsigned long long)wide->act_ticks);
        /* Canonical v1 composed-stage rows, with metadata/CRC supplied by SOL5_STREAM_CASE. */
        uint64_t vt[S_NSTAGE];memcpy(vt,g_state->ticks,sizeof(vt));
        vt[S_NORM]+=wide->norm_ticks;vt[S_QUANT]+=wide->quant_ticks;vt[S_GEMV]+=wide->gemv_ticks;
        vt[S_EPI]+=wide->epilogue_ticks;vt[S_ACT]+=wide->act_ticks;
        char line[512];int used=snprintf(line,sizeof(line),"p=%u,scope=decode,tokens=1",rep*7+(c?2*c-1+mode:0));
        for(unsigned i=0;i<S_NSTAGE;i++)used+=snprintf(line+used,sizeof(line)-used,",%s=%llu",e_stage_names[i],(unsigned long long)vt[i]);
        t64_hwtelemetry_logf("T64BENCH,E2E_STAGES,%s,engram=0\n",line);
        if(crc!=sol5_case_crc[c]||!guards_ok())goto failed;
        sc64aux_poll();if(sc64aux_halted())goto failed;
    }
    t64_hwtelemetry_logf("T64BENCH,SOL5_STREAM_HEAP,rdram_accounted_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u\n",rdram_peak,heap_peak,heap_total);
    t64_hwtelemetry_logf("T64BENCH,SOL5_STREAM_END,guards=%u,aux=%u\n",guards_ok(),sc64aux_ready());
    sol5_video_log();sol5_video_finish(true);
    t64_hwtelemetry_logf("STATUS,sol5_stream_ffn,passed\n");t64_hwtelemetry_flush(true);idle();
failed:
    sol5_video_finish(false);
    if(pending) { dma_wait(); }
    sol5_video_log();
    t64_hwtelemetry_logf("STATUS,sol5_stream_ffn,failed\n");t64_hwtelemetry_flush(true);idle();return 1;
}
