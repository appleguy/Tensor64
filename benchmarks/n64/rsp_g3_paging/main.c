/* Production paired INT4 Batch: same-unroll generic vs specialized pages.
 * Ares proves numerical/control-flow behavior only. Counter scopes are logged. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "abi.h"
#include "generated.h"
#include "../kernels/t64_kernels.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#ifndef T64_BUILD_SHA
#define T64_BUILD_SHA "unknown"
#endif
#ifndef G3_SOURCE_SHA
#define G3_SOURCE_SHA "unknown"
#endif
#ifndef G3_PAGED
#error G3_PAGED must select the generic or paged build
#endif
#define G3_DP_CLOCK (*(volatile uint32_t *)0xa4100010u)
#define G3_DP_STATUS (*(volatile uint32_t *)0xa410000cu)
#define G3_SP_STATUS (*(volatile uint32_t *)0xa4040010u)
#define G3_SP_ADDR (*(volatile uint32_t *)0xa4040000u)
#define G3_DRAM_ADDR (*(volatile uint32_t *)0xa4040004u)
#define G3_RD_LEN (*(volatile uint32_t *)0xa4040008u)
#define G3_DMA_PENDING (4u | 8u)
#define G3_WRAP_COUNT ((1u << 24) * 3u / 4u)
_Static_assert(PAGING_WINDOW_OFFSET == G3_WINDOW_OFFSET, "window ABI");
_Static_assert(PAGING_WINDOW_SIZE == G3_WINDOW_SIZE, "window capacity");
_Static_assert(PAGING_PAGE_COUNT == 3 && PAGING_DESCRIPTOR_BYTES == 16, "table ABI");
_Static_assert(PAGING_ABI_VERSION == 1, "descriptor ABI");

static const unsigned shapes[G3_FIXTURES][2] = {
    {32,64}, {64,128}, {128,512}, {512,512}, {704,512},
    {512,704}, {640,512}, {512,640}, {64,576}, {96,1024}
};
typedef struct {
    uint8_t weights[G3_MAX_WEIGHT_BYTES] __attribute__((aligned(16)));
    int16_t act[G3_MAX_COLS] __attribute__((aligned(16)));
    uint8_t scales[G3_MAX_SCALE_BYTES] __attribute__((aligned(16)));
    uint8_t expected[G3_MAX_ROWS * 4] __attribute__((aligned(16)));
    unsigned rows, cols;
    uint32_t input_crc, expected_crc;
} fixture;
static fixture fixtures[G3_FIXTURES] __attribute__((aligned(16)));
static uint8_t legacy[G3_MAX_WEIGHT_BYTES] __attribute__((aligned(16)));
static int32_t oracle[G3_MAX_ROWS];
static int32_t sums[G3_MAX_COLS / 64] __attribute__((aligned(16)));
static uint8_t dmem[G3_DMEM_BYTES] __attribute__((aligned(16)));
static uint8_t readback[G3_DMEM_BYTES] __attribute__((aligned(16)));
static uint8_t command[G3_COMMAND + 32] __attribute__((aligned(16)));
static uint8_t output[32 + G3_MAX_ROWS * 4 + 32] __attribute__((aligned(16)));
static uint32_t crc_table[256];
static const char *variant = G3_PAGED ? "paged" : "generic";

static void put16(uint8_t *p, uint16_t v) { p[0]=v>>8; p[1]=v; }
static unsigned get16(const uint8_t *p) { return (unsigned)p[0]<<8 | p[1]; }
static void put32(uint8_t *p, uint32_t v) { p[0]=v>>24; p[1]=v>>16; p[2]=v>>8; p[3]=v; }
static uint32_t get32(const uint8_t *p) { return (uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | (uint32_t)p[2]<<8 | p[3]; }
static uint32_t random_word(uint32_t *s) { *s^=*s<<13; *s^=*s>>17; *s^=*s<<5; return *s; }
static void crc_init(void) {
    for (unsigned i=0;i<256;++i) {
        uint32_t c=i;
        for (unsigned j=0;j<8;++j) c=(c>>1)^(0xedb88320u & -(c&1u));
        crc_table[i]=c;
    }
}
static uint32_t crc_update(uint32_t c, const void *data, unsigned bytes) {
    const uint8_t *p=data;
    for (unsigned i=0;i<bytes;++i) c=crc_table[(c^p[i])&255u]^(c>>8);
    return c;
}
static uint32_t crc(const void *p, unsigned n) { return ~crc_update(0xffffffffu,p,n); }
static void group_sums(const fixture *f) {
    for (unsigned g=0;g<f->cols/64;++g) {
        int32_t sum=0;
        for (unsigned j=0;j<64;++j) sum+=f->act[g*64+j];
        sums[g]=sum;
    }
    data_cache_hit_writeback(sums, f->cols/64*4);
}

/* Logical data and the scalar legacy-packed oracle are shared by both ROMs.
 * Inputs vary between rows, groups, shapes and fixtures; expected bytes are
 * generated once outside every timed call by the checked production C oracle. */
static bool make_fixture(unsigned id) {
    fixture *f=&fixtures[id];
    f->rows=shapes[id][0]; f->cols=shapes[id][1];
    unsigned bytes=f->rows*f->cols/2, scale_bytes=f->rows/8*(f->cols/64)*2;
    assert(bytes<=sizeof(f->weights) && scale_bytes<=sizeof(f->scales));
    memset(legacy,0,bytes); memset(f->weights,0,bytes);
    uint32_t rng=0x6d2b79f5u ^ (id*0x9e3779b9u);
    for (unsigned c=0;c<f->cols;++c) {
        int32_t x=(int32_t)(random_word(&rng)%2049u)-1024;
        if ((c&63u)==0) x=-8191;
        if ((c&63u)==1) x=8191;
        if (id==9) x=(c&1u)?8191:-8191;
        f->act[c]=(int16_t)x;
    }
    static const uint16_t scale_values[]={1,511,512,513,16384,32767};
    for (unsigned g=0;g<f->cols/64;++g)
        for (unsigned t=0;t<f->rows/8;++t)
            put16(f->scales+2*(g*(f->rows/8)+t),scale_values[(g+t+id)%6]);
    for (unsigned r=0;r<f->rows;++r) for (unsigned c=0;c<f->cols;++c) {
        unsigned code=random_word(&rng)&15u;
        unsigned g=c/64;
        unsigned pos=(g*(f->rows/8)+r/8)*256 + ((c%64)/4)*16 + (r%8)*2;
        put16(legacy+pos,get16(legacy+pos)|(code<<(4*(c%4))));
        unsigned paired=(g*(f->rows/32)+r/32)*1024 + ((r%32)/16)*512 + (c%64)*8 + r%8;
        f->weights[paired] |= (r%16)<8 ? code : ((code^8u)<<4);
    }
    t64_mat m={f->rows,f->cols,legacy,f->scales};
    t64_quant q={f->act,sums,1.0f,f->cols};
    if (t64_gemv_i4_q6_checked(&m,&q,oracle)!=T64_STATUS_OK) return false;
    for (unsigned r=0;r<f->rows;++r) {
        uint32_t bits=(uint32_t)oracle[r];
        unsigned p=(r/8)*32+(r%8)*2;
        put16(f->expected+p,(uint16_t)bits);
        put16(f->expected+p+16,(uint16_t)(bits>>16));
    }
    uint32_t h=crc_update(0xffffffffu,f->weights,bytes);
    h=crc_update(h,f->act,f->cols*2);
    f->input_crc=~crc_update(h,f->scales,scale_bytes);
    f->expected_crc=crc(f->expected,f->rows*4);
    data_cache_hit_writeback(f->weights,bytes);
    data_cache_hit_writeback(f->act,f->cols*2);
    data_cache_hit_writeback(f->scales,scale_bytes);
    return true;
}

static bool descriptors_valid(void) {
    for (unsigned p=0;p<PAGING_PAGE_COUNT;++p) {
        const uint8_t *d=paging_descriptors+p*16;
        uint32_t off=get32(d), n=get16(d+6)+1;
        if ((off&7u)||(n&7u)||n>G3_WINDOW_SIZE || off>PAGING_BLOB_SIZE || n>PAGING_BLOB_SIZE-off ||
            get16(d+4)!=(0x1000|G3_WINDOW_OFFSET) || get16(d+8)!=G3_WINDOW_OFFSET ||
            get16(d+10)!=1 || get32(d+12)!=p+1) return false;
    }
    return true;
}

static void init_dmem(void) {
    memset(dmem,0xa5,sizeof(dmem));
    memset(dmem,0,sizeof(command));
    static const uint16_t constants[6][8]={
        {15,15,15,15,15,15,15,15},
        {4096,4096,4096,4096,4096,4096,4096,4096},
        {256,256,256,256,256,256,256,256},
        {16,16,16,16,16,16,16,16},
        {1,65535,16384,64,128,0,0,0},
        {0,0x0f00,256,65024,8,0,0,0}
    };
    for (unsigned row=0;row<6;++row) for (unsigned lane=0;lane<8;++lane)
        put16(dmem+G3_CONSTS+row*16+lane*2,constants[row][lane]);
    data_cache_hit_writeback(dmem,sizeof(dmem));
    rsp_load_data(dmem,sizeof(dmem),0);
}

static unsigned guards(const fixture *f) {
    unsigned bad=0;
    for (unsigned i=0;i<sizeof(output);++i)
        if ((i<32 || i>=32+f->rows*4) && output[i]!=0xa5) ++bad;
    /* Only statistics and the production scratch state are mutable. */
    for (unsigned i=32;i<sizeof(readback);++i) {
        if (i>=G3_STATE && i<G3_CONSTS) continue;
        uint8_t want=i<sizeof(command)?command[i]:dmem[i];
        if (readback[i]!=want) ++bad;
    }
    return bad;
}

/* Version 1's compiled ready snapshot immediately fed SUBU. The two preserved
 * physical captures report either the endpoint difference or one tick less.
 * Keep the Count result away from its first use and order memory operations
 * around each snapshot. This hardens the apparatus; the suspected forwarding
 * explanation still needs an isolated physical check. Version 2 is strict. */
static inline uint32_t count_snapshot(void) {
    uint32_t value;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\n.set pop"
                     : "=r"(value) : : "memory");
    return value;
}

typedef struct { uint32_t issue,ready,observed,wait,enqueue,bytes; } load_timing;
static void issue_page(unsigned page, load_timing *t) {
    const uint8_t *d=paging_descriptors+page*16;
    assert((G3_SP_STATUS&1u) && !(G3_SP_STATUS&G3_DMA_PENDING));
    t->bytes=get16(d+6)+1;
    t->issue=count_snapshot();
    G3_SP_ADDR=get16(d+4);
    G3_DRAM_ADDR=PhysicalAddr(paging_blob+get32(d));
    __asm__ volatile("sync" ::: "memory");
    G3_RD_LEN=t->bytes-1;
    t->enqueue=count_snapshot()-t->issue;
}
static void finish_page(load_timing *t) {
    if (G3_SP_STATUS&G3_DMA_PENDING) {
        uint32_t start=count_snapshot();
        while (G3_SP_STATUS&G3_DMA_PENDING) {
            assert((uint32_t)(count_snapshot()-start)<TICKS_PER_SECOND/2u);
        }
        t->wait=count_snapshot()-start;
    }
    t->ready=count_snapshot();
    t->observed=t->ready-t->issue;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init(G3_PAGED?"g3_paged":"g3_generic",T64_BUILD_SHA);
    debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
    rsp_init(); rsp_wait(); crc_init();
    assert(descriptors_valid());
    uint32_t dataset=2166136261u;
    for (unsigned i=0;i<G3_FIXTURES;++i) {
        assert(make_fixture(i));
        dataset=(dataset^fixtures[i].input_crc)*16777619u;
        dataset=(dataset^fixtures[i].expected_crc)*16777619u;
        sc64aux_poll();
    }
    data_cache_hit_writeback((void *)paging_resident,sizeof(paging_resident));
    data_cache_hit_writeback((void *)paging_blob,sizeof(paging_blob));
    rsp_load_code((void *)paging_resident,sizeof(paging_resident),0);
    if (!G3_PAGED)
        rsp_load_code((void *)(paging_blob+get32(paging_descriptors)),get16(paging_descriptors+6)+1,G3_WINDOW_OFFSET);
    init_dmem();
    wait_ms(3000);
    uint32_t dpc_before=G3_DP_CLOCK, count_before=count_snapshot();
    for (volatile unsigned i=0;i<1024;++i) __asm__ volatile("nop");
    uint32_t dpc_delta=(G3_DP_CLOCK-dpc_before)&0x00ffffffu;
    uint32_t count_delta=count_snapshot()-count_before;
    debugf("T64G3,START,version=2,variant=%s,calls=%u,fixtures=%u,source_sha=%s,dataset=%08" PRIx32 "\n",
           variant,G3_CALLS,G3_FIXTURES,G3_SOURCE_SHA,dataset);
    debugf("T64G3,CLOCK,dp_status=%" PRIu32 ",dpc_delta=%" PRIu32 ",count_delta=%" PRIu32
           ",nominal_count_hz=46875000,nominal_rcp_hz=62500000,scope=uncalibrated\n",G3_DP_STATUS,dpc_delta,count_delta);
    unsigned done=0,errors=0,guard_errors=0,timing_invalid=0,reloads=0,cached=0,wide=0;
    unsigned resident_page=~0u;
    uint32_t digest=2166136261u;
    for (unsigned i=0;i<G3_CALLS;++i) {
        unsigned id=(i*7+(i/10)*3)%G3_FIXTURES;
        const fixture *f=&fixtures[id];
        unsigned page=G3_PAGED?(f->cols<=512?1:2):0;
        bool reload=G3_PAGED && page!=resident_page;
        memset(output,0xa5,sizeof(output));
        data_cache_hit_writeback_invalidate(output,sizeof(output));
        memset(command,0,sizeof(command));
        put32(command+G3_COMMAND,PhysicalAddr(f->weights));
        put32(command+G3_COMMAND+4,PhysicalAddr(f->act));
        put32(command+G3_COMMAND+8,PhysicalAddr(output+32));
        put32(command+G3_COMMAND+12,f->rows);
        put32(command+G3_COMMAND+16,PhysicalAddr(f->scales));
        put32(command+G3_COMMAND+20,PhysicalAddr(sums));
        put32(command+G3_COMMAND+24,f->cols/64);
        load_timing load={0};
        uint32_t begin=count_snapshot();
        if (reload) { issue_page(page,&load); ++reloads; }
        uint32_t prep_start=count_snapshot();
        /* Useful CPU work from the GEMV ABI; no oracle/fixture generation is
         * credited as overlap. Both arms perform this identical preparation. */
        group_sums(f);
        uint32_t prep=count_snapshot()-prep_start;
        if (reload) { finish_page(&load); resident_page=page; }
        data_cache_hit_writeback(command,sizeof(command));
        rsp_load_data(command,sizeof(command),0);
        rsp_run_async(); rsp_wait();
        uint32_t wall=count_snapshot()-begin;
        data_cache_hit_invalidate(output,sizeof(output));
        rsp_read_data(readback,sizeof(readback),0);
        data_cache_hit_invalidate(readback,sizeof(readback));
        unsigned bad=0;
        for (unsigned j=0;j<f->rows*4;++j) if (output[32+j]!=f->expected[j]) ++bad;
        uint32_t kernel=get32(readback+G3_KERNEL_TICKS), compute=get32(readback+G3_COMPUTE_TICKS);
        uint32_t start=get32(readback+G3_KERNEL_START), end=get32(readback+G3_KERNEL_END);
        uint32_t groups=get32(readback+G3_GROUPS_SEEN);
        if (get32(readback+G3_STATUS)!=1 || get32(readback+G3_SIGNATURE)!=page ||
            groups!=(f->rows/32)*(f->cols/64) || ((end-start)&0x00ffffffu)!=kernel || compute>kernel) ++bad;
        unsigned guard_bad=guards(f);
        bool valid=dpc_delta && kernel && compute && wall<G3_WRAP_COUNT;
        uint32_t out_crc=crc(output+32,f->rows*4);
        digest=(digest^out_crc)*16777619u;
        errors+=bad; guard_errors+=guard_bad; timing_invalid+=!valid; ++done;
        if (f->cols<=512) ++cached; else ++wide;
        debugf("T64G3,SAMPLE,index=%u,fixture=%u,rows=%u,cols=%u,page=%u,reload=%u,page_bytes=%" PRIu32
               ",groups_seen=%" PRIu32 ",compute_dpc=%" PRIu32 ",kernel_dpc=%" PRIu32
               ",kernel_start=%" PRIu32 ",kernel_end=%" PRIu32 ",wall_count=%" PRIu32 ",prep_count=%" PRIu32
               ",load_issue_count=%" PRIu32 ",load_ready_count=%" PRIu32 ",load_observed_count=%" PRIu32
               ",load_wait_count=%" PRIu32 ",load_enqueue_count=%" PRIu32 ",input_crc=%" PRIu32
               ",expected_crc=%" PRIu32 ",output_crc=%" PRIu32 ",errors=%u,guard_errors=%u,timing_valid=%u\n",
               i,id,f->rows,f->cols,page,reload,load.bytes,groups,compute,kernel,start,end,wall,prep,
               load.issue,load.ready,load.observed,load.wait,load.enqueue,f->input_crc,f->expected_crc,out_crc,bad,guard_bad,valid);
        if (bad || guard_bad) break;
        if ((i&31u)==31u) sc64aux_progress();
    }
    bool ok=done==G3_CALLS && !errors && !guard_errors;
    debugf("T64G3,DONE,ok=%u,calls=%u,oracle_errors=%u,guard_errors=%u,timing_invalid=%u,reloads=%u,cached_calls=%u,wide_calls=%u,checksum=%" PRIu32 "\n",
           ok,done,errors,guard_errors,timing_invalid,reloads,cached,wide,digest);
    sc64aux_finish(ok);
    t64_status_idle("pending session teardown",G3_PAGED?"g3_paged":"g3_generic",T64_BUILD_SHA,ok?"PASS: exact GEMV":"FAIL: GEMV mismatch");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
