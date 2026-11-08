/* Host transport fakes only: production SD job functions are extracted by
 * run_sd_jobs_check.sh, and the production ring/PI chain is included directly. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_chain.h"
#include "x5v6_engram_real.h"
#define X5V6_SD_BRAM 0
#define X5V6_ENGRAM_REAL 1
#define E_VOCAB 16384
#define E_D 512
#define POL_SD_HOLD 1
#define POL_SD_SCHED 2
#define EV_SD_JOB_BEG 1
#define EV_SD_READ_BEG 2
#define EV_SD_READ_END 3
#define EV_CACHE_BEG 4
#define EV_CACHE_END 5
#define EV_SD_JOB_END 6
#define EV_SD_PI_WAIT_BEG 7
#define EV_SD_PI_WAIT_END 8
#define X5_STEP_FAIL(...) ((void)0)
#define TICKS_FROM_MS(x) (x)
static uint32_t tick;
#define TICKS_READ() (++tick)
typedef struct { int policy, pending; } stream_context;
static stream_context stream;
static w7_chain chain;
static int busy, shared, expert, finalized, read_count, fail_at, row_dmas;
static bool start(void *p,uint64_t k) { (void)p;(void)k; assert(!busy); busy=1; shared++; return true; }
static bool hw_busy(void *p) { (void)p; return busy; }
static bool second(void *p,uint64_t k) { (void)p;(void)k; assert(!busy); busy=1; expert++; return true; }
static void done(void *p,uint64_t k) { (void)p;(void)k; assert(!busy); finalized++; }
static const w7_chain_hw chain_hw={NULL,start,hw_busy,done,second};
static void disable_interrupts(void) {}
static void enable_interrupts(void) {}
static void chain_poll_guarded(void) { busy=0; w7_chain_poll(&chain,&chain_hw); }
static bool chain_quiesce(void) { chain.stopped=1; while(chain.pending) chain_poll_guarded(); return true; }
static void fence_pending(void) { stream.pending=0; }
static bool policy_irq(int p) { (void)p; return true; }
static void x5t(unsigned a,unsigned b) { (void)a;(void)b; }
static bool w7_expired(uint32_t a,uint32_t b) { return tick-a>b; }
static unsigned sd_pending,sd_done,sd_failed,sd_cur_token;
static uint32_t sd_job_ticks,sd_pi_wait_ticks,sd_job_start_tick,sd_token_start_tick,sd_jobs,sd_last_job_reason;
static uint32_t sd_lba[8],sd_ent[8],sd_rd_ticks[8];
static uint8_t sd_ids[256];
static FILE *bank;
static uint8_t sd_buf[8][512];
static int cart_card_rd_dram(void *p,uint32_t lba,unsigned n) {
    assert(!busy && !chain.pending && chain.sd_hold && n==1);
    read_count++; if (read_count==fail_at) return -1;
    if (bank) { assert(lba >= X5R_BASE_LBA); assert(fseek(bank, (long)(lba-X5R_BASE_LBA)*512, SEEK_SET)==0); assert(fread(p,512,1,bank)==1); }
    else memset(p,(int)(lba&255),512); return 0;
}
static void data_cache_hit_invalidate(void *p,size_t n) { (void)p;(void)n; }
#include "production_sd_functions.h"
typedef struct { unsigned rows,cols; const uint8_t *codes,*scales; } e_mat;
typedef struct { e_mat g3_head_a,g3_head_b; bool (*g3_read_input)(void *,unsigned,float *); void *g3_input_ctx; } e_model;
static e_model model;
static uint32_t sc64aux_pi_reset_count(void) { return 0; }
static void kernel_cache_wbi(void *p,size_t n) { (void)p;(void)n; }
static void kernel_cache_inv(void *p,size_t n) { (void)p;(void)n; }
static void dma_read(void *p,uint32_t a,size_t n) { (void)a; assert(!busy&&!chain.pending&&chain.stopped&&!sd_pending); memset(p,0,n); row_dmas++; }
static bool file_info(const char *n,uint32_t *a,uint32_t *z) { (void)n;(void)a;(void)z;return false; }
static bool load_asset(const char *n,void **p,size_t *z) { (void)n;(void)p;(void)z;return false; }
#include "guest_binding.h"
static void verify_source_row(const char *dir, unsigned j, unsigned idx, const uint8_t *got) {
    char path[1024]; uint8_t expected[34];
    assert(snprintf(path,sizeof path,"%s/table%u.rows34",dir,j)>0);
    FILE *f=fopen(path,"rb"); assert(f); assert(fseek(f,(long)idx*34,SEEK_SET)==0);
    assert(fread(expected,34,1,f)==1); fclose(f); assert(!memcmp(got,expected,34));
}
static void verify_bank(const char *dir) {
    /* Extent starts/ends and slot/sector transitions, all eight tables. */
    uint8_t sector[512];
    for (unsigned j=0;j<8;j++) {
        unsigned n=j<4 ? X5R_ROWS_O2 : X5R_ROWS_O3;
        unsigned probes[]={0,1,3,4,5,n-2,n-1};
        for(unsigned k=0;k<sizeof probes/sizeof probes[0];k++) {
            uint32_t ent,lba=x5r_lba(j,probes[k],&ent);
            assert(lba>=X5R_BASE_LBA && lba<=X5R_LAST_LBA);
            assert(fseek(bank,(long)(lba-X5R_BASE_LBA)*512,SEEK_SET)==0);
            assert(fread(sector,512,1,bank)==1);
            verify_source_row(dir,j,probes[k],sector+ent*X5R_ENTRY_STRIDE);
        }
    }
    /* Find actual token contexts hashing to first/last row in each extent;
       exercise the production eight-sector job, not just x5r_lba directly. */
    for(unsigned target=0;target<8;target++) for(unsigned edge=0;edge<2;edge++) {
        unsigned n=target<4 ? X5R_ROWS_O2 : X5R_ROWS_O3, wanted=edge ? n-1 : 0;
        bool found=false;
        uint32_t z=0x9e3779b9u+target*0x12345u+edge;
        for(unsigned attempt=0;attempt<5000000;attempt++) {
            z=z*1664525u+1013904223u; unsigned p2=(z>>8)%16384;
            z=z*1664525u+1013904223u; unsigned p1=(z>>8)%16384;
            z=z*1664525u+1013904223u; unsigned cur=(z>>8)%16384;
            if(x5r_row_index(target,p2,p1,cur)!=wanted) continue;
            sd_ids[0]=p2>>8; sd_ids[1]=p2; sd_ids[2]=p1>>8; sd_ids[3]=p1; sd_ids[4]=cur>>8; sd_ids[5]=cur;
            stream.policy=0; assert(sd_token_start(&stream,2)); assert(sd_service(true));
            verify_source_row(dir,target,wanted,sd_buf[target]+sd_ent[target]*X5R_ENTRY_STRIDE);
            found=true; break;
        }
        assert(found);
    }
    /* Token-start and forced service execute the real job and lookup. */
    for(unsigned i=0;i<12;i++) { unsigned v=(i*1937+37)%16384; sd_ids[2*i]=v>>8; sd_ids[2*i+1]=v; }
    for(unsigned tok=0;tok<12;tok++) {
        stream.policy=0; assert(sd_token_start(&stream,tok)); assert(sd_service(true));
        assert(sd_done&&!sd_failed);
        uint32_t cur=(sd_ids[2*tok]<<8)|sd_ids[2*tok+1];
        uint32_t p1=tok ? (sd_ids[2*tok-2]<<8)|sd_ids[2*tok-1] : X5R_SENTINEL;
        uint32_t p2=tok>1 ? (sd_ids[2*tok-4]<<8)|sd_ids[2*tok-3] : X5R_SENTINEL;
        for(unsigned j=0;j<8;j++) {
            unsigned idx=x5r_row_index(j,p2,p1,cur);
            verify_source_row(dir,j,idx,sd_buf[j]+sd_ent[j]*X5R_ENTRY_STRIDE);
        }
    }
}
int main(int argc, char **argv) {
    float out[512]; g3_rows_rom=0x10000000;
    assert(X5R_SENTINEL == E_VOCAB && X5R_SENTINEL != 8192);
    /* Token 8192 is a real vocabulary member, not missing context. */
    uint8_t ids[4] = {0x20,0x00,0x00,0x2a}; uint32_t e;
    assert(x5r_lookup(ids,0,0,&e)==x5r_lba(0,x5r_row_index(0,X5R_SENTINEL,X5R_SENTINEL,8192),&e));
    assert(x5r_row_index(0,X5R_SENTINEL,8192,42)!=x5r_row_index(0,X5R_SENTINEL,X5R_SENTINEL,42));
    w7_chain_init(&chain,2); w7_chain_poll(&chain,&chain_hw);
    assert(chain.pending&&busy&&shared==1);
    stream.policy=POL_SD_HOLD;
    /* Production token-start takes SD hold, completes shared phase, and
       leaves the expert phase in flight rather than losing its ownership. */
    assert(sd_token_start(&stream,0));
    assert(sd_pending&&chain.sd_hold&&chain.pending&&expert==1&&!read_count);
    assert(g3_read_input(NULL,0,out));
    assert(read_count==8&&sd_jobs==1&&sd_done&&!sd_pending&&!sd_failed);
    assert(finalized==1&&row_dmas==1&&!chain.sd_hold&&!chain.stopped);
    assert(chain.pending&&shared==2); /* resumed only after row DMA */
    /* deferred policy and a transport failure: no row DMA, error sticky,
       hold released by the production service and previous stop restored. */
    chain.stopped=1; while(chain.pending) chain_poll_guarded();
    stream.policy=0; assert(sd_token_start(&stream,1));
    fail_at=read_count+3; assert(!g3_read_input(NULL,1,out));
    assert(sd_failed&&!sd_pending&&!chain.sd_hold&&chain.stopped&&row_dmas==1);
    puts("production SD token/job/service + two-phase PI chain + row arbitration: PASS");
    if(argc==3) {
        bank=fopen(argv[1],"rb"); assert(bank); fail_at=0; chain.stopped=1;
        verify_bank(argv[2]); fclose(bank);
        puts("full SOL11 SD bank: production lookup/job vs source CPU rows and extent boundaries: PASS");
    } else assert(argc==1);
}
