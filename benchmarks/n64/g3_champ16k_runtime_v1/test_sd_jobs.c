/* Host transport fakes only: production SD job functions are extracted by
 * run_sd_jobs_check.sh, and the production ring/PI chain is included directly. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_chain.h"
#define X5V6_SD_BRAM 0
#define X5V6_ENGRAM_REAL 1
#define X5E_LOOKUPS 8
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
static uint32_t sd_lba[8],sd_ent[8],sd_rd_ticks[8],sd_ids[4];
static uint8_t sd_buf[8][512];
static uint32_t x5r_lookup(uint32_t *ids,unsigned tok,unsigned j,uint32_t *entry) { (void)ids; *entry=j; return 1000+tok*8+j; }
static int cart_card_rd_dram(void *p,uint32_t lba,unsigned n) {
    assert(!busy && !chain.pending && chain.sd_hold && n==1);
    read_count++; if (read_count==fail_at) return -1;
    memset(p,(int)(lba&255),512); return 0;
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
int main(void) {
    float out[512]; g3_rows_rom=0x10000000;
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
}
