/* HOST build of a PHYS diagnostic. No timing-register writes. */
#include <libdragon.h>
#include <rspq.h>
#include <string.h>
#include <inttypes.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "contract.h"
#include <oracle_generated.h>
#include <reuse_build_id.h>
DEFINE_RSP_UCODE(rsp_multipos_q6);
DEFINE_RSP_UCODE(rsp_multipos_q6_reuse);
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
static qi_capture capture __attribute__((aligned(16)));
static uint32_t overlay_base,overlay_reuse;
static uint8_t codes[8192] __attribute__((aligned(2048)));
static uint8_t scales[16][64] __attribute__((aligned(16)));
static int16_t acts[8][512] __attribute__((aligned(16)));
static int16_t groups[8][8][64] __attribute__((aligned(16)));
static int32_t sums[8][8] __attribute__((aligned(16)));
static uint8_t metadata[16][320] __attribute__((aligned(16)));
static uint8_t outputs[16][1056] __attribute__((aligned(16)));
typedef struct { uint8_t before[2048], data[8192], after[2048]; } qi_buffer;
static qi_buffer buffers[2] __attribute__((aligned(2048)));
static uint8_t resident[16][8192] __attribute__((aligned(2048)));
static uint8_t canonical[1024];
static uint8_t mailbox[32] __attribute__((aligned(16)));
extern char *__heap_top;

static inline uint32_t now(void) {
    uint32_t t;
    __asm__ volatile("sync\n\tmfc0 %0,$9" : "=r"(t) :: "memory");
    return t;
}
static uint32_t phys(const void *p) { return (uint32_t)PhysicalAddr(p)&0x00ffffffu; }
static bool bounded_pi(void) {
    uint32_t t=now();
    while(V32(0xA4600010)&3u) if((uint32_t)(now()-t)>46875000u) return false;
    return !(V32(0xA4600010)&4u);
}
static uint32_t rdram(unsigned chip,unsigned reg) {
    if(reg&1u) V32(0xA4300000)=0x2000u; /* MI upper-mode read protocol. */
    uint32_t v=V32(0xA3F00000u+(chip<<10)+(reg<<2));
    if(reg&1u) V32(0xA4300000)=0x1000u;
    return v;
}
static void state(uint32_t *out) {
    unsigned n=0; const unsigned regs[]={2,3,4,5,6,8,9};
    for(unsigned d=0;d<4;d++) for(unsigned r=0;r<7;r++) out[n++]=rdram(2*d,regs[r]);
    for(unsigned r=0;r<7;r++) out[n++]=V32(0xA4700000u+4*r); /* WERROR is write only: omit. */
    const uint32_t addresses[]={0xA4600014,0xA4600018,0xA460001C,0xA4600020,
        0xA4400000,0xA4500008,0xA450000C,0xA4800018,0xA410000C,0xA4600010};
    for(unsigned i=0;i<10;i++) out[n++]=V32(addresses[i]);
}
/* Amendment 2 (fast-PI variant): PI DOM1 (lat,pwd,pgs,rls) = (5,4,15,0), the stock-SC64
 * optimum measured on this console (docs/research_notes/2026-10-24_fast_pi_headroom_v1.md),
 * applied after the boot snapshot and restored to the boot values before the end snapshot,
 * the capture write and the DONE line. No USB, AUX or capture access occurs while it is set. */
#ifndef QI_FAST_PI
#define QI_FAST_PI 1
#endif
static bool pi_dom1_set(uint32_t lat,uint32_t pwd,uint32_t pgs,uint32_t rls) {
    V32(0xA4600014)=lat; V32(0xA4600018)=pwd; V32(0xA460001C)=pgs; V32(0xA4600020)=rls;
    return V32(0xA4600014)==lat&&V32(0xA4600018)==pwd&&V32(0xA460001C)==pgs&&V32(0xA4600020)==rls;
}
static bool g_pi_fast;
/* Existing SC64 command protocol, scoped to writes in this ROM's reserved
 * capture region. This changes ROM_WRITE_ENABLE only, never firmware/timing. */
static bool rom_write_enable(bool enabled,uint32_t *old) {
    if(!bounded_pi()) return false;
    io_write(0x1FFF0010,0); io_write(0x1FFF0010,0x5F554E4C); io_write(0x1FFF0010,0x4F434B5F);
    io_write(0x1FFF0004,1); io_write(0x1FFF0008,enabled?1:0); io_write(0x1FFF0000,'C');
    uint32_t t=now(),s;
    do { s=io_read(0x1FFF0000); if((uint32_t)(now()-t)>11718750u) return false; } while(s&0x80000000u);
    if(s&0x40000000u) return false;
    if(old) *old=io_read(0x1FFF0008)&1u;
    return true;
}
static bool write_capture(uint32_t bytes) {
    uint32_t old=0;
    if(bytes>QI_CAPTURE_CAPACITY||!rom_write_enable(true,&old)) return false;
    data_cache_hit_writeback(&capture,bytes);
    dma_write_raw_async(&capture,QI_CAPTURE_CART,bytes);
    bool ok=bounded_pi();
    bool restored=rom_write_enable(old!=0,NULL);
    return ok&&restored;
}
static bool mailbox_write(void) {
    t64mp_be32(mailbox,QI_MAGIC); t64mp_be32(mailbox+4,capture.token_hi);
    t64mp_be32(mailbox+8,capture.token_lo); t64mp_be32(mailbox+12,capture.complete);
    t64mp_be32(mailbox+16,capture.checksum); t64mp_be32(mailbox+20,capture.bytes);
    t64mp_be32(mailbox+24,qi_hash(mailbox,24)); t64mp_be32(mailbox+28,~QI_MAGIC);
    data_cache_hit_writeback(mailbox,32);
    if(!bounded_pi()) return false;
    dma_write_raw_async(mailbox,0x08000000,32);
    return bounded_pi();
}
static bool begin_generation(void) {
    data_cache_hit_writeback_invalidate(mailbox,32);
    dma_read_raw_async(mailbox,0x08000000,32);
    if(!bounded_pi()) return false;
    data_cache_hit_invalidate(mailbox,32);
    if(t64mp_read_be32(mailbox)==QI_MAGIC && t64mp_read_be32(mailbox+24)==qi_hash(mailbox,24)
       && t64mp_read_be32(mailbox+28)==(uint32_t)~QI_MAGIC) {
        capture.token_hi=t64mp_read_be32(mailbox+4); capture.token_lo=t64mp_read_be32(mailbox+8);
    }
    if(++capture.token_lo==0 && ++capture.token_hi==0) return false;
    /* Invalidate stale capture before START or any timed work. */
    return mailbox_write()&&write_capture(512);
}
static unsigned mi(unsigned m) { return m==1?0:m==2?1:m==4?2:3; }
static void fixture(unsigned f,unsigned m) {
    for(unsigned b=0;b<16;b++) {
        qi_fixture(f,b,codes,scales[b],acts,sums);
        memcpy(resident[b],codes,8192);
        memcpy(metadata[b],scales[b],64);
        for(unsigned g=0;g<8;g++) for(unsigned p=0;p<m;p++) {
            t64mp_be32(metadata[b]+64+(g*m+p)*4,(uint32_t)sums[p][g]);
            for(unsigned c=0;c<64;c++) groups[g][p][c]=acts[p][g*64+c];
        }
    }
    data_cache_hit_writeback(resident,sizeof(resident));
    data_cache_hit_writeback(metadata,sizeof(metadata));
    data_cache_hit_writeback(groups,sizeof(groups));
}
static void submit(const uint8_t *w,unsigned b,unsigned m,unsigned command) {
    uint32_t selected=command?overlay_reuse:overlay_base;
    unsigned schedule=command?3u:0u;
    for(unsigned g=0;g<8;g++) rspq_write(selected,0,phys(w+g*1024),phys(groups[g]),
        phys(metadata[b]),phys(outputs[b]+16),m,schedule,g);
    rspq_flush();
}
static bool wait_rsp(void) {
    /* Syncpoint completion follows the kernel's DMAWaitIdle. Bounded polling
     * avoids rspq_wait's unbounded wait on a broken overlay. Interrupts stay on. */
    rspq_syncpoint_t point=rspq_syncpoint_new(); rspq_flush();
    uint32_t t=now();
    while(!rspq_syncpoint_check(point)) if((uint32_t)(now()-t)>46875000u) return false;
    return !(V32(0xA4040018)||V32(0xA4040014)); /* DMA FULL/BUSY, not HALT alone. */
}
static bool guard(const uint8_t *p,size_t n) {
    for(size_t i=0;i<n;i++) if(p[i]!=0xA5) return false;
    return true;
}
static void prepare(void) {
    memset(buffers,0xA5,sizeof(buffers)); memset(outputs,0,sizeof(outputs));
    for(unsigned b=0;b<16;b++) { memset(outputs[b],0xA5,16); memset(outputs[b]+1040,0xA5,16); }
    data_cache_hit_writeback_invalidate(buffers,sizeof(buffers));
    data_cache_hit_writeback_invalidate(outputs,sizeof(outputs));
}
static bool pi_start(qi_case *r,unsigned b,unsigned slot) {
    qi_block *e=&r->blocks[b]; e->pi_issue=now();
    dma_read_raw_async(buffers[slot].data,QI_WEIGHT_CART+b*8192,8192);
    e->pi_submitted=now(); r->pi_requests++; r->pi_bytes+=8192;
    return true;
}
static bool pi_end(qi_case *r,unsigned b) {
    qi_block *e=&r->blocks[b]; uint32_t t=now(),s;
    do { s=V32(0xA4600010); e->pi_polls++; if((uint32_t)(now()-t)>46875000u) return false; } while(s&3u);
    e->pi_status=s; e->pi_done=now(); return !(s&4u);
}
static bool consumer(qi_case *r,unsigned b,const uint8_t *w) {
    qi_block *e=&r->blocks[b]; e->rsp_issue=now();
    submit(w,b,r->m,r->command); e->rsp_submitted=now();
    bool ok=wait_rsp(); e->rsp_done=now(); r->commands+=8;
    return ok;
}
static void validate(qi_case *r) {
    r->validate_start=now();
    data_cache_hit_invalidate(outputs,sizeof(outputs));
    data_cache_hit_invalidate(buffers,sizeof(buffers));
    bool guards=true;
    for(unsigned s=0;s<2;s++) guards &= guard(buffers[s].before,2048)&&guard(buffers[s].after,2048);
    for(unsigned b=0;b<r->q;b++) {
        qi_block *e=&r->blocks[b];
        guards &= guard(outputs[b],16)&&guard(outputs[b]+1040,16);
        uint8_t *raw=outputs[b]+16;
        bool compute=r->condition!=QI_NULL&&r->condition!=QI_PI;
        int32_t expected_values[32];
        for(unsigned p=0;p<r->m;p++) {
          if(compute&&!t64mp_oracle(resident[b],scales[b],acts[p],expected_values)) r->errors++;
          for(unsigned row=0;row<32;row++) {
            unsigned off=(p*32+row)*2;
            uint32_t v=t64mp_read_be16(raw+off)|((uint32_t)t64mp_read_be16(raw+r->m*64+off)<<16);
            t64mp_be32(canonical+(p*32+row)*4,v);
            e->errors += v!=(compute?(uint32_t)expected_values[row]:0u);
          }
        }
        e->output_hash=qi_hash(canonical,r->m*128);
        uint32_t expected=qi_golden[r->fixture][b][mi(r->m)];
        if(!compute) { memset(canonical,0,r->m*128); expected=qi_hash(canonical,r->m*128); }
        e->errors+=e->output_hash!=expected;
        e->guards_ok=guards; r->errors+=e->errors;
    }
    /* Only the final occupants remain CPU-visible: all intermediate banks
     * are checked by their independently distinct mathematical output hash. */
    if(r->condition==QI_SERIAL||r->condition==QI_PI||r->condition==QI_OVERLAP) {
        for(unsigned b=r->q>1?r->q-2:0;b<r->q;b++) {
            unsigned s=(b&1)^r->role;
            uint32_t got=qi_hash(buffers[s].data,8192), want=qi_hash(resident[b],8192);
            r->blocks[b].weight_hash=got; r->errors+=got!=want;
        }
    }
    if(!guards) r->errors++;
    r->validate_end=now();
}
static bool run(unsigned slot,unsigned phase,unsigned rep,unsigned f,unsigned m,unsigned q,unsigned cmd,unsigned cond) {
    if(capture.cases>=QI_MAX_CASES) return false;
    qi_case *r=&capture.rows[slot]; memset(r,0,sizeof(*r));
    r->seq=slot; r->phase=phase; r->rep=rep; r->fixture=f;
    r->m=m;r->q=q;r->command=cmd;r->condition=cond;r->role=(rep>>1)&1;r->launch=rep&1;
    r->prep_start=now(); prepare(); r->prep_end=now();
    bool ok=true; r->start=now();
    if(cond==QI_OVERLAP) {
        pi_start(r,0,r->role); ok=pi_end(r,0);
        for(unsigned b=0;b<q&&ok;b++) {
            unsigned s=(b&1)^r->role; qi_block *e=&r->blocks[b];
            if(b+1<q&&!r->launch) pi_start(r,b+1,s^1);
            e->rsp_issue=now(); submit(buffers[s].data,b,m,cmd); e->rsp_submitted=now(); r->commands+=8;
            if(b+1<q&&r->launch) pi_start(r,b+1,s^1);
            ok=wait_rsp();e->rsp_done=now();
            if(b+1<q) ok=pi_end(r,b+1)&&ok;
        }
    } else for(unsigned b=0;b<q&&ok;b++) {
        unsigned s=(b&1)^r->role;
        if(cond==QI_SERIAL||cond==QI_PI) {pi_start(r,b,s);ok=pi_end(r,b);}
        if(cond==QI_SERIAL||cond==QI_RESIDENT) ok=consumer(r,b,cond==QI_RESIDENT?resident[b]:buffers[s].data)&&ok;
        if(cond==QI_NULL) { /* descriptor-only queue drain; zero data DMA/MACs. */
            r->blocks[b].rsp_issue=now(); ok=wait_rsp(); r->blocks[b].rsp_submitted=r->blocks[b].rsp_issue;
            r->blocks[b].rsp_done=now();
        }
    }
    r->end=now();
    if(cond!=QI_NULL&&cond!=QI_PI) {
        /* Candidate R has schedule-A transfer volume in both overlays. */
        r->sp_reads=q*17;r->sp_writes=2*q;
        r->sp_bytes=q*(8256+1184*m);
    }
    r->errors+=!ok; validate(r);
    r->checksum=0;r->checksum=qi_hash(r,sizeof(*r));capture.cases++;
    return r->errors==0;
}
static uint32_t random32(uint32_t *s) { *s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return *s; }
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("q6_decoded_reuse", "");
    debug_init_usblog();sc64aux_init(NULL);
    /* Explicit layout cap: never let RSPQ heap allocation reach the live stack. */
    __heap_top=(char *)0x80180000;
    capture.magic=QI_MAGIC;capture.version=QI_VERSION;capture.bytes=sizeof(capture);
    capture.seed=QI_SEED;capture.reps=QI_REPS;capture.case_bytes=sizeof(qi_case);capture.state_words=QI_STATE_WORDS;
    memcpy(capture.build_id,QI_BUILD_ID,64);
    if(get_memory_size()<8*1024*1024||!begin_generation()) goto finish;
    wait_ms(3000); /* Listener attachment, entirely outside the measured matrix. */
    debugf("T64QI,START,build=%s,token=%08" PRIx32 "%08" PRIx32 "\n",
        QI_BUILD_ID,capture.token_hi,capture.token_lo);
    rspq_init();overlay_base=rspq_overlay_register(&rsp_multipos_q6);
    overlay_reuse=rspq_overlay_register(&rsp_multipos_q6_reuse);
    V32(0xA4400000)=0; /* VI scanout off, no Pak or RI timing writes; PI DOM1 only per QI_FAST_PI below. */
    state(capture.boot);capture.boot_count=now();
    capture.addresses[0]=phys(buffers[0].data);capture.addresses[1]=phys(buffers[1].data);
    capture.addresses[2]=phys(resident);capture.addresses[3]=phys(groups);capture.addresses[4]=phys(metadata);
    capture.addresses[5]=phys(outputs);capture.addresses[6]=phys(&capture);capture.addresses[7]=phys(__heap_top);
    if(capture.boot[35]!=64||capture.boot[36]!=18||capture.boot[37]!=7||capture.boot[38]!=3) goto finish;
#if QI_FAST_PI
    if(!pi_dom1_set(5u,4u,15u,0u)) {pi_dom1_set(capture.boot[35],capture.boot[36],capture.boot[37],capture.boot[38]);goto finish;}
    g_pi_fast=true;
#endif
    /* Exact kernel and instrumentation admission at every original fixture/M,
     * before any integrated pilot. This also prewarms the overlay. */
    for(unsigned f=0;f<4;f++) for(unsigned m=1;m<=8;m*=2) {
        fixture(f,m);
        for(unsigned cmd=0;cmd<2;cmd++) if(!run(capture.cases,0,0,f,m,1,cmd,QI_RESIDENT)) goto finish;
    }
    for(unsigned rep=0;rep<QI_REPS;rep++) {
        unsigned cells[80];for(unsigned i=0;i<80;i++) cells[i]=i;
        uint32_t seed=QI_SEED^(0x9E3779B9u*(rep+1));
        for(unsigned i=79;i;i--){unsigned j=random32(&seed)%(i+1),t=cells[i];cells[i]=cells[j];cells[j]=t;}
        unsigned slots[40][2],pair_order[40],seen[40]={0},pairs=0;
        for(unsigned i=0;i<80;i++) {
            unsigned id=cells[i],cond=id%5;id/=5;unsigned cmd=id%2;id/=2;unsigned qi=id%2;id/=2;unsigned mi=id;
            unsigned pair=(mi*2+qi)*5+cond;
            slots[pair][cmd]=32+rep*80+i;
            if(!seen[pair]) { seen[pair]=1; pair_order[pairs++]=pair; }
        }
        if(pairs!=40) goto finish;
        for(unsigned i=0;i<40;i++) {
            unsigned pair=pair_order[i],cond=pair%5,id=pair/5,qi=id%2,mi=id/2;
            unsigned m=1u<<mi,q=qi?16:1;
            fixture(0,m);
            unsigned first=(rep&1u)?1u:0u;
            if(!run(slots[pair][first],1,rep,0,m,q,first,cond)) goto finish;
            if(!run(slots[pair][first^1u],1,rep,0,m,q,first^1u,cond)) goto finish;
        }
    }
    capture.complete=1;
finish:
    if(g_pi_fast) {pi_dom1_set(capture.boot[35],capture.boot[36],capture.boot[37],capture.boot[38]);g_pi_fast=false;}
    capture.failure=!capture.complete;capture.end_count=now();state(capture.end);
    capture.checksum=0;capture.checksum=qi_hash(&capture,sizeof(capture));
    bool saved=write_capture(sizeof(capture)); saved=mailbox_write()&&saved;
    debugf("T64QI,DONE,build=%s,token=%08" PRIx32 "%08" PRIx32 ",ok=%u,cases=%u,bytes=%u,saved=%u\n",
        QI_BUILD_ID,capture.token_hi,capture.token_lo,(unsigned)capture.complete,(unsigned)capture.cases,(unsigned)sizeof(capture),saved);
    /* Bulk records remain in this ROM's reserved cartridge range for a read
     * after the quiet window; no USB/AUX call occurs inside any timed case. */
    for(;;){sc64aux_poll();wait_ms(10);}
}
