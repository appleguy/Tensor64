/* Host-only dependency and row-ownership checks for W7's exact helper code. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "w7_pipe.h"
#include "w7_chain.h"

/* Schedule tests track range ownership; host_pipe_check covers kernel arithmetic against the real CPU kernel. */
bool t64_gemv_i4_q6(const t64_mat*m,const t64_quant*q,int32_t*out){(void)q;memset(out,0,m->rows*sizeof(*out));return true;}

typedef struct { char e[256][16]; unsigned n; } trace;
static void event(trace *t, const char *fmt, unsigned a) {
    assert(t->n < 256);
    snprintf(t->e[t->n++], sizeof(t->e[0]), fmt, a);
}
typedef struct { trace t; unsigned keys, vals, key_done, softmax_done, issued_vals; } attn;
static bool key_issue(void *p, unsigned h) { attn *a=p; assert(h==a->keys++); event(&a->t,"K%u",h); return true; }
static bool key_wait(void *p, unsigned h) { attn *a=p; assert(h<a->keys); a->key_done |= 1u<<h; event(&a->t,"k%u",h); return true; }
static bool softmax(void *p, unsigned h) { attn *a=p; assert(a->key_done&(1u<<h)); a->softmax_done|=1u<<h; event(&a->t,"S%u",h); return true; }
static bool val_issue(void *p, unsigned h) { attn *a=p; assert(a->softmax_done&(1u<<h)); assert(h<a->keys); a->issued_vals|=1u<<h; a->vals++; event(&a->t,"V%u",h); return true; }
static bool val_wait(void *p, unsigned h) { attn *a=p; assert(a->issued_vals&(1u<<h)); event(&a->t,"v%u",h); return true; }
static void test_p1(void) {
    attn a={0}; w7_attn_ops o={&a,key_issue,key_wait,softmax,val_issue,val_wait};
    assert(w7_attn_pipeline(&o)); assert(a.keys==E_NH&&a.vals==E_NH);
    const char *issue_order[]={"K0","K1","V0","K2","V1","K3","V2","K4","V3","K5","V4","K6","V5","K7","V6","V7"};
    unsigned n=0;
    for(unsigned i=0;i<a.t.n;i++) if(a.t.e[i][0]=='K'||a.t.e[i][0]=='V') {
        assert(n<sizeof(issue_order)/sizeof(issue_order[0])); assert(!strcmp(a.t.e[i],issue_order[n++]));
    }
    assert(n==sizeof(issue_order)/sizeof(issue_order[0]));
    for(unsigned h=0;h<E_NH;h++) {
        unsigned ki=999,si=999,vi=999;
        char k[8],s[8],v[8]; snprintf(k,sizeof k,"k%u",h); snprintf(s,sizeof s,"S%u",h); snprintf(v,sizeof v,"V%u",h);
        for(unsigned i=0;i<a.t.n;i++){if(!strcmp(a.t.e[i],k))ki=i;if(!strcmp(a.t.e[i],s))si=i;if(!strcmp(a.t.e[i],v))vi=i;}
        assert(ki<si&&si<vi);
    }
}

typedef struct { unsigned issued, waited, finished, done_mask; } ffn;
static bool f_issue(void *p,unsigned c,bool up){ffn*f=p;assert(c==f->issued/2);assert(up==(f->issued%2));f->issued++;return true;}
static bool f_wait(void *p,unsigned c){ffn*f=p;assert(c==f->waited&&f->issued>=2*(c+1));f->waited++;f->done_mask|=1u<<c;return true;}
static bool f_finish(void *p,unsigned c){ffn*f=p;assert(c==f->finished&&(f->done_mask&(1u<<c)));f->finished++;return true;}
static void test_p2(void){ffn f={0};w7_ffn_ops o={&f,f_issue,f_wait,f_finish};assert(w7_ffn_pipeline(&o));assert(f.issued==8&&f.waited==4&&f.finished==4);}

typedef struct { const uint8_t *codes; unsigned rows, cols, cpu_begin, cpu_count; unsigned seen[1024]; unsigned rsp_calls,cpu_calls; } row_check;
static bool mark_rsp(void *p,const e_mat*m,const e_quant*q,unsigned rows){(void)q;row_check*r=p;assert(m->cols==r->cols&&rows<=r->rows);unsigned off=(unsigned)(m->codes-r->codes)/(r->cols/2);assert(off+rows<=r->rows);for(unsigned i=off;i<off+rows;i++)r->seen[i]++;r->rsp_calls++;return true;}
static void mark_cpu(void *p,bool begin){row_check*r=p;if(begin){for(unsigned i=r->cpu_begin;i<r->cpu_begin+r->cpu_count;i++)r->seen[i]++;}else r->cpu_calls++;}
static bool rsp_done(void*p,unsigned rows,int32_t*out){(void)p;(void)rows;(void)out;return true;}
static void check_split(unsigned rows,unsigned cols,unsigned cpu){
    size_t cn=(size_t)rows*cols/2, sn=(size_t)rows*cols/256;uint8_t*codes=calloc(cn,1),*scales=calloc(sn,1);assert(codes&&scales);
    e_mat m={rows,cols,codes,scales,0};row_check r={.codes=codes,.rows=rows,.cols=cols,.cpu_begin=rows-cpu,.cpu_count=cpu};w7_split_ops o={&r,NULL,mark_rsp,mark_cpu,rsp_done};
    int32_t out[1024]={0};e_quant q={0};
    if(cpu) { o.cpu_rows=NULL; assert(w7_split_gemv_rows(&o,&m,&q,out,cpu)); }
    else assert(w7_full_split_gemv(&o,&m,&q,out));
    for(unsigned i=0;i<rows;i++)assert(r.seen[i]==1);
    assert(r.rsp_calls==(cpu?1:2));assert(r.cpu_calls==(cpu?1:0));free(codes);free(scales);
}
static void test_p3_partitions(void){
    const unsigned rows[]={512,128,128,512,1024,1024,512};
    /* The scored plan: Q/O/down split only on recurrent passes 0 and 2; K/V always stay on RSP; gate/up split every pass. */
    unsigned cpu_rows[7]={0},macs=0;const unsigned cols[]={512,512,512,512,512,512,1024};
    /* Three decoder layers each run four recurrent loops. `pass / 3` is the shared loop index. */
    for(unsigned pass=0;pass<12;pass++)for(unsigned mat=0;mat<7;mat++){
        unsigned loop=pass/3;
        if((mat==1||mat==2)&&loop!=0)continue;
        bool split=(mat==4||mat==5)||((mat==0||mat==3||mat==6)&&(loop==0||loop==2));
        if(split){cpu_rows[mat]+=32;macs+=32*cols[mat];}
        check_split(rows[mat],mat==6?1024:512,split?32:0);
    }
    const unsigned scored[]={192,0,0,192,384,384,192};assert(!memcmp(cpu_rows,scored,sizeof scored));assert(macs==786432);
    /* Extra CPU-bound control: each body matrix assigns its last 32 rows to CPU on every pass. */
    unsigned uniform_macs=0;for(unsigned pass=0;pass<12;pass++)for(unsigned mat=0;mat<7;mat++){
        unsigned loop=pass/3;
        bool called=(mat!=1&&mat!=2)||loop==0;if(!called)continue;uniform_macs+=32*cols[mat];
        check_split(rows[mat],mat==6?1024:512,32);
    }assert(uniform_macs==1277952);
}

typedef struct { bool busy; unsigned starts,done,generation,issue_generation; int *slot_holder; unsigned *slot_left; } fake_pi;
static bool dma_start(void*p,uint64_t k){fake_pi*f=p;if(f->busy)return false;assert(k==f->starts);if(f->slot_holder){unsigned s=(unsigned)(k%RING_SLOTS);assert(f->slot_holder[s]==-1||f->slot_left[s]==0);f->slot_holder[s]=(int)k;f->slot_left[s]=2;}f->busy=true;f->issue_generation=f->generation;f->starts++;return true;}
static bool dma_busy(void*p){fake_pi*f=p;return f->busy||f->generation!=f->issue_generation;}
static bool dma_busy_v1(void*p){return ((fake_pi*)p)->busy;}
static void dma_done(void*p,uint64_t k){fake_pi*f=p;assert(!f->busy&&k==f->done);f->done++;}
static unsigned rng_state=0x98a6f31u;
static unsigned rnd(unsigned n){rng_state^=rng_state<<13;rng_state^=rng_state>>17;rng_state^=rng_state<<5;return rng_state%n;}
static void progress(fake_pi*f,w7_chain*c,const w7_chain_hw*h,bool allow_irq){
    if(f->busy&&rnd(4)==0){f->busy=false;if(allow_irq&&rnd(2)==0)w7_chain_isr(c,h);}
    if(rnd(3)==0)w7_chain_poll(c,h);
}
static void test_p5_random_interrupts(void){
    enum{STEPS=128,GROUPS=3,LAYERS=2,LOOPS=2};w7_chain c;fake_pi f={0};w7_chain_hw h={&f,dma_start,dma_busy,dma_done};
    uint32_t loads=STEPS*GROUPS*LAYERS;w7_chain_init(&c,loads);int slot_holder[RING_SLOTS]={-1,-1,-1};unsigned slot_left[RING_SLOTS]={0};
    f.slot_holder=slot_holder;f.slot_left=slot_left;
    w7_chain_poll(&c,&h);
    for(unsigned step=0;step<STEPS;step++)for(unsigned g=0;g<GROUPS;g++)for(unsigned loop=0;loop<LOOPS;loop++)for(unsigned l=0;l<LAYERS;l++){
        progress(&f,&c,&h,true);
        /* The ROM masks interrupts around this paired ring/chain transition. */
        ring_pass_start(&c.ring,step,g,loop,l);w7_chain_poll(&c,&h);
        progress(&f,&c,&h,true);
        uint64_t k=ring_load_id(step,g,l);progress(&f,&c,&h,true);unsigned guard=0;
        while(c.finalized<=k){progress(&f,&c,&h,true);assert(++guard<100000);}
        unsigned sl=ring_slot(k);progress(&f,&c,&h,true);
        assert(slot_holder[sl]==(int)k);assert(slot_left[sl]);progress(&f,&c,&h,true);
        slot_left[sl]--;progress(&f,&c,&h,true);
        for(unsigned t=0;t<rnd(8);t++)progress(&f,&c,&h,true);
    }
    progress(&f,&c,&h,true);ring_token_end(&c.ring);w7_chain_poll(&c,&h);progress(&f,&c,&h,true);unsigned guard=0;
    while(c.finalized<loads||c.pending){progress(&f,&c,&h,true);assert(++guard<100000);}
    assert(c.next_load==loads&&f.starts==loads&&f.done==loads);assert(c.max_in_flight==1&&c.in_flight==0);
    assert(c.isr_issued>0&&c.poll_issued>0);
}

static void test_p5_pi_reset_is_not_completion(void){
    w7_chain c;fake_pi f={0};w7_chain_hw h={&f,dma_start,dma_busy,dma_done};
    w7_chain_init(&c,1);w7_chain_poll(&c,&h);assert(c.pending&&c.next_load==1);
    /* SC64 CART recovery resets PI after its bounded wait; model the lost DMA as idle plus a reset epoch change. */
    f.busy=false;f.generation++;
    assert(!w7_chain_isr(&c,&h));assert(c.finalized==0&&c.pending&&c.in_flight==1);
    /* The v1 DMA-bit-only callback sees idle here and violates the same invariant by finalizing partial data. */
    w7_chain legacy;fake_pi old={.generation=1,.issue_generation=0};
    w7_chain_hw old_hw={&old,dma_start,dma_busy_v1,dma_done};
    w7_chain_init(&legacy,1);legacy.pending=1;legacy.pending_k=0;legacy.in_flight=1;
    assert(w7_chain_isr(&legacy,&old_hw));
    assert(legacy.finalized==1); /* v1 violates the required no-partial-finalize assertion. */
}

static void test_p5_last_load_completion_is_not_stall(void){
    w7_chain c;fake_pi f={0};w7_chain_hw h={&f,dma_start,dma_busy,dma_done};
    w7_chain_init(&c,1);w7_chain_poll(&c,&h);assert(c.pending&&c.next_load==1&&!w7_chain_may_issue(&c));
    uint64_t k=0;assert(c.finalized<=k);           /* main: loop test passes, load 0 still in flight */
    f.busy=false;assert(!w7_chain_isr(&c,&h));      /* ISR completes the last load before main reads pending */
    assert(c.finalized==1&&!c.pending&&!w7_chain_may_issue(&c));
    assert(!w7_chain_stalled(&c,(uint32_t)k));     /* v2's pending/may_issue-only check reported p5_deadlock here */
    w7_chain s;w7_chain_init(&s,1);s.stopped=1;assert(w7_chain_stalled(&s,0)); /* a real stall still fails */
}

int main(void){test_p1();test_p2();test_p3_partitions();test_p5_random_interrupts();test_p5_pi_reset_is_not_completion();test_p5_last_load_completion_is_not_stall();puts("w7 schedule tests: PASS");return 0;}
