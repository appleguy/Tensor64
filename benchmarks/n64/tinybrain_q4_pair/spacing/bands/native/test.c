/* Appended to the pinned native core by verify.py. */
#include <inttypes.h>
#include <stdlib.h>

#ifndef TB_QKO_TYPE
#define TB_QKO_TYPE(n) BODY_TYPE
#endif

enum { Q_AT=0x100000+224, K_AT=0x200000+224, V_AT=0x300000+224,
       O_AT=0x400000+224, NORM_AT=0x500000 };
static unsigned whole_calls, calls, plans, fail_call;
static uint32_t trace;
static struct event {
    unsigned kind, offset, target, bytes;
} events[64];
static unsigned event_count;
static float expected[23][D];

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"check line %d\n",__LINE__); abort(); } } while (0)

void test_whole(int n, int base, int rows)
{
    CHECK(n>=2 && n<=23 && base>=0 && rows>0 && rows<=241);
    ++whole_calls;
}

static uint32_t test_mix(uint32_t h, uint32_t v) { return (h^v)*16777619u; }

static void record(unsigned event, uint32_t offset, void *dst, size_t len)
{
    uintptr_t target=(uintptr_t)dst, begin=(uintptr_t)buffer;
    CHECK(target>=begin && target<=begin+sizeof buffer && len<=begin+sizeof buffer-target);
    CHECK(event_count < sizeof events/sizeof events[0]);
    events[event_count++]=(struct event){event,offset,target-begin,len};
    trace=test_mix(test_mix(test_mix(test_mix(trace,event),offset),target-begin),len);
}

static void report_events(void)
{
    printf("events");
    for (unsigned i=0;i<event_count;++i) {
        const struct event *e=&events[i];
        printf(" %u:%x:%x:%x",e->kind,e->offset,e->target,e->bytes);
    }
    puts("");
}

static uint8_t synthetic(uint32_t offset)
{
    static const uint16_t scales[]={0x1800,0x9800,0,0x0001,0x8001,0x3555,0x9000};
    unsigned tag=offset>>20, pos=offset&0xfffff;
    if (tag==5) return (uint8_t)(0x3f800000u >> (8*(pos%4)));
    uint32_t at=pos-224;
    unsigned cell=tag==3 ? 34 : 144;
    unsigned i=at%cell;
    if (i<(tag==3 ? 2u : 4u)) {
        uint16_t s=scales[(at/cell + i/2 + tag)%7];
        return (uint8_t)(s>>(8*(i%2)));
    }
    uint32_t v=offset*0x9e3779b9u;
    return (uint8_t)((v^(v>>11))>>24);
}

static int synth_read(uint32_t offset, void *dst, size_t n)
{
    record(1,offset,dst,n);
    if (++calls==fail_call) return -1;
    uint8_t *p=dst;
    for (size_t i=0; i<n; ++i) p[i]=synthetic(offset+(uint32_t)i);
    return 0;
}

#ifdef TB_PROJECT_DUAL
int tb_project_dual(tb_reader source, uint32_t at, void *dst, size_t len,
                    uint32_t next, void *next_dst, size_t next_len)
{
    CHECK(source==synth_read);
    ++plans;
    record(2,at,dst,len);
    record(3,next,next_dst,next_len);
    return 0;
}
#endif

#ifdef TB_PROJECT_AHEAD
int tb_project_ahead(tb_reader source, uint32_t at, void *dst, size_t len)
{
    CHECK(source==synth_read);
    ++plans;
    record(4,at,dst,len);
    return 0;
}
#endif

static void reset_fixture(void)
{
    reader=synth_read;
    calls=plans=fail_call=whole_calls=event_count=0;
    trace=2166136261u;
    error=NULL;
    position=0;
    memset(tile,0,sizeof tile);
    for (int t=0;t<23;++t)
        for (int j=0;j<D;++j) {
            unsigned u=(unsigned)(t*317+j*173+t*j*7);
            tile[t].x[j]=tile[t].residual[j]=((int)(u%2047)-1023)*0x1p-12f;
        }
}

static void expect_whole(unsigned n)
{
    CHECK(whole_calls==(TEST_OPT ? n : 0));
}

static void direct(int count, int packed)
{
    struct matvec jobs[23];
    static tb_v8_input quant;
    reset_fixture();
    for (int t=0;t<count;++t)
        jobs[t]=(struct matvec){.in=tile[t].x,.out=tile[t].attn.q};
    if (packed) {
        tb_v8_prepare(jobs[0].in,D,&quant);
        jobs[0].packed=&quant;
    }
    CHECK(!project_as(Q_AT,D,D,jobs,count,BODY_TYPE));
    unsigned total_calls=calls, total_plans=plans;
    uint32_t original_trace=trace;
    expect_whole(0);
    for (int t=0;t<count;++t)
        for (int r=0;r<D;++r) expected[t][r]=jobs[t].out[r];
    reset_fixture();
    CHECK(!project_as(Q_AT,D,D,jobs,count,TB_QKO_TYPE(count)));
    expect_whole(count>1 && !packed ? 4 : 0);
    CHECK(calls==4 && calls==total_calls && plans==total_plans && trace==original_trace);
    for (int t=0;t<count;++t)
        CHECK(!memcmp(jobs[t].out,expected[t],sizeof expected[t]));
    printf("direct n=%d packed=%d reads=%u plans=%u trace=%08"PRIx32"\n",
           count,packed,calls,plans,trace);
    report_events();
}

static void attention(int count, int first)
{
    reset_fixture();
    layers[0]=(struct layer){.q=Q_AT,.k=K_AT,.v=V_AT,.o=O_AT,.attn_norm=NORM_AT};
    for (int i=0;i<DIM/2;++i) frequency[i]=(i+1)*0x1p-7f;
    CHECK(!attention_rows(0,count,first));
    expect_whole((count>1 ? 2 : 0)+(count-first>1 ? 8 : 0));
    uint32_t h=2166136261u;
    for (int t=0;t<count;++t) {
        for (int j=0;j<D;++j) {
            h=test_mix(h,bits_of(tile[t].residual[j]));
            h=test_mix(h,bits_of(tile[t].attn.q[j]));
        }
        for (int j=0;j<KV;++j)
            h=test_mix(test_mix(h,bits_of(tile[t].attn.k[j])),bits_of(tile[t].attn.v[j]));
        for (int k=0;k<KV_HEADS;++k)
            for (int j=0;j<DIM;++j)
                h=test_mix(test_mix(h,keys[0][k][t][j]),values[0][k][t][j]);
    }
    printf("attention n=%d first=%d reads=%u plans=%u trace=%08"PRIx32" state=%08"PRIx32"\n",
           count,first,calls,plans,trace,h);
    report_events();
}

int main(void)
{
    static const int counts[]={1,2,3,4,5,23};
    for (unsigned i=0;i<sizeof counts/sizeof counts[0];++i) {
        int n=counts[i];
        direct(n,0);
        attention(n,0);
        attention(n,n-1);
    }
    direct(3,1);
    attention(23,23);
    reset_fixture();
    fail_call=2;
    struct matvec jobs[2]={{.in=tile[0].x,.out=tile[0].attn.q},{.in=tile[1].x,.out=tile[1].attn.q}};
    CHECK(project_as(Q_AT,D,D,jobs,2,TB_QKO_TYPE(2))==-1 && calls==2 && error);
    expect_whole(1);
    printf("failed reads=%u plans=%u trace=%08"PRIx32"\n",calls,plans,trace);
    report_events();
    puts("Q4NATIVE,END,ok=1");
    return 0;
}
