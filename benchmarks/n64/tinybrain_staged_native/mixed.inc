/* The linked schedule supplies only the 16-band template. The live decoder
 * owns routing, actual lookup, batch membership, grants and outputs. */
#include "v8_live_bind.h"
#include "linked.inc"
static const struct v8_staged_extent packed_span={0,16136448,480042};
enum { PACKED_SIZE=245781504, PACKET=28672 };
static struct v8_staged_file packed;
typedef struct {
    unsigned calls,batches,projects,drains,reads;
    uint64_t wb;
} activity;
static activity current,snap[4];

extern enum v8x_result __real_v8x_execute(const struct v8x_plan *,const struct v8x_live *,
    const struct v8x_grant *,const struct v8x_callbacks *,void *);
enum v8x_result __wrap_v8x_execute(const struct v8x_plan *p,const struct v8x_live *live,
    const struct v8x_grant *grant,const struct v8x_callbacks *cb,void *ctx)
{
    enum v8x_result rc=__real_v8x_execute(p,live,grant,cb,ctx);
    if (rc==V8X_OK) {
        ++current.calls;
        current.batches+=p->count;
    }
    return rc;
}
#include "../tinybrain_packed_kernels/packed_kernels.h"
extern bool __real_tb_pk_project(struct tb_pk_sp *,const struct tb_pk_input *,const void *,size_t,unsigned,float *);
bool __wrap_tb_pk_project(struct tb_pk_sp *sp,const struct tb_pk_input *input,
                          const void *data,size_t bytes,unsigned rows,float *out)
{
    if (input->format!=TB_PK_Q4 || rows!=64 || bytes!=28416 ||
        !__real_tb_pk_project(sp,input,data,bytes,rows,out)) return false;
    ++current.projects;
    return true;
}
extern bool __real_tb_pk_drain(struct tb_pk_sp *);
bool __wrap_tb_pk_drain(struct tb_pk_sp *sp)
{
    if (!__real_tb_pk_drain(sp)) return false;
    ++current.drains;
    return true;
}
static int read_packet(uint32_t offset,void *dst,size_t n)
{
    if (n!=PACKET || (offset&511) || ((uintptr_t)dst&15) ||
        v8_staged_read_packed_at(offset,dst,n)) return -1;
    /* The bounced CPU copy must be visible to SP before publishing. */
    uint32_t t=v8c_clock();
    data_cache_hit_writeback(dst,n);
    MEMORY_BARRIER();
    current.wb+=v8c_clock()-t;
    ++current.reads;
    return 0;
}
static int configure_mixed(void)
{
    struct v8x_template order;
    if (v8x_extract_template(&linked,&order)!=V8X_OK) return -1;
    for (unsigned i=0;i<16;i++)
        if (order.band[i]!=i/2+8*(i%2)) return -1;
    return tb_packed_gate_configure(read_packet,0,PACKED_SIZE) ||
           tb_packed_executor_configure(order.band,NULL);
}
static void report_mixed(unsigned i)
{
    const activity *l=snap+i,*r=l+1;
    debugf("TBMG,MIX,i=%u,exec=%u,batches=%u,packets=%u,projects=%u,drains=%u,wb=%llu\n",
        i,r->calls-l->calls,r->batches-l->batches,r->reads-l->reads,r->projects-l->projects,
        r->drains-l->drains,(unsigned long long)(r->wb-l->wb));
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
