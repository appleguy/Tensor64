/* Project calls are bound from the current core role. The linked driver owns
 * low-tag validity and upper selector reload, including retirement on faults. */
extern bool tb_pk_project_q4_strip(struct tb_pk_sp *,const struct tb_pk_input *,
                                   const void *,size_t,unsigned,float *);
unsigned jip_role=8u;
static const uint8_t jip_page[]={JIP_ROLES};
static struct jip_bin {
    unsigned load[9], reuse[9], drains, digest;
    uint64_t ticks[9];
} jip_bins[5];

void jip_event(unsigned page,unsigned op,unsigned ticks)
{
    if (!rh.phase || rh.phase>=5 || page>=9) return;
    struct jip_bin *b=jip_bins+rh.phase;
    b->digest=(b->digest*16777619u)^(page|op<<4|jip_role<<8);
    if (op==2) ++b->drains;
    else if (op==1) {
        ++b->load[page];
        b->ticks[page]+=ticks;
    } else ++b->reuse[page];
}

static bool jip_project(struct tb_pk_sp *sp,const struct tb_pk_input *input,
                        const void *packet,size_t bytes,unsigned rows,float *out)
{
    unsigned role=jip_role;
    if (role>=sizeof jip_page || !input || rows!=64)
        v8c_retain(&controller,234);
    unsigned page=jip_page[role];
    if ((page==4u ? input->format!=TB_PK_Q8_A12 :
         page==2u ? input->format!=TB_PK_Q6_HALF : input->format!=TB_PK_Q4) ||
        input->cols!=(role==5u || role==7u ? 512u : 768u) ||
        owner!=(role<3u || role==6u ? 3u : role==5u || role==7u ? 7u : 5u))
        v8c_retain(&controller,234);
    bool ok=page==8u ? tb_pk_project_q4_strip(sp,input,packet,bytes,rows,out) :
                       __real_tb_pk_project(sp,input,packet,bytes,rows,out);
    if (ok && (sp->loaded!=page || !MR_SP_JOINED))
        v8c_retain(&controller,234);
    jip_role=8u;
    return ok;
}

static void jip_report(unsigned end)
{
    for (unsigned i=1;i<end;i++) {
        const struct jip_bin *b=jip_bins+i;
        for (unsigned p=1;p<9;p++)
            if (b->load[p] || b->reuse[p])
                debugf(TAG ",IMEM,i=%u,id=%u,load=%u,reuse=%u,ticks=%llu\n",
                       i,p,b->load[p],b->reuse[p],(unsigned long long)b->ticks[p]);
        debugf(TAG ",IMEM_END,i=%u,drain=%u,hash=%08x\n",i,b->drains,b->digest);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1 */
