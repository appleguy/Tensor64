/* Roles in wire order: Q K O gate up down-Q4. All production work
 * remains in the ordinary operator. Verification runs after the last step. */
extern bool tb_pk_project_q4_strip(struct tb_pk_sp *,const struct tb_pk_input *,
                                   const void *,size_t,unsigned,float *);
extern bool __real_tb_pk_drain(struct tb_pk_sp *);
extern unsigned qs_sample,qs_fold,qs_tiles;
unsigned qs_role;
static const volatile unsigned qs_mode=QS_MODE;
static struct qs_cost { uint64_t ticks; unsigned calls,first,fold,tiles; } qs_cost[5][6];
static _Alignas(64) struct qs_case {
    struct tb_pk_input input;
    _Alignas(64) uint8_t packet[28416];
    float expected[64];
} qs_cases[6];
static unsigned qs_kept, qs_checked, qs_diff, qs_check_ticks;

static bool qs_call(struct tb_pk_sp *sp,const struct tb_pk_input *input,
                    const void *data,size_t bytes,unsigned rows,float *out)
{
    if (input->format!=TB_PK_Q4)
        return __real_tb_pk_project(sp,input,data,bytes,rows,out);
    unsigned role=qs_role,mode=qs_mode;
    if (role>5 || mode>1 || rows!=64 || rh.phase<1 || rh.phase>4 ||
        owner!=(role<3 ? 3u : role==5 ? 7u : 5u) ||
        input->cols!=(role==5 ? 512u : 768u) || bytes!=(role==5 ? 18944u : 28416u))
        v8c_retain(&controller,234);
    struct qs_cost *c=&qs_cost[rh.phase][role];
    qs_sample=!c->calls;
    if (qs_sample) qs_fold=qs_tiles=0;
    uint32_t t=v8c_clock();
    bool ok=mode ? tb_pk_project_q4_strip(sp,input,data,bytes,rows,out) :
                   __real_tb_pk_project(sp,input,data,bytes,rows,out);
    unsigned elapsed=v8c_clock()-t;
    if (!ok || !MR_SP_JOINED) v8c_retain(&controller,235);
    if (qs_sample) {
        c->first=elapsed;
        c->fold=qs_fold;
        c->tiles=qs_tiles;
        qs_sample=0;
    }
    c->ticks+=elapsed;
    ++c->calls;
    if (!(qs_kept & (1u<<role))) {
        struct qs_case *sample=qs_cases+role;
        memcpy(&sample->input,input,sizeof *input);
        memcpy(sample->packet,data,bytes);
        memcpy(sample->expected,out,sizeof sample->expected);
        qs_kept|=1u<<role;
    }
    return true;
}

static bool qs_check(void)
{
    uint32_t t=v8c_clock();
    struct tb_pk_sp sp={0};
    _Alignas(16) float check[64];
    if (!MR_SP_JOINED || v8c_pages_live() || v8c_ahead_pending() || v8c_hp_pending() ||
        qs_kept!=63u || qs_sample) v8c_retain(&controller,236);
    for (unsigned r=0;r<6;r++) {
        struct qs_case *s=qs_cases+r;
        unsigned n=r==5 ? 18944u : 28416u;
        data_cache_hit_writeback(s->packet,n);
        bool ok=qs_mode ? __real_tb_pk_project(&sp,&s->input,s->packet,n,64,check) :
                          tb_pk_project_q4_strip(&sp,&s->input,s->packet,n,64,check);
        if (!ok || !__real_tb_pk_drain(&sp) || !MR_SP_JOINED) v8c_retain(&controller,237);
        for (unsigned i=0;i<64;i++) {
            qs_diff+=memcmp(&check[i],&s->expected[i],sizeof(float))!=0;
            ++qs_checked;
        }
    }
    qs_check_ticks=v8c_clock()-t;
    return !qs_diff;
}

static void qs_report(unsigned end)
{
    for (unsigned i=1;i<end;i++) for (unsigned r=0;r<6;r++) {
        const struct qs_cost *c=&qs_cost[i][r];
        debugf(TAG ",QSTRIP,i=%u,r=%u,calls=%u,ticks=%llu,first=%u,fold=%u,tiles=%u\n",
               i,r,c->calls,(unsigned long long)c->ticks,c->first,c->fold,c->tiles);
    }
    debugf(TAG ",QCHECK,strip=%u,mask=%u,words=%u,diff=%u,ticks=%u\n",
           qs_mode,qs_kept,qs_checked,qs_diff,qs_check_ticks);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79 */
