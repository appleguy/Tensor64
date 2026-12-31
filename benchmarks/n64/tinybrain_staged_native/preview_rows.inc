/* Rows of n keys by their shipped weights (scores in pv->got), or by the top two bits of
 * those (the PV_LAST best in pv->top). PI brings one group of rows while the RSP works on the
 * one before and the CPU adds up the sums of the one before that. The PI registers are
 * written here: a row takes about 5 us, and the general path costs nearly as much again. */
extern uint32_t hp_rows_base(void);
static inline void pv_pull(void *ram,uint32_t from,uint32_t last)
{
    volatile uint32_t *pi=(volatile uint32_t *)0xa4600000u;
    while (pi[4]&3u) {}
    pi[0]=(uint32_t)(uintptr_t)ram;
    pi[1]=from;
    pi[3]=last;                                 /* errors stay in the status for hp_rows_wait() */
}
static inline void pv_push(struct pv_top *top,int32_t v,int32_t key)
{
    if (v<=top[0].value) return;
    unsigned at=0;
    for (unsigned c;(c=2*at+1)<PV_LAST;at=c) {
        if (c+1<PV_LAST && top[c+1].value<top[c].value) ++c;
        if (top[c].value>=v) break;
        top[at]=top[c];
    }
    top[at]=(struct pv_top){v,key};
}
static bool pv_exact(const int32_t *keys,unsigned n,bool brief)
{
    const float *alpha=projection_input->alpha;
    const unsigned chunks=n/PV_CHUNK,step=brief ? PV_SHORT : PV_ROW;
    const uint32_t cart=hp_rows_base()+(brief ? 384u : 0u);
    struct pv_top *const top=pv->top;
    if (brief) for (unsigned i=0;i<PV_LAST;++i) top[i]=(struct pv_top){INT32_MIN,0};
    for (unsigned i=0;i<n;++i) if ((0xffffu-(unsigned)(keys[i]&0xffff))>=PV_ROWS) return false;
#define PV_FROM(i) (cart+(0xffffu-(uint32_t)(key[i]&0xffff))*(PV_ROW-2u))   /* 630 bytes a row there, 632 in RDRAM */
    for (unsigned c=0;c<chunks+2;++c) {
        uint8_t *rows=pv->row[c&1][0],*before=pv->row[(c-1)&1][0];
        const struct pv_sum *sum=pv->sum[c&1];
        const int32_t *key=keys+c*PV_CHUNK,*old=key-2*PV_CHUNK;
        if (c<chunks) pv_pull(rows,PV_FROM(0),step-1u);         /* the bus works while the RSP starts */
        if (!c && !(brief ? tb_pv_short_begin : tb_pv_rows_begin)(&packed_sp,projection_input)) return false;
        if (c && c<=chunks &&
            !(brief ? tb_pv_short : tb_pv_rows)(&packed_sp,before,pv->sum[(c-1)&1],PV_CHUNK)) return false;
        for (unsigned i=0;i<PV_CHUNK;++i) {
            if (c<chunks && i+1<PV_CHUNK) pv_pull(rows+(i+1)*step,PV_FROM(i+1),step-1u);
            if (c<2) continue;
            union { float value; int32_t bits; } s={0.0f};
            for (unsigned slab=0;slab<3;++slab)
                s.value+=(float)sum[i].part[slab]*(alpha[slab]*(float)sum[i].factor[slab]);
            if (brief) pv_push(top,s.bits<0 ? (int32_t)(0x80000000u-(uint32_t)s.bits) : s.bits,old[i]);
            else pv->got[(c-2)*PV_CHUNK+i].value=s.value;
        }
        if (c<chunks) hp_rows_wait();
        if (c && c<=chunks && !tb_pv_wait(&packed_sp,pv->sum[(c-1)&1],sizeof pv->sum[0])) return false;
    }
#undef PV_FROM
    return true;
}

static int pv_choose(void)
{
    hp_rows_open(pv->row,sizeof pv->row);
    if (!pv_exact(pv->best.key,PV_KEEP,true)) return -1;
