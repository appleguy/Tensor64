enum { RAW_PC=0x200, RAW_TILES=24, V_HEAD_GROUPS=2 };
_Static_assert(sizeof(slot)==96 && offsetof(slot,words)==16 && sizeof(act4)==528 &&
               sizeof(tile4)==1184 && Q4_DMA==1152 && 3*ROW_TILES==RAW_TILES,
               "raw worker ABI");
_Static_assert(0x010+528<=0x230 && 0x230+528<=0x460 && 0x460+64<=0x4b0 &&
               0x4b0+64<=0x640 && 0x640+1152<=0xad0 && 0xad0+1152<=CONST_AT &&
               CONST_AT+16<=CONFIG_AT && CONFIG_AT+16<=DMEM_BYTES,"raw worker DMEM");

typedef struct {
    unsigned seg,head_groups,start,kick,work_lo,work_hi,join,done,reduce_end,status;
} async_row;

static async_row async_work[N_QK];
static unsigned ucode_lo,ucode_hi;
static unsigned rotated_q_bad;

static __attribute__((noinline,noclone)) void start_raw(run_state *r,unsigned band,async_row *d)
{
    require_ready(r,band);
    if (r->qk&(1u<<band))
        fail("raw_duplicate");
    const unsigned slot=slot_for(band,true);
    live_q4=(const tile4 *)cached(landing[slot]);
    returned=(__typeof__(returned))cached(RAW);
    actual=(float *)cached(QK_OUT)+band*ROWS;
    if (d)
        d->start=count();
    wait_sp(SP_STATUS_HALTED|DMA_FLAGS,SP_STATUS_HALTED);
    SP_DMEM[CONFIG_AT/4]=PhysicalAddr(live_q4);
    SP_DMEM[CONFIG_AT/4+1]=PhysicalAddr(acts4);
    SP_DMEM[CONFIG_AT/4+2]=PhysicalAddr(returned[0].words);
    *SP_PC=RAW_PC;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|
               SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_INTR;
    if (d)
        d->kick=count();
    memset(actual,0,ROWS*sizeof(float));
}

static __attribute__((noinline,noclone)) void finish_raw(run_state *r,unsigned band,async_row *d)
{
    if (d) {
        d->join=count();
        d->status=*SP_STATUS;
    }
    wait_sp(RSP_DONE|DMA_FLAGS,RSP_DONE);
    if (d)
        d->done=count();
    for (unsigned tile=0;tile<RAW_TILES;++tile) {
        invalidate(&dual4,tile);
        reduce(shapes[0],tile);
    }
    r->qk|=1u<<band;
    r->owner[slot_for(band,true)]=-1;
    if (d) {
        d->reduce_end=count();
        r->qwork[band]=(work_row){.lo=d->start,.hi=d->reduce_end};
    }
}

static __attribute__((noinline,noclone)) void concurrent_train(run_state *r)
{
    int pending=0; /* Q0 is fully prejoined. */
    for (unsigned b=V0;b<=V3;++b) {
        require_ready(r,b);
        const uint8_t *w=cached(landing[slot_for(b,true)]);
        work_row *v=r->diagnostic ? &r->vwork[b-V0] : NULL;
        for (unsigned seg=0;seg<6;++seg) {
            const unsigned index=(b-V0)*6+seg;
            const unsigned piece=train[index];
            const bool held=pending>=0;
            const bool conflict=held && slot_for(cuts[piece].band,true)==slot_for(pending,true);
            const unsigned head=conflict ? V_HEAD_GROUPS : 8;
            async_row *d=held && v ? &async_work[pending] : NULL;
            flight f;
            if (!conflict)
                f=open_piece(r,piece,true);
            if (held) {
                if (d) {
                    d->seg=index;
                    d->head_groups=head;
                }
                start_raw(r,pending,d);
            }
            const unsigned stripe=seg/3, group=(seg%3)*8;
            const uint8_t *weights=w+stripe*V_BYTES/2;
            float *out=vmap.out+stripe*STRIPE;
            const unsigned lo=v ? count() : 0;
            if (v && !seg)
                v->lo=lo;
            if (d)
                d->work_lo=lo;
            project_scheduled(weights,out,group,head);
            if (v) {
                const unsigned hi=count();
                v->work+=hi-lo;
                if (d)
                    d->work_hi=hi;
            }
            if (held)
                finish_raw(r,pending,d);
            if (conflict) {
                f=open_piece(r,piece,true);
                const unsigned tail_lo=v ? count() : 0;
                project_scheduled(weights,out,group+head,8-head);
                if (v)
                    v->work+=count()-tail_lo;
            }
            const bool ready=close_piece(r,f,false,0,0);
            pending=ready && f.part->band<N_QK ? (int)f.part->band : -1;
        }
        store_v(r,b);
    }
    if (pending>=0 || r->qk!=QK_MASK)
        fail("raw_pending");
}

static void report_async(unsigned id)
{
    for (unsigned b=0;b<N_QK;++b) {
        const async_row *d=&async_work[b];
        debugf("V6QC,ASYNC,id=%u,band=%u,seg=%u,head_groups=%u,start=%u,kick=%u,work_lo=%u,work_hi=%u,"
               "join=%u,done=%u,reduce_end=%u,status=0x%08x\n",
               id,b,d->seg,d->head_groups,d->start,d->kick,d->work_lo,d->work_hi,
               d->join,d->done,d->reduce_end,d->status);
    }
}
