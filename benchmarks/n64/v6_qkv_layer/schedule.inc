typedef struct {
    unsigned qkv_end,rope,append,attention,attention_end,prep,prep_end,o;
    unsigned o_mask;
    work_row work[12];
} timeline;

typedef struct {
    unsigned piece;
    bool busy;
    flight active;
} output_pipe;

static __attribute__((noinline,noclone)) void next_output(run_state *r,output_pipe *pipe)
{
    if (pipe->busy || pipe->piece>=sizeof cuts/sizeof cuts[0])
        return;
    const unsigned b=cuts[pipe->piece].band;
    const signed char old=r->owner[(b-O0)%4];
    if (old<0 || (unsigned)old==b) {
        pipe->active=open_piece(r,pipe->piece++,true);
        pipe->busy=true;
    }
}

static __attribute__((noinline,noclone)) void output_progress(run_state *r,output_pipe *pipe,bool wait)
{
    if (pipe->busy) {
        const unsigned lo=r->diagnostic ? count() : 0;
        const unsigned status=*PI_STATUS;
        if (status&4u)
            fail("o_status");
        if (!(status&3u)) {
            close_piece(r,pipe->active,true,status,lo);
            pipe->busy=false;
        } else if (wait) {
            close_piece(r,pipe->active,false,0,0);
            pipe->busy=false;
        }
    }
    next_output(r,pipe);
}

static __attribute__((noinline,noclone)) void run_o(run_state *r,timeline *time,unsigned i)
{
    const unsigned b=O0+i;
    require_ready(r,b);
    live_q4=(const tile4 *)cached(landing[i%4]);
    returned=(__typeof__(returned))cached(RAW);
    actual=(float *)cached(QK_OUT)+i*ROWS;
    if (r->diagnostic)
        time->work[i].lo=count();
    memset(actual,0,ROWS*sizeof(float));
    sweep(shapes[0],&dual4);
    if (r->diagnostic)
        time->work[i].hi=count();
    time->o_mask|=1u<<i;
    r->owner[i%4]=-1;
}

static __attribute__((noinline,noclone)) void run_case(run_state *r,timeline *time)
{
    if (!profile_pi_idle())
        fail("case_pi");
    r->start=count();
    grouped_train(r);
    require_ready(r,O0);
    r->o=1;
    float *q=(float *)cached(QK_OUT);
    published=(output_view){q,q+12*ROWS,(const float *)cached(V_OUT),
                            (const tile4 *)cached(landing[0]),0};
    MEMORY_BARRIER();
    published.ready=1;
    MEMORY_BARRIER();
    time->qkv_end=count();
    if (r->n!=TRAIN_LENS || r->bytes!=BYTES || r->qk!=QK_MASK || r->v!=V_MASK)
        fail("qkv_endpoint");
    /* V1–V3 have finished their final CPU reads; O1 starts during RoPE. */
    for (unsigned i=1;i<4;++i)
        r->owner[i]=-1;
    output_pipe pipe={.piece=first[O0+1]};
    next_output(r,&pipe);
    time->rope=count();
    block_kv *kv=(block_kv *)cached(KV_LOW);
    rotate(q,D);
    float *keys=q+12*ROWS;
    rotate(keys,KV*WIDTH);
    time->append=count();
    append_rounded(keys,published.v,kv);
    output_progress(r,&pipe,false);
    time->attention=count();
    reader_t(q,kv,vmap.x,(float *)cached(SCORES));
    time->attention_end=count();
    output_progress(r,&pipe,false);
    time->prep=count();
    prepare_from(shapes[0],(const float (*)[K])vmap.x);
    data_cache_hit_writeback(acts4,sizeof acts4);
    time->prep_end=count();
    output_progress(r,&pipe,false);
    time->o=count();
    for (unsigned i=0;i<12;++i) {
        const unsigned b=O0+i;
        while (r->joined[b]!=complete(b)) {
            if (!pipe.busy)
                fail("o_blocked");
            output_progress(r,&pipe,true);
        }
        output_progress(r,&pipe,false);
        run_o(r,time,i);
        next_output(r,&pipe);
    }
    r->end=count();
    if (time->o_mask!=0xfff || pipe.busy || pipe.piece!=sizeof cuts/sizeof cuts[0] ||
        r->n!=LENS || r->bytes!=BYTES+O_BYTES ||
        r->weight_lines!=(r->full ? FULL_LINES : 0) || r->o_lines!=(r->full ? 11*Q_LINES : 2*Q_LINES))
        fail("layer_endpoint");
}
