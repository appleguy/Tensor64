/* Host-only register and arithmetic boundary exercise for the emitted guest. */
static bool lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert,
                   unsigned row, struct v8a_band *out)
{
    (void)ctx;
    struct v8_band b;
    if (v8_lookup(layer,role==V8A_GATE ? V8_GATE : V8_UP,expert,row,&b)) return false;
    *out=(struct v8a_band){.sector=b.sector,.valid=b.valid_bytes,.padded=b.padded_bytes,
                          .format=b.format,.cols=b.cols,.rows=b.rows};
    return true;
}

static unsigned projected, released, drained, downs;
static bool read_band(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op,
                      const void **payload)
{
    (void)ctx; (void)batch;
    owner=5;
    trace_gate=op->role==V8A_GATE && !op->row_start;
    expected_lba=V8C_PACKED_FIRST+op->image_offset/512;
    int rc=v8_image_c_read_sectors(&controller,expected_lba,op->backing_bytes/512,decoder);
    owner=0;
    *payload=decoder;
    return !rc;
}

static bool project(void *ctx, const struct v8x_batch *batch, const struct v8x_op *op,
                    unsigned i, const void *payload)
{
    (void)ctx; (void)op;
    assert(i<batch->count && payload==decoder && staged==0 && !clean && tuple==V8C_BOOT);
    assert(decoder[127]==pattern((expected_lba-V8C_FIRST)*512+127));
    ++projected;
    return true;
}

static bool release(void *ctx, const struct v8x_op *op)
{ (void)ctx; (void)op; ++released; return true; }

static bool drain(void *ctx, const struct v8x_batch *batch)
{ (void)ctx; (void)batch; ++drained; return true; }

static bool down(void *ctx, const struct v8x_batch *batch)
{
    unsigned layer=*(unsigned *)ctx;
    owner=7;
    trace_gate=false;
    for (unsigned row=0;row<12;row++) {
        struct v8_band b;
        assert(!v8_lookup(layer,V8_DOWN,batch->expert,row*64,&b));
        expected_lba=V8C_PACKED_FIRST+b.sector;
        if (v8_image_c_read_sectors(&controller,expected_lba,b.padded_bytes/512,decoder))
            return false;
        assert(decoder[127]==pattern((expected_lba-V8C_FIRST)*512+127));
    }
    owner=0;
    ++downs;
    return true;
}

static void wave(unsigned phase, unsigned layer)
{
    struct v8a_route routes[23];
    uint32_t positions[23];
    unsigned count=trace_count[phase-1][layer];
    for (unsigned i=0;i<count;i++) {
        routes[i].layer=layer;
        positions[i]=i+1;
        for (unsigned r=0;r<4;r++) routes[i].expert[r]=trace_route[phase-1][layer][i][r];
    }
    const struct v8x_live live={routes,positions,count,1};
    const struct v8a_ram ram={decoder,sizeof decoder,true};
    const struct v8x_grant grant={&ram,NULL,1,0,V8C_PACKED_COUNT*512,false};
    const struct v8x_callbacks cb={lookup,read_band,project,release,drain,down};
    static struct v8x_storage storage;
    struct v8x_template order;
    for (unsigned i=0;i<16;i++) order.band[i]=i/2+8*(i%2);
    struct v8x_plan plan;
    assert(v8x_bind_live(&plan,&storage,&order,&live,&grant,0,
                         (struct v8x_first_ids){1,1,1,1},&cb,&layer)==V8X_OK);
    unsigned p=projected, d=downs, x=released, j=consumed, dr=drained;
    assert(__wrap_v8x_execute(&plan,&live,&grant,&cb,&layer)==V8X_OK);
    assert(projected-p==count*4*16 && downs-d==plan.count && drained-dr==plan.count &&
           released-x==16*plan.count && consumed-j==28*plan.count);
#ifdef MULTI
    assert(mr_wave.active);
    for (unsigned i=0;i<mr_wave.count;i++) {
        unsigned prior=mr_wave.prior[i];
        if (prior!=mr_wave.next_id[i])
            assert(mr_ready[mr_wave.slot+i]==MR_EMPTY);
    }
    mr_finish_wave(); /* The production call is after the final weighted fold. */
#endif
}

int main(void)
{
    reset_mock(NORMAL);
    expect_direct=true;
    assert(!v8_image_c_begin(&controller));
    for (unsigned phase=1;phase<=4;phase++) {
        rh.phase=phase;
#ifdef MULTI
        mr_layers=0;
#else
        rx_layers=0;
#endif
        unsigned st=posted, pi=consumed, sd=sd_bytes, pb=pi_bytes;
        for (unsigned l=0;l<12;l++) wave(phase,l);
        const struct rx_counts *x=rx_count+phase;
        assert(posted-st==x->fills+x->bypass && consumed-pi==x->fills+x->bypass+x->hits);
        assert(sd_bytes-sd==x->fill_bytes+x->bypass_bytes &&
               pi_bytes-pb==x->fill_bytes+x->bypass_bytes+x->hit_bytes);
        printf("IO,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",phase,posted-st,sd_bytes-sd,consumed-pi,
               pi_bytes-pb,x->fills,x->fill_bytes,x->hits,x->hit_bytes);
    }
    assert(!v8_image_c_finish(&controller));
    assert(controller.quiesced && !lock && pi_irq && cart_irq);
#ifdef MULTI
    for (unsigned i=0;i<MR_COUNT;i++) assert(mr_ready[i]==MR_EMPTY);
    mr_report(4);
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    mr_layers=0;
    rh.phase=1;
    inject_pi=true;
    if (!setjmp(retained)) {
        wave(1,0);
        assert(false);
    }
    assert(lock && !controller.quiesced && mr_wave.active);
    for (unsigned i=0;i<MR_COUNT;i++) assert(mr_ready[i]==MR_EMPTY);
    puts("Retained a PI fault during the last band of a pending expert fill");
#endif
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
