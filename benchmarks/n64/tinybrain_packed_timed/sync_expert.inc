/* Gate helper and down loop share one guarded landing and one SP owner.
 * Neither arm anticipates another selection. Validate every down row
 * against its own activation after the paid interval. */
static float source_vector[768], cpu_output[768];
#if TRIM_CASE
static float padded_output[2][768],padded_activation[2][512];
#endif
static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        const uint8_t *packet=produce(i);
        if (!i) memcpy(source_vector,inputs,sizeof source_vector);
        if (i<16) {
            reference(descriptor(i));
            memcpy(ref+64*i,expected,256);
        }
        band_time b={0};
        start=tbpt_count();
        transfer_sync(i,padded_at(i),&b);
        if ((*PI_STATUS&7u) || memcmp(landing.data,packet,valid_at(i))) finish_guest(1);
        for (unsigned j=valid_at(i);j<padded_at(i);++j)
            if (landing.data[j]) finish_guest(1);
    }
}
static void trial(unsigned k)
{
    bool rsp=rsp_arm(k);
    compact=short_arm(k);
    index_now=0;
    memset(&landing,0xa5,sizeof landing);
    memset(&output,0xa5,sizeof output);
    unsigned resets=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    float *gate=output.y, *up=gate+512, *y=up+512;
    start=tbpt_count();
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,source_vector,768)) finish_guest(1);
    runs[k].ready=tbpt_count()-start;
    if (v8_gate_up_sync(read_at_sync,0,IMAGE_BYTES,0,0,&prepared,gate,up,
                        512,landing.data,CAP,&sp,768)) finish_guest(1);
    runs[k].gate_end=tbpt_count()-start;
    if (sp.loaded || sp.failed || index_now!=16) finish_guest(1);
    runs[k].act=tbpt_count()-start;
    if (rsp) {
        if (tb_pk_swiglu(&sp,gate,up)!=TB_PK_SW_OK) finish_guest(1);
    } else activate(gate,up);
    runs[k].activated=tbpt_count()-start;
    runs[k].mid=sp.loaded;
    if (!tb_pk_prepare(&prepared,TB_PK_Q6_HALF,up,512)) finish_guest(1);
    runs[k].down=tbpt_count()-start;
    for (unsigned i=0;i<12;++i) {
        struct v8_band item;
        const void *payload;
        if (v8_lookup(0,V8_DOWN,0,i*64,&item) || item.format!=V8_Q6_HALF || item.cols!=512 ||
            v8_read_band(read_at_sync,0,IMAGE_BYTES,&item,landing.data,CAP,&payload) ||
            !project_clocked(&sp,&prepared,payload,item.valid_bytes,item.rows,y+i*64))
            finish_guest(1);
    }
    if (!drain_clocked(&sp)) finish_guest(1);
    runs[k].end=tbpt_count()-start;
#if SELECT_CASE
    /* Discard every cached payload line before independent verification.
     * No bytes outside the 28,416-byte active span belong to this lease. */
    data_cache_hit_invalidate(landing.data,28416);
    MEMORY_BARRIER();
#endif
    if (index_now!=N || sp.loaded || sp.failed || resets!=sc64aux_pi_reset_count() ||
        runs[k].mid!=(rsp?6:0) || timing_tuple()!=boot_tuple || (*PI_STATUS&7u)) finish_guest(1);
    if (memcmp(gate,ref,512*sizeof(float))) finish_guest(1);
    for (unsigned j=0;j<512;++j) {
        if (!isfinite(up[j])) finish_guest(1);
        runs[k].actword=runs[k].actword*33u+bits(up[j]);
    }
    for (unsigned i=16;i<N;++i) {
        produce(i);
        memcpy(inputs,up,512*sizeof(float));
        reference(descriptor(i));
        if (memcmp(expected,output.y+64*i,256)) finish_guest(1);
    }
    if (!k) memcpy(cpu_output,y,sizeof cpu_output);
#if TRIM_CASE
    /* The first occurrence of each activation path uses padded reads. */
    if (k==0 || k==2) {
        memcpy(padded_output[rsp],y,sizeof cpu_output);
        memcpy(padded_activation[rsp],up,sizeof padded_activation[0]);
    } else if (memcmp(padded_output[rsp],y,sizeof cpu_output) ||
               memcmp(padded_activation[rsp],up,sizeof padded_activation[0])) finish_guest(1);
#endif
    for (unsigned j=0;j<768;++j) {
        if (!isfinite(y[j])) finish_guest(1);
        runs[k].witness=runs[k].witness*33u+bits(y[j]);
        runs[k].diff+=bits(y[j])!=bits(cpu_output[j]);
        unsigned gap=bits(fabsf(y[j]-cpu_output[j]));
        if (gap>runs[k].peak) runs[k].peak=gap;
    }
    if (!rsp && runs[k].diff) finish_guest(1);
    for (unsigned j=0;j<4;++j)
        if (output.lo[j]!=0xa5a5a5a5u || output.hi[j]!=0xa5a5a5a5u) finish_guest(1);
    for (unsigned j=0;j<16;++j)
        if (landing.lo[j]!=0xa5a5a5a5u || landing.hi[j]!=0xa5a5a5a5u) finish_guest(1);
    if (memcmp(landing.data,produce(N-1),valid_at(N-1))) finish_guest(1);
    ++used;
}
