/* Eight gate bands, eight up, twelve down, and the next selected gate.
 * Compress unused expert space. Keep each matrix's padded band pitch. */
static bool is_down(unsigned i) { return i>=16 && i<28; }
static unsigned bytes(unsigned i) { return is_down(i)?(DOWN_HALF?26880:18944):28416; }
static unsigned offset(unsigned i)
{
    if (i<8) return i*28672;
    if (i==28) return 8*28672;
    if (i<16) return (i+1)*28672;
    return 17*28672+(i-16)*(DOWN_HALF?27136:18944);
}
static enum tb_pk_format format_of(unsigned i)
{
    return is_down(i)&&DOWN_HALF?TB_PK_Q6_HALF:TB_PK_Q4;
}
static shape descriptor(unsigned i)
{
    return (shape){"expert",64,is_down(i)?2:3,1,is_down(i)&&DOWN_HALF};
}
static const uint8_t *produce(unsigned i)
{
    band=i;
    shape p=descriptor(i);
    make_fixture(p);
    repack(p);
    return trailers(p,format_of(i));
}

#ifndef TB_PK_N64_CHECK
int main(void)
{
    static unsigned char image[17*28672+12*(DOWN_HALF?27136:18944)];
    for (unsigned i=0;i<29;++i)
        memcpy(image+offset(i),produce(i),bytes(i));
    return fwrite(image,1,sizeof image,stdout)!=sizeof image || fflush(stdout)!=0;
}
/* GUEST */
#else
static unsigned source(unsigned i) { return 0x10081000u+offset(i); }
/* TIMERS */
typedef struct { unsigned begin,ready,act,done,down,witness; } phase;
static phase phases[TIMED_CASES];
static struct tb_pk_input down_input;
static float ref[N*64], gate_raw[768], gated[512], fused[512];
/* REPORT */

static void activate(float *gate,float *up)
{
    enum { HIDDEN=512 };
    /* SWIGLU */
}

/* Independent native-row integer reference, including a separate signed
 * peak for each slab of the actual SwiGLU result. No reference DMA is timed. */
static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        const uint8_t *packet=produce(i);
        if (!i) memcpy(gate_raw,inputs,sizeof gate_raw);
        if (i==16) {
            memcpy(gated,ref+512,sizeof gated);
            activate(ref,gated);
        }
        if (is_down(i)) memcpy(inputs,gated,sizeof gated);
        reference(descriptor(i));
        memcpy(ref+64*i,expected,64*sizeof(float));
        if (*PI_STATUS&7u) finish_guest(1);
        band_time audit={0};
        unsigned start=tbpt_count();
        post(i,&audit,start);
        join(&audit,start);
        if ((*PI_STATUS&7u) || memcmp(packet,slots[i&1].data,bytes(i))) finish_guest(1);
    }
}

static float gate_values[512];
static void trial(unsigned k)
{
    memset(slots,0xa5,sizeof slots);
    memset(outputs,0xa5,sizeof outputs);
    unsigned resets=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    band_time *t=runs[k].t;
    phase *a=&phases[k];
    const bool early=overlap_arm(k);
    if (!enter_window(k)) finish_guest(1);
    unsigned start=tbpt_count();
    windows[k].enter=start-origin;
    if (early) post(0,t,start);
    a->begin=tbpt_count()-start;
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,gate_raw,768)) finish_guest(1);
    a->ready=tbpt_count()-start;
    if (!early) post(0,t,start);
    for (unsigned i=0;i<N;++i) {
        join(&t[i],start);
        if (early && i+1<N) post(i+1,&t[i+1],start);
        t[i].enter=tbpt_count()-start;
        bool ok=tb_pk_project(&sp,is_down(i)?&down_input:&prepared,
                              slots[i&1].data,bytes(i),64,outputs[i].out);
        t[i].leave=tbpt_count()-start;
        if (!ok || sp.failed ||
            (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
            finish_guest(1);
        t[i].release=tbpt_count()-start;
        if (i==15) {
            a->act=tbpt_count()-start;
            for (unsigned j=0;j<8;++j) {
                memcpy(gate_values+j*64,outputs[j].out,64*sizeof(float));
                memcpy(fused+j*64,outputs[j+8].out,64*sizeof(float));
            }
            activate(gate_values,fused);
            a->done=tbpt_count()-start;
            if (!tb_pk_prepare(&down_input,format_of(16),fused,512)) finish_guest(1);
            a->down=tbpt_count()-start;
        }
        if (!early && i+1<N) post(i+1,&t[i+1],start);
    }
    runs[k].drain=tbpt_count()-start;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    runs[k].end=tbpt_count()-start;
    if (!close_window(k,resets)) finish_guest(1);
    if (resets!=sc64aux_pi_reset_count() || timing_tuple()!=boot_tuple || (*PI_STATUS&7u))
        finish_guest(1);
    for (unsigned i=0;i<N;++i) {
        for (unsigned j=0;j<64;++j) {
            float y=outputs[i].out[j];
            if (!isfinite(y) || bits(y)!=bits(ref[64*i+j])) finish_guest(1);
            a->witness=a->witness*33u+bits(y);
        }
        for (unsigned j=0;j<4;++j)
            if (outputs[i].low[j]!=0xa5a5a5a5u || outputs[i].high[j]!=0xa5a5a5a5u)
                finish_guest(1);
    }
    if (memcmp(fused,gated,sizeof fused)) finish_guest(1);
    for (unsigned i=0;i<2;++i) {
        for (unsigned j=0;j<16;++j)
            if (slots[i].low[j]!=0xa5a5a5a5u || slots[i].high[j]!=0xa5a5a5a5u) finish_guest(1);
        if (memcmp(slots[i].data,produce(28-i),bytes(28-i))) finish_guest(1);
    }
    ++used;
}
/* MAIN */
#endif
