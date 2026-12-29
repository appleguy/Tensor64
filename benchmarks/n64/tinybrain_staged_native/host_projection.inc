/* Run the inserted decoder path on actual images. The host-model kernel
 * computes signed tile returns; no device, bus clocks or PI timing. */
#include <assert.h>
static _Alignas(64) unsigned char bounce[65536];
static FILE *image;
static unsigned domain, direct_observed;
static size_t requested;
void tbmt_switch(unsigned op) { domain=op; }

static int sectors(void *ctx,uint32_t sector,uint32_t n,void *dst)
{
    (void)ctx;
    assert(n && n<=128);
    if (sector>=16136448) {
        assert(sector+n<=16136448+480042 && dst==buffer && n*512==requested);
        if (fseek(image, (sector-16136448)*512L, SEEK_SET)) return -1;
        return fread(dst,512,n,image)==n ? 0 : -1;
    }
    assert(sector>=15668224 && sector+n<=15668224+467552 && dst==bounce);
    printf("%u %u\n",(sector-15668224)*512,n*512);
    fflush(stdout);
    return fread(dst,512,n,stdin)==n ? 0 : -1;
}
static void landed(void *ctx,void *dst,size_t bytes)
{
    (void)ctx;
    assert(dst==buffer && bytes==requested);
    ++direct_observed;
}
static int packet(uint32_t off,void *dst,size_t n)
{
    unsigned previous=direct_observed;
    assert((domain==GATE && n==28672) || (domain==HEAD && (n==65536 || n==45568)) ||
           (domain==ATTN && (n==28672 || n==52224)) ||
           (domain==DOWN && (n==18944 || n==27136)));
    requested=n;
    int rc=v8_staged_read_packed_at(off,dst,n);
    assert(!rc && direct_observed==previous+1);
    return rc;
}

static void host_boundary(unsigned index) { (void)index; }
int main(void)
{
    image=fopen("/mnt/d/t64/packed-v8-20261228/v8.bin","rb");
    assert(image);
    const struct v8_staged_extent a={0,15668224,467552}, b={0,16136448,480042};
    struct v8_staged_file f={TB_GGUF_BYTES,&a,1,bounce,sizeof bounce,128,NULL,sectors,NULL};
    struct v8_staged_file g=f;
    g.extents=&b; g.file_bytes=245781504;
    struct v8_staged_grant grant={buffer,65536,landed};
    struct v8x_template order;
    assert(!v8_staged_bind_pair_direct(&f,&g,&grant));
    assert(!v8x_extract_template(&linked,&order));
    assert(!tb_packed_gate_configure(packet,0,g.file_bytes));
    assert(!tb_packed_executor_configure(order.band,NULL));
    assert(!tb_init(v8_staged_read_at));
    tb_reset();
#ifdef CHECK_BOUNDARY
    /* No final Q/O for a K/V-only position or for the first full tile.
     * Compare the same input at two different chunk boundaries. */
    int seq[33];
    for (int i=0;i<33;i++) seq[i]=prompt[i%23];
    assert(!tb_prefill(seq[0]));
    assert(measured.attn==11*32+8 && measured.attn_jobs==11*32+8);
    int split=tb_prompt_step(seq+1,32);
    assert(split>=0);
    tb_reset();
    measured=(struct projection_stats){0};
    int joined=tb_prompt_step(seq,33);
    assert(joined==split && measured.attn==11*32+8+384);
    assert(measured.attn_jobs==32*(11*32+8)+384);
    assert(!v8_staged_unbind(true));
    fclose(image);
    fprintf(stderr,"HOST,split=%d,joined=%d,kv_only=ok,tile_boundary=ok\n",split,joined);
    return 0;
#endif
    int got=tb_prompt_step(prompt,23);
    if (got<0) { fprintf(stderr,"prefill: %s\n",tb_error()); return 1; }
    unsigned steps=0;
    int tokens[3]={0};
#ifdef THREE_STEPS
    if (decode_three(got,tokens,&steps,host_boundary)) {
        fprintf(stderr,"step: %s\n",tb_error()); return 1;
    }
#else
    tokens[0]=tb_step(got);
    if (tokens[0]<0) { fprintf(stderr,"step: %s\n",tb_error()); return 1; }
    steps=1;
#endif
    assert(!v8_staged_unbind(true));
    fclose(image);
    assert(measured.head_done==1+steps && measured.scans==39*(1+steps) && measured.heads==308*(1+steps));
#ifdef ALL_ROLES
    assert(measured.attn==384*(1+steps) && measured.attn_jobs==8304+384*steps &&
           measured.down_jobs==(254+12*steps)*48);
#endif
    fprintf(stderr,"HOST,first=%d,steps=%u,t1=%d,t2=%d,t3=%d,ordered_heads=ok,direct=ok,drain=ok\n",
            got,steps,tokens[0],tokens[1],tokens[2]);
    return 0;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
