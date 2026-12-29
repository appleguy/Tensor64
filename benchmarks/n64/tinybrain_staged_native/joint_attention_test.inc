enum { D=768, KV=256, HIDDEN=512, TILE=32, Q6_K=14 };
struct matvec { const float *in; float *out; };
static struct tb_pk_input projection_input[TILE];
static struct tb_pk_sp packed_sp;
static struct { unsigned q6_down,q4_down,down_jobs,attn,attn_jobs,drains; } measured;
static unsigned band_use, matrix_first, matrix_packets, now_role, now_layer;
static bool fail_fold;
static unsigned down_type(unsigned layer) { (void)layer; return 0; }
static int fail(const char *why) { (void)why; return -1; }
static const void *jv_fetch_down(unsigned l,unsigned e,unsigned r,unsigned c,unsigned f)
{ (void)l; (void)e; (void)r; (void)c; (void)f; assert(false); return NULL; }

static const void *fetch_projection(unsigned layer,enum v8_role role,unsigned expert,
                                    unsigned row,unsigned rows,unsigned cols,unsigned format)
{
    (void)rows; (void)cols; (void)format;
    unsigned sectors;
    assert(rh.phase==1 && !expert && !wrong_landing &&
           jva_manifest(layer,role-V8_ATTN_Q,row/64u,&expected_lba,&sectors));
    expected_lba+=V8C_PACKED_FIRST;
    assert(!v8_image_c_read_sectors(&controller,expected_lba,sectors,decoder));
    return decoder;
}

bool tb_pk_prepare(struct tb_pk_input *p,enum tb_pk_format fmt,const float *in,unsigned cols)
{ (void)p; (void)fmt; (void)in; return cols==D; }
size_t tb_pk_band_bytes(enum tb_pk_format fmt,unsigned cols,unsigned rows)
{
    assert(cols==D && rows==64);
    return fmt==TB_PK_Q8_A12 ? 52224u : 28416u;
}
bool tb_pk_drain(struct tb_pk_sp *sp) { (void)sp; return MR_SP_JOINED; }
bool tb_pk_project(struct tb_pk_sp *sp,const struct tb_pk_input *in,const void *packet,
                   size_t n,unsigned rows,float *out)
{
    (void)sp; (void)in;
    unsigned index=band_use-matrix_first;
    assert(rows==64 && n==(now_role==V8_ATTN_V ? 52224u : 28416u));
    assert(((const uint8_t *)packet)[127]==pattern((rq_lba[band_use]-V8C_FIRST)*512+127));
    if (rh.phase>1) {
        bool early=jva_early && index+1<matrix_packets;
        assert(jv.kind==JV_ATTN && jv.wanted==index && jv.payload==packet && jv.pull);
        assert(packet==jv_ram(index&1u) && v8c_hp_pending()==early);
        assert(early ? (v8c_hp.ram!=packet && tuple==V8C_PWD0 &&
                        v8c_hp.lba==rq_lba[band_use+1]) : tuple==V8C_BOOT);
    }
    mock_sp=SP_STATUS_DMA_BUSY;
    ticks+=13;
    out[0]=(float)band_use;
    printf("USE,%u,%u,%u,%u\n",now_layer,now_role,index,(unsigned)out[0]);
    if (fail_fold) return false;
    mock_sp=SP_STATUS_HALTED;
    ++band_use;
    return true;
}
