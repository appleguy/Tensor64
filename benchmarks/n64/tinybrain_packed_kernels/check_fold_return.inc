extern bool tb_pk_project_return(struct tb_pk_sp *,const struct tb_pk_input *,
                                 const void *,size_t,unsigned,float *);
extern bool fr_guard(unsigned);
extern void fr_poison(void);
static unsigned fr_words,fr_bad,fr_outputs;
void fr_verify(unsigned i,unsigned g,const int32_t *dots,const float *scale) {
    bool v=prepared.format==TB_PK_Q8_A12;
    for (unsigned j=0;j<8;++j) {
        unsigned r=(i%(v?8:tile_rows(current)))*8+j;
        unsigned group=v?i/8*8+g:i/tile_rows(current);
        const uint8_t *h=native+(v?r*STRIDE+group*BLOCK:(r*3+group)*210+208);
        int32_t target=v?native_dot[group][r]:oracle[i][0][j];
        fr_bad+=target!=dots[j];
        fr_bad+=bits(half_reference(read16(h)))!=bits(scale[j]);
        fr_words++;
    }
}

static unsigned fr_compare(unsigned rows) {
    unsigned bad=0;
    for (unsigned i=0;i<TB_PK_MAX_ROWS;++i)
        bad+=bits(result.output[i])!=(i<rows?bits(expected[i]):poison_word);
    for (unsigned j=0;j<4;++j) bad+=result.low[j]!=poison_word || result.high[j]!=poison_word;
    fr_outputs+=rows;
    return bad;
}

#ifdef TB_PK_N64_CHECK
#define DECLARE_PROJECT(name) extern bool name(struct tb_pk_sp *,const struct tb_pk_input *, \
                                              const void *,size_t,unsigned,float *)
DECLARE_PROJECT(lean_project);
DECLARE_PROJECT(lean_project_q6_strip);
DECLARE_PROJECT(lean_project_return);
DECLARE_PROJECT(roll_project);
static unsigned fr_now(void) {
    unsigned n;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     :"=r"(n)::"memory");
    return n;
}
static unsigned fr_measure(unsigned rows,void *data,size_t bytes) {
    unsigned bad=0;
    const bool v=rows==64;
    const char *plan=v?"crffrcfcrrcf":"cffcfccf";
    for (unsigned k=0;plan[k];++k) {
        char arm=plan[k];
        project_fn project=arm=='f'?lean_project_return:arm=='r'?roll_project:
                           v?lean_project:lean_project_q6_strip;
        if (sp.failed || sp.loaded) return bad+1;
        data_cache_hit_invalidate(data,bytes);
        for (unsigned j=0;j<rows;++j) result.output[j]=from_bits(poison_word);
        unsigned t0=fr_now();
        if (!project(&sp,&prepared,data,bytes,rows,result.output)) return bad+1;
        unsigned t1=fr_now();
        if (!project(&sp,&prepared,data,bytes,rows,result.output)) return bad+1;
        unsigned t2=fr_now();
        if (!tb_pk_drain(&sp)) return bad+1;
        unsigned t3=fr_now();
        bad+=fr_compare(rows);
        debugf("FR,TIME,rows=%u,k=%u,arm=%c,start=%u,cold=%u,warm=%u,end=%u,bad=%u\n",
               rows,k,arm,t0,t1,t2,t3,bad);
    }
    return bad;
}
#endif

static unsigned fr_test(unsigned rows,bool regular) {
    unsigned bad=0,prior=fr_words;
    const bool v=rows==64;
    size_t n=tb_pk_band_bytes(prepared.format,768,rows);
    uint8_t *p=v?(uint8_t *)value_band.tile:(uint8_t *)&packed;
    if (!tb_pk_drain(&sp)) return 1;
    fr_poison();
    for (unsigned i=0;i<rows;++i) result.output[i]=from_bits(poison_word);
    bad+=tb_pk_project_return(&sp,&prepared,p+1,n,rows,result.output);
    bad+=tb_pk_project_return(&sp,&prepared,p,n-1,rows,result.output);
    bad+=tb_pk_project_return(&sp,&prepared,p,n,rows-8,result.output);
    struct tb_pk_sp failed={.failed=true};
    bad+=tb_pk_project_return(&failed,&prepared,p,n,rows,result.output);
    bad+=sp.failed || sp.loaded || bits(result.output[0])!=poison_word;
    if (!tb_pk_project_return(&sp,&prepared,p,n,rows,result.output) || !tb_pk_drain(&sp)) return bad+1;
    bad+=!fr_guard(rows) || fr_words-prior!=rows*(v?24u:3u);
    bad+=fr_compare(rows)+fr_bad;
#ifdef TB_PK_N64_CHECK
    debugf("FR,CHECK,rows=%u,regular=%u,words=%u,bad=%u\n",rows,regular,fr_words-prior,bad);
    if (regular && !bad) bad+=fr_measure(rows,p,n);
#else
    (void)regular;
#endif
    return bad;
}

static unsigned fr_suite(void) {
    (void)shapes;
    unsigned bad=0;
#ifdef TB_PK_HOST_TEST
    for (unsigned h=0;h<65536;++h)
        bad+=bits(fr_half(h))!=bits(half_float(h));
#endif
    bad+=check_q8(TB_PK_Q8_A12);
    for (unsigned i=0;i<4 && !sp.failed;++i) {
        unsigned rows=i<2?104:72;
        fr_regular=i&1;
        shape head={"head",rows,3,1,true};
#ifdef TB_PK_N64_CHECK
        project_fn baseline=tb_pk_project_q6_strip;
#else
        project_fn baseline=tb_pk_project;
#endif
        bad+=run_case(head,TB_PK_Q6_HALF,baseline);
        bad+=fr_test(rows,fr_regular);
    }
    bad+=!tb_pk_drain(&sp) || sp.failed || fr_words!=4128;
#ifdef TB_PK_N64_CHECK
    debugf("FR,AUDIT,pairs=%u,output=%u,bad=%u\n",fr_words,fr_outputs,bad);
#else
    printf("FR,AUDIT,halves=65536,pairs=%u,output=%u,bad=%u\n",fr_words,fr_outputs,bad);
#endif
    return bad;
}
