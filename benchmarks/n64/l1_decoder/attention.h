/* Compact prefix GQA. K and V have different blocking in the SAME
 * reservation. One RSP load covers all four pairs at this read. */
DEFINE_RSP_UCODE(rsp_l1gqa);
typedef struct {
    int16_t q[2][64];
    uint16_t dots[2][16][2][8];
    int16_t a[2][128];
    uint16_t sums[2][8][2][8];
    float qs[2],ws[2];
} l1_pair;
typedef struct {
    l1_pair pair[4];
    uint32_t cmd[2][8];
    float ks[128],vs[128],scores[128],tmp[128];
} l1_pair_arena;
_Static_assert(sizeof(l1_pair)%16==0 && sizeof(l1_work)%16==0, "cache isolation");
_Static_assert(sizeof(l1_pair_arena)+sizeof(l1_work)<=L1_SCRATCH_BYTES,"GQA scratch");
static uint32_t att_ticks,att_bytes,att_calls,imem_ticks;
static inline l1_pair_arena *l1_buffer(void) {
    return (l1_pair_arena *)(void *)l1_ram(L1_SCRATCH+sizeof(l1_work));
}
static void l1_append(l1_history *h,unsigned t,const float *k,const float *v) {
    int8_t key[64],val[64];
    l1_encode_kv(k,key,&h->scale[t][0]);
    l1_encode_kv(v,val,&h->scale[t][1]);
    /* Each byte lane is a different token for K. Values are grouped by
     * output columns. Dirty bytes from the preceding t stay intact. */
    uint8_t *ks=(uint8_t *)h->k+(t>>3)*512;
    uint8_t *vs=(uint8_t *)h->v+t*8;
    for (unsigned i=0;i<64;i++)
        ks[8*i+(t&7)]=(uint8_t)key[i];
    data_cache_hit_writeback(ks,512);
    for (unsigned b=0;b<8;b++) {
        memcpy(vs+b*1024,val+8*b,8);
        data_cache_hit_writeback((uint8_t *)h->v+(t&~1u)*8+b*1024,16);
    }
}
static void l1_descriptor(l1_history *bank,unsigned slot,unsigned op,unsigned n) {
    l1_pair_arena *s=l1_buffer();
    unsigned h=op&3;
    l1_pair *p=&s->pair[h];
    int av=op>=4;
    uint32_t *b=s->cmd[slot];
    b[0]=av?PhysicalAddr(p->a):PhysicalAddr(p->q);
    b[1]=av?PhysicalAddr(bank[h].v):PhysicalAddr(bank[h].k);
    b[2]=av?PhysicalAddr(p->sums):PhysicalAddr(p->dots);
    b[3]=av;
    b[4]=b[5]=b[7]=0;
    b[6]=n;
    att_bytes+=32+(av?512+64*n+512:256+576*((n+7)/8));
}
static uint32_t l1_start_pair(l1_history *bank,unsigned op,int next,unsigned n) {
    l1_pair_arena *s=l1_buffer();
    l1_descriptor(bank,0,op,n);
    unsigned bytes=32;
    if (next>=0) {
        l1_descriptor(bank,1,next,n);
        s->cmd[0][7]=1;
        bytes=64;
    }
    data_cache_hit_writeback(s->cmd,bytes);
    rsp_load_data(s->cmd,bytes,0xf00);
    uint32_t start=TICKS_READ();
    rsp_run_async();
    att_calls++;
    return start;
}
static inline void l1_sync_pair(uint32_t start) {
    while (!(*SP_STATUS&SP_STATUS_HALTED)) REQUIRE(TICKS_READ()-start<46875000u);
    REQUIRE(SP_DMEM[0xf18/4]==0x4751 && !(*SP_STATUS&12));
}
static inline int32_t l1_int32(const uint16_t (*p)[8],unsigned i) {
    return (int32_t)(((uint32_t)p[1][i]<<16)|p[0][i]);
}
static void l1_bridge(l1_history *bank,unsigned h,unsigned n) {
    l1_pair_arena *s=l1_buffer();
    l1_pair *p=&s->pair[h];
    unsigned i=0;
    /* Every live scale is strictly positive, finite and normal. */
    for (;i+1<n;i+=2) expand_two(bank[h].scale+i,s->ks+i,s->vs+i);
    if (i<n) {
        s->ks[i]=l1_half(bank[h].scale[i][0]);
        s->vs[i]=l1_half(bank[h].scale[i][1]);
    }
    for (unsigned r=0;r<2;r++) {
        float mx=-INFINITY;
        float f=p->qs[r]*0.125f;
        for (unsigned t=0;t<n;t++) {
            float d=(float)l1_int32(p->dots[r][t>>3],t&7);
            float v=(d*f)*s->ks[t];
            if (v>mx) mx=v;
            s->scores[t]=v;
        }
        p->ws[r]=pair_codes(s->scores,s->tmp,n,mx,s->vs,p->a[r]);
        memset(p->a[r]+n,0,(128-n)*2);
    }
    data_cache_hit_writeback(p->a,sizeof(p->a));
}
static void l1_unpack(l1_work *w,unsigned h) {
    l1_pair *p=&l1_buffer()->pair[h];
    for (unsigned r=0;r<2;r++)
        for (unsigned i=0;i<64;i++)
            w->att[128*h+64*r+i]=(float)l1_int32(p->sums[r][i>>3],i&7)*p->ws[r];
}
static void l1_gqa(l1_work *w,l1_history *bank) {
    uint32_t begin=TICKS_READ();
    rsp_load(&rsp_l1gqa);
    imem_ticks+=TICKS_READ()-begin;
    unsigned n=w->pos+1;
    for (unsigned h=0;h<4;h++) {
        l1_pair *p=&l1_buffer()->pair[h];
        for (unsigned r=0;r<2;r++) {
            float *q=w->q+128*h+64*r;
            float peak=l1_peak(q,64);
            float f=(peak<1.0e-8f?1.0e-8f:peak)/8191.0f;
            p->qs[r]=f;
            for (unsigned i=0;i<64;i++) p->q[r][i]=(int16_t)l1_round(q[i]/f,8191);
        }
        data_cache_hit_writeback(p->q,sizeof(p->q));
        /* The SP exclusively writes these whole cache lines. The arena
         * was cleaned on first use and no CPU store targets either. */
        data_cache_hit_invalidate(p->dots,sizeof(p->dots));
        data_cache_hit_invalidate(p->sums,sizeof(p->sums));
    }
    /* GQA probe chain mode 2. Concurrent CPU work never aliases the
     * descriptor that is running. AV h starts only after bridge h. */
    l1_sync_pair(l1_start_pair(bank,0,-1,n));
    uint32_t start=l1_start_pair(bank,1,2,n);
    l1_bridge(bank,0,n);
    l1_sync_pair(start);
    start=l1_start_pair(bank,3,4,n);
    l1_bridge(bank,1,n);
    l1_sync_pair(start);
    for (unsigned op=5;op<=6;op++) {
        start=l1_start_pair(bank,op,-1,n);
        l1_bridge(bank,op-3,n);
        l1_sync_pair(start);
    }
    start=l1_start_pair(bank,7,-1,n);
    for (unsigned h=0;h<3;h++) l1_unpack(w,h);
    l1_sync_pair(start);
    l1_unpack(w,3);
    start=TICKS_READ();
    rsp_load(&rsp_l1w4);
    uint32_t end=TICKS_READ();
    imem_ticks+=end-start;
    att_ticks+=end-begin;
}
