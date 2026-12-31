/* The output layer in two steps. The RSP scores all rows from the top two bits of
 * their weights (top_bits.S), then the best TOP_KEEP rows are put together again as
 * shipped and scored by the shipped Q6 kernel. File layout: top_bits_head.py. */
enum { TOP_PACKETS=125, TOP_BLOCKS=16, TOP_BLOCK=3936, TOP_BYTES=TOP_BLOCKS*TOP_BLOCK, TOP_ROWS=256,
       TOP_KEEP=32, TOP_LOW=384, TOP_LOW_AT=TOP_PACKETS*TOP_BYTES, TOP_SIGNS_AT=TOP_LOW_AT+32000*TOP_LOW,
       TOP_SIGNS=1504, TOP_TILE=1680, TOP_BAND=12*TOP_TILE };

/* Row `token` as lane n of a 32-row shipped band. A row's half-precision factors are
 * kept as 2^27 times their value. In the last lane of a tile four of their bits made
 * room for weights; `signs` has the only one that is ever set. */
static void top_rebuild(uint8_t *band,unsigned n,unsigned token,const uint8_t *block,
                        const uint8_t *low,const uint8_t *signs)
{
    const unsigned row=token%16,i=row%8,upper=row/8;
    for (unsigned slab=0;slab<3;++slab) {
        uint8_t *out=band+(slab*(TOP_KEEP/8)+n/8)*TOP_TILE+n%8;
        const uint8_t *tile=block+(2*slab+upper)*656;
        unsigned hi=tile[513+2*i],lo=tile[i==7 ? 512 : 514+2*i];
        if (i==7) {
            const unsigned at=token/8*3+slab;
            lo=(lo&0xf0u)|(signs[at/8]>>(at%8)&1u)<<3;
        }
        int m=(int)(hi<<8|lo);
        if (m>32767) m-=65536;
        unsigned half=0;
        if (m<0) { m=-m; half=0x8000u; }
        half|=m<16384 ? (unsigned)m>>3 : 0x800u+((unsigned)(m-16384)>>4);
        out[1664+n%8]=(uint8_t)(half>>8);
        out[1665+n%8]=(uint8_t)half;
        for (unsigned part=0;part<2;++part) {
            const uint8_t *w=block+(2*slab+part)*656+2*i,*scale=block+(2*slab+part)*656+528+row;
            uint8_t *to=out+part*768;
            for (unsigned a=0;a<32;++a,w+=16,to+=24,low+=2) {
                to[0]=low[0];
                to[8]=low[1];
                to[16]=(uint8_t)(upper ? ((w[0]>>4)|(w[1]&0xf0u))^0x88u : (w[1]&15u)|(w[2]&15u)<<4);
            }
            to=out+1536+64*part;
            for (unsigned g=0;g<8;++g,scale+=16,to+=8) *to=*scale;
        }
    }
}
#ifndef TOP_HOST
extern void data_cache_hit_writeback(volatile const void *, unsigned long);
extern void data_cache_hit_writeback_invalidate(volatile void *, unsigned long);
extern bool tb_pk_top_begin(struct tb_pk_sp *,const struct tb_pk_input *);
extern bool tb_pk_top_start(struct tb_pk_sp *,const void *,int16_t *,int);
extern bool tb_pk_top_wait(struct tb_pk_sp *,int16_t *);
/* The linker wraps this name for the layers' own 64-row packets. */
extern bool __real_tb_pk_project(struct tb_pk_sp *,const struct tb_pk_input *,const void *,size_t,unsigned,float *);
extern bool hp_open(void);
extern const void *hp_read(unsigned),*hp_resident(unsigned);
extern void hp_release(void), hp_close(void), hp_abort(void), jc_release(void);
extern void hp_fetch(void *,unsigned,unsigned), hp_fetched(void);
static _Alignas(16) int16_t top_out[2][272];
static _Alignas(16) uint8_t top_signs[TOP_SIGNS];
static int32_t top_heap[TOP_KEEP];              /* score, then the lower token; least first */
unsigned char tb_top_rank[128];
unsigned tb_top_tokens,tb_top_offers;

/* Take in one packet's scores; the return value is the least score still of use. */
static int top_scan(const int16_t *out,unsigned token)
{
    const uint16_t *flags=(const uint16_t *)out+TOP_ROWS;
    for (unsigned b=0;b<TOP_BLOCKS;++b,out+=16,token+=16)
        for (unsigned f=flags[b],i=0;f;f>>=1,++i) {
            if (!(f&1u)) continue;
            const int32_t key=out[i]*65536+(int32_t)(0xffffu-token-i);
            ++tb_top_offers;
            if (key<=top_heap[0]) continue;
            unsigned at=0;
            for (unsigned next;(next=2*at+1)<TOP_KEEP;at=next) {
                if (next+1<TOP_KEEP && top_heap[next+1]<top_heap[next]) ++next;
                if (key<=top_heap[next]) break;
                top_heap[at]=top_heap[next];
            }
            top_heap[at]=key;
        }
    const int least=top_heap[0]>>16;
    return least<32767 ? least+1 : least;
}

/* The kept rows in token order, so that equal scores go to the lower token. Their
 * bytes come by PI while the row before is put together. */
static int top_rescore(void)
{
    uint8_t *band=buffer,*page[2]={buffer+20480,buffer+20480+4608};
    float score[TOP_KEEP];
    int32_t key[TOP_KEEP];
    for (unsigned i=0;i<TOP_KEEP;++i) {
        const int32_t k=top_heap[i];
        unsigned at=i;
        for (;at && (key[at-1]&0xffff)<(k&0xffff);--at) key[at]=key[at-1];
        key[at]=k;
    }
    const uint8_t *block[2];
    unsigned token=0;
    for (unsigned n=0;n<=TOP_KEEP;++n) {
        const unsigned last=token;
        uint8_t *ram=page[n&1];
        bool reading=false;
        if (n<TOP_KEEP) {
            token=0xffffu-(unsigned)(key[n]&0xffff);
            if (token>=TB_VOCAB) return -1;
            const uint8_t *home=hp_resident(token/TOP_ROWS);
            block[n&1]=home ? home+token%TOP_ROWS/16*TOP_BLOCK : ram;
            reading=!home;
            if (reading) hp_fetch(ram,token/16*TOP_BLOCK,TOP_BLOCK);
        }
        if (n) top_rebuild(band,n-1,last,block[(n-1)&1],page[(n-1)&1]+4096,top_signs);
        if (n==TOP_KEEP) break;
        if (reading) hp_fetched();
        hp_fetch(ram+4096,TOP_LOW_AT+token*TOP_LOW,TOP_LOW);
        hp_fetched();
    }
    data_cache_hit_writeback(band,TOP_BAND);
    if (!__real_tb_pk_project(&packed_sp,projection_input,band,TOP_BAND,TOP_KEEP,score)) return -1;
    /* The next token's reads land here. */
    data_cache_hit_writeback_invalidate(buffer,20480+2*4608);
    unsigned best=0,rank=0;
    for (unsigned n=1;n<TOP_KEEP;++n) if (score[n]>score[best]) best=n;
    for (unsigned n=0;n<TOP_KEEP;++n) rank+=key[n]>key[best];
    if (tb_top_tokens<sizeof tb_top_rank) tb_top_rank[tb_top_tokens]=(unsigned char)rank;
    ++tb_top_tokens;
    return (int)(0xffffu-(unsigned)(key[best]&0xffff));
}

static int output_head(const float *x)
{
    int token=-1;
    bool resident=hp_open();
    if (!resident) {
        /* The first token's pass over the card fills the cartridge copy. */
        for (unsigned first=0;first<TB_VOCAB;first+=104) {
            if (!fetch_projection(0,V8_HEAD,0,first,first==31928 ? 72 : 104,D,V8_Q6_HALF)) goto fault;
            jc_release();
            ++measured.heads;
        }
        hp_fetch(top_signs,TOP_SIGNS_AT,TOP_SIGNS);
        hp_fetched();
    }
    if (!tb_pk_prepare(projection_input,TB_PK_Q6_HALF,x,D) ||
        !tb_pk_top_begin(&packed_sp,projection_input)) goto fault;
    data_cache_hit_writeback_invalidate(top_out,sizeof top_out);
    for (unsigned i=0;i<TOP_KEEP;++i) top_heap[i]=INT32_MIN;
    int least=-32768;
    for (unsigned i=0;i<TOP_PACKETS;++i) {
        const void *packet=buffer;
        if (resident) packet=hp_read(i);
        else {
            hp_fetch(buffer,i*TOP_BYTES,TOP_BYTES);
            hp_fetched();
        }
        if (!tb_pk_top_start(&packed_sp,packet,top_out[i&1],least)) goto fault;
        if (i) least=top_scan(top_out[(i-1)&1],(i-1)*TOP_ROWS);
        if (!tb_pk_top_wait(&packed_sp,top_out[i&1])) goto fault;
        if (resident) {
            hp_release();
            ++measured.heads;
        }
    }
    top_scan(top_out[(TOP_PACKETS-1)&1],(TOP_PACKETS-1)*TOP_ROWS);
    if (resident) hp_close();
    token=top_rescore();
    if (token<0 || !tb_pk_drain(&packed_sp)) goto fault;
    ++measured.head_done;
    ++measured.scans;
    return token;
fault:
    hp_abort();
    tb_pk_drain(&packed_sp);
    return fail("packed output head");
}
#endif
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
