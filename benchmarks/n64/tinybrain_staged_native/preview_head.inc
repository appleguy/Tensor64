/* The output layer in two steps: all rows by a small preview that stays in RDRAM, the best
 * PV_KEEP rows by the top two bits of their weights, the best PV_LAST of those as shipped. preview_head.py explains it and makes both. */
enum { PV_ROWS=32000, PV_COLUMNS=256, PV_KEEP=1536, PV_LAST=64, PV_LIST=3072, PV_PACKET=16*(5*PV_COLUMNS+48), PV_PACKETS=PV_ROWS/256,
       PV_TURN=PV_PACKETS*PV_PACKET, PV_TABLES=PV_TURN+PV_COLUMNS*384, PV_ROW=632, PV_SHORT=248, PV_CHUNK=32, PV_PEAK=80 };

/* The best rows so far. A count of the scores by their top ten bits gives the limit after every
 * packet, so nothing is sorted; of the rows that share the last ten bits any may be dropped. */
enum { PV_BUCKETS=1024, PV_FINE=6 };
struct pv_best {
    int32_t key[PV_LIST];                       /* score, then the lower token */
    uint16_t many[PV_BUCKETS];
    unsigned n,above,low,offers;                /* keys; those of bucket `low` or more */
};
static void pv_trim(struct pv_best *b)
{
    const int32_t low=(int32_t)b->low-PV_BUCKETS/2;
    unsigned over=b->above-PV_KEEP,n=0;
    if (b->above<=PV_KEEP) over=0;
    b->above-=over;
    b->many[b->low]=(uint16_t)(b->many[b->low]-over);
    for (unsigned i=0;i<b->n;++i) {
        const int32_t key=b->key[i],at=key>>(16+PV_FINE);
        if (at<low) continue;
        if (at==low && over) { --over; continue; }
        b->key[n++]=key;
    }
    b->n=n;
}
/* 256 scores and their flags, first row `token`; the new limit. */
static int pv_offer(struct pv_best *b,const int16_t *score,const uint16_t *flags,unsigned token)
{
    unsigned n=b->n,above=b->above,low=b->low;
    for (unsigned g=0;g<16;++g,score+=16,token+=16)
        for (unsigned f=flags[g],k=0;f;f>>=1,++k) {
            if (!(f&1u)) continue;
            const int s=score[k];
            const unsigned at=(unsigned)(s+32768)>>PV_FINE;
            if (at<low) continue;
            b->key[n++]=s*65536+(int32_t)(0xffffu-token-k);
            ++b->many[at];
            ++above;
        }
    while (above-b->many[low]>=PV_KEEP && above>=b->many[low]) above-=b->many[low++];
    b->offers+=n-b->n;
    b->n=n;
    b->above=above;
    b->low=low;
    if (n>PV_LIST-256) pv_trim(b);
    return (int)(low<<PV_FINE)-32768;
}

/* The k greatest of n values, with their keys, in a heap whose least is in front. */
struct pv_top { int32_t value,key; };
static void pv_highest(struct pv_top *top,unsigned k,const int32_t *value,const int32_t *key,unsigned n)
{
    for (unsigned i=0;i<k;++i) top[i]=(struct pv_top){INT32_MIN,0};
    for (unsigned i=0;i<n;++i) {
        const int32_t v=value[i];
        if (v<=top[0].value) continue;
        unsigned at=0;
        for (unsigned c;(c=2*at+1)<k;at=c) {
            if (c+1<k && top[c+1].value<top[c].value) ++c;
            if (top[c].value>=v) break;
            top[at]=top[c];
        }
        top[at]=(struct pv_top){v,key[i]};
    }
}
#ifndef PV_HOST
extern void data_cache_hit_writeback_invalidate(volatile void *, unsigned long);
extern bool tb_pv_rotate(struct tb_pk_sp *,const struct tb_pk_input *,const void *,uint16_t *);
extern bool tb_pv_scan_begin(struct tb_pk_sp *,const int8_t *,int,int),tb_pv_rows_begin(struct tb_pk_sp *,const struct tb_pk_input *);
extern bool tb_pv_scan(struct tb_pk_sp *,const void *,int16_t *,int),tb_pv_rows(struct tb_pk_sp *,const void *,void *,unsigned);
extern bool tb_pv_wait(struct tb_pk_sp *,void *,unsigned);
extern bool tb_pv_short_begin(struct tb_pk_sp *,const struct tb_pk_input *),tb_pv_short(struct tb_pk_sp *,const void *,void *,unsigned);
extern bool hp_open(void);
extern void hp_close(void), hp_abort(void), jc_release(void), pv_fetch(void);
extern void hp_rows_open(void *,unsigned), hp_pull(void *,unsigned),hp_pull_short(void *,unsigned), hp_rows_wait(void), hp_rows_close(void);
extern uint8_t pv_store[];
struct pv_sum { int32_t part[3]; int16_t factor[3],unused[3]; };
/* Everything here is free between the last expert and the next token's first read. */
static struct pv_work {
    _Alignas(64) uint8_t row[2][PV_CHUNK][PV_ROW];
    _Alignas(64) struct pv_sum sum[2][PV_CHUNK];
    _Alignas(64) int16_t score[2][288];
    _Alignas(64) uint16_t turned[PV_COLUMNS/8][3][2][8];
    _Alignas(64) struct pv_best best;
    union { float value; int32_t bits; } got[PV_KEEP];
    struct pv_top top[PV_LAST];
    int32_t last[PV_LAST];
} *const pv=(struct pv_work *)buffer;
_Static_assert(sizeof *pv<=sizeof buffer && sizeof(struct pv_sum)==24,"output layer scratch");
unsigned short tb_top_rank[128];
unsigned tb_top_tokens,tb_top_offers;

/* Codes for the preview from the state's own codes. */
static bool pv_turn(int8_t *q,int *al,int *beta)
{
    const float *middle=(const float *)(pv_store+PV_TABLES),*scale=middle+PV_COLUMNS,*gain=scale+3*PV_COLUMNS;
    if (!tb_pv_rotate(&packed_sp,projection_input,pv_store+PV_TURN,pv->turned[0][0][0])) return false;
    float y[PV_COLUMNS],offset[3],peak=0.0f;
    for (unsigned slab=0;slab<3;++slab) {
        int sum=0;
        for (unsigned j=0;j<256;++j) sum+=projection_input->act.q6[slab].code[j];
        offset[slab]=(float)(16384*sum);
    }
    for (unsigned k=0;k<PV_COLUMNS;++k) {
        float v=-middle[k];
        for (unsigned slab=0;slab<3;++slab) {
            const uint16_t (*part)[8]=(const uint16_t (*)[8])pv->turned[k/8][slab];
            const int32_t n=(int32_t)((uint32_t)part[0][k%8]<<16|part[1][k%8]);
            v+=((float)n-offset[slab])*(projection_input->alpha[slab]*0x1p-11f)*scale[3*k+slab];
        }
        y[k]=v;
        const float size=v<0.0f ? -v : v;
        if (size>peak) peak=size;
    }
    if (!(peak>0.0f)) return false;
    const float step=peak*(1.0f/PV_PEAK),inverse=1.0f/step;
    for (unsigned k=0;k<PV_COLUMNS;++k) {
        const float v=y[k]*inverse;
        q[k]=(int8_t)(int)(v<0.0f ? v-0.5f : v+0.5f);
    }
    const float g=gain[0]*step+0.5f;
    *al=g<32767.0f ? (int)g : 32767;
    *beta=(int)gain[1];
    return true;
}

/* Scores of all rows; the PV_KEEP best keys end in front, in the order of the rows. */
static bool pv_scan(void)
{
    struct pv_best *b=&pv->best;
    int limit=-32768;
    memset(b->many,0,sizeof b->many);
    b->n=b->above=b->low=b->offers=0;
    for (unsigned i=0;i<=PV_PACKETS;++i) {
        if (i<PV_PACKETS && !tb_pv_scan(&packed_sp,pv_store+i*PV_PACKET,pv->score[i&1],limit)) return false;
        if (i) {
            const int16_t *score=pv->score[(i-1)&1];
            limit=pv_offer(b,score,(const uint16_t *)score+256,(i-1)*256);
        }
        if (i<PV_PACKETS && !tb_pv_wait(&packed_sp,pv->score[i&1],544)) return false;
    }
    pv_trim(b);
    tb_top_offers+=b->offers;
    return b->n==PV_KEEP;
}

/* pv->got: scores of n rows by their shipped weights, or by the top two bits of those. PI
 * brings one group of rows while the RSP works on the one before; the CPU adds up the sums
 * of the one before that. */
static bool pv_exact(const int32_t *keys,unsigned n,bool brief)
{
    const float *alpha=projection_input->alpha;
    const unsigned chunks=n/PV_CHUNK;
    if (!(brief ? tb_pv_short_begin : tb_pv_rows_begin)(&packed_sp,projection_input)) return false;
    for (unsigned c=0;c<chunks+2;++c) {
        uint8_t *rows=pv->row[c&1][0],*before=pv->row[(c-1)&1][0];
        const struct pv_sum *sum=pv->sum[c&1];
        if (c && c<=chunks &&
            !(brief ? tb_pv_short : tb_pv_rows)(&packed_sp,before,pv->sum[(c-1)&1],PV_CHUNK)) return false;
        for (unsigned i=0;i<PV_CHUNK;++i) {
            if (c<chunks) {
                const unsigned token=0xffffu-(unsigned)(keys[c*PV_CHUNK+i]&0xffff);
                if (token>=PV_ROWS) return false;
                if (brief) hp_pull_short(rows+i*PV_SHORT,token); else hp_pull(rows+i*PV_ROW,token);
            }
            if (c<2) continue;
            float s=0.0f;
            for (unsigned slab=0;slab<3;++slab)
                s+=(float)sum[i].part[slab]*(alpha[slab]*(float)sum[i].factor[slab]);
            pv->got[(c-2)*PV_CHUNK+i].value=s;
        }
        if (c<chunks) hp_rows_wait();
        if (c && c<=chunks && !tb_pv_wait(&packed_sp,pv->sum[(c-1)&1],sizeof pv->sum[0])) return false;
    }
    return true;
}

static int pv_choose(void)
{
    hp_rows_open(pv->row,sizeof pv->row);
    if (!pv_exact(pv->best.key,PV_KEEP,true)) return -1;
    for (unsigned i=0;i<PV_KEEP;++i) {          /* integers in the order of the scores */
        const int32_t b=pv->got[i].bits;
        pv->got[i].bits=b<0 ? (int32_t)(0x80000000u-(uint32_t)b) : b;
    }
    pv_highest(pv->top,PV_LAST,&pv->got[0].bits,pv->best.key,PV_KEEP);
    for (unsigned i=0;i<PV_LAST;++i) pv->last[i]=pv->top[i].key;
    if (!pv_exact(pv->last,PV_LAST,false)) return -1;
    hp_rows_close();
    float most=pv->got[0].value;
    int32_t best=pv->last[0];                   /* key; its low half falls as the token rises */
    for (unsigned i=1;i<PV_LAST;++i) {
        const float s=pv->got[i].value;
        if (s>most || (s==most && (pv->last[i]&0xffff)>(best&0xffff))) {
            most=s;
            best=pv->last[i];
        }
    }
    unsigned rank=0;
    for (unsigned i=0;i<PV_KEEP;++i) rank+=pv->best.key[i]>best;
    if (tb_top_tokens<sizeof tb_top_rank/sizeof *tb_top_rank) tb_top_rank[tb_top_tokens]=(unsigned short)rank;
    ++tb_top_tokens;
    return (int)(0xffffu-(unsigned)(best&0xffff));
}

static int output_head(const float *x)
{
    int8_t q[PV_COLUMNS];
    int token=-1,al,beta;
    if (hp_open()) hp_close();
    else {
        /* The first token's pass over the card fills the cartridge copy of the rows. */
        for (unsigned first=0;first<TB_VOCAB;first+=104) {
            if (!fetch_projection(0,V8_HEAD,0,first,first==31928 ? 72 : 104,D,V8_Q6_HALF)) goto fault;
            jc_release();
            ++measured.heads;
        }
        pv_fetch();
    }
    if (!tb_pk_prepare(projection_input,TB_PK_Q6_HALF,x,D)) goto fault;
    data_cache_hit_writeback_invalidate(pv,sizeof *pv);
    if (!pv_turn(q,&al,&beta) || !tb_pv_scan_begin(&packed_sp,q,al,beta) || !pv_scan()) goto fault;
    token=pv_choose();
    if (token<0 || !tb_pk_drain(&packed_sp)) goto fault;
    /* The next token's reads land here. */
    data_cache_hit_writeback_invalidate(pv,sizeof *pv);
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
