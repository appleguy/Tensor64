/* V6QX. The fixed reader and append are inherited from the V6QL donor. */
enum {
    KV_HIGH=0x0b9420, KV_SIZE=sizeof(block_kv), KV_PAD=64,
    PASS_LEN=11, N_LEAN=4*PASS_LEN,
};
_Static_assert(KV_BLOCK==64 && CAP==128 && KV_SIZE==131072,"KV format");
_Static_assert(KV_HIGH==0x059420+3*KV_SIZE && KV_LOW==0x0fd3e0+3*KV_SIZE,
               "43 to 2 layer 3 placement");
_Static_assert(!(KV_LOW%16 || KV_HIGH%16) && KV_HIGH+KV_SIZE+2*KV_PAD<=KV_LOW,
               "fixture guard separation");
static int live_rows;
static bool control34;

static void set_case(unsigned id)
{
    static const int sweep[PASS_LEN]={4,16,32,34,34,48,64,65,96,127,128};
    const unsigned col=id%PASS_LEN;
    const unsigned j=id/PASS_LEN%2 ? PASS_LEN-1-col : col;
    control34=id<N_LEAN && j==4;
    live_rows=id<N_LEAN ? sweep[j] : id==N_LEAN ? 34 : 65;
}

static __attribute__((noinline,noclone)) void append_live(
        const float *keys,const float *values,block_kv *low,block_kv *high,int live)
{
    const int pos=live-1;
    block_kv *target=pos<KV_BLOCK ? low : high;
    for (int h=0;h<KV;++h)
        for (int j=0;j<WIDTH;++j)
            (*target)[0][h][pos%KV_BLOCK][j]=from_half(to_half(keys[h*WIDTH+j]));
    for (int h=0;h<KV;++h)
        for (int j=0;j<WIDTH;++j)
            (*target)[1][h][pos%KV_BLOCK][j]=from_half(to_half(values[h*WIDTH+j]));
}

/* As in V6KT tiled_keys/tiled_values. One softmax over the whole prefix,
 * one zeroing of AV, and no rounding or reset between the two pieces. */
static __attribute__((noinline,noclone)) void reader_live(
        const float *q,const block_kv *low,const block_kv *high,
        float *out,float *score,int live)
{
    const int n=live>KV_BLOCK ? KV_BLOCK : live;
    for (int h=0;h<KV;++h) {
        const float *head=q+h*ATTN_GROUP*WIDTH;
        paired_qk(head,(*low)[0][h][0],n,score);
        if (live>KV_BLOCK)
            paired_qk(head,(*high)[0][h][0],live-KV_BLOCK,score+KV_BLOCK);
        tb_v6_grouped_softmax(score,CAP,live);
        float *dst=out+h*ATTN_GROUP*WIDTH;
        memset(dst,0,ATTN_GROUP*WIDTH*sizeof(float));
        paired_av((*low)[1][h][0],n,dst,score);
        if (live>KV_BLOCK)
            paired_av((*high)[1][h][0],live-KV_BLOCK,dst,score+KV_BLOCK);
    }
}
