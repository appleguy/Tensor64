/* Host probe inserted before tinybrain.c's project_as by v6_packet_parity.py.
 * Matched histories compare all vocabulary paths on the same hidden row.
 * In free generation the chosen down and vocabulary paths advance together. */
#include <stdlib.h>

static int down_variant, route_base;
static int observed_routes[128][LAYERS][SELECTED];
static float observed_attn[128][LAYERS][D];
static float head[4][TB_VOCAB];
static uint64_t n_signed, n_negative, n_subnormal;
static double down_stats[6];

typedef struct {
    tb_v8_input q;
    float alpha[3];
} q6_vector;

static q6_vector primary[TILE], secondary[TILE];
static float rounded[TILE][D];

static void quantize(q6_vector *v, const float *x, int cols)
{
    tb_v8_prepare(x,cols,&v->q);
    for (int i=0; i<cols/256; ++i)
        if (!t64_q6_scale_prepare_vr4300(v->q.d[i],&v->alpha[i]))
            abort();
}

static void prepare_job(int t, const float *x, int cols)
{
    float error[D];
    quantize(primary+t,x,cols);
    for (int j=0; j<cols; ++j) {
        rounded[t][j] = primary[t].q.d[j/256]*primary[t].q.qs[j/256][j%256];
        error[j] = x[j]-rounded[t][j];
    }
    quantize(secondary+t,error,cols);
}

/* Same integer as the SP centered dot and its correction. Read the native
 * Q6 bits directly. The byte pack/unpack identity is checked separately. */
static int32_t slab_dot(const uint8_t *block, const int8_t *x)
{
    int32_t dot = 0;
    for (int g=0; g<16; ++g,x+=16) {
        const tb_v8_q6_group q = tb_v8_q6_at(block,g,1.0f);
        int32_t group = 0;
        for (int j=0; j<16; ++j) {
            int low = (q.lo[j] >> q.lo_shift) & 15;
            int high = (q.hi[j] >> q.hi_shift) & 3;
            group += (low + 16*high - 32)*x[j];
        }
        dot += group*(int32_t)q.scale;
    }
    return dot;
}

static float packet_dot(const uint8_t *row, const q6_vector *v, int cols)
{
    float sum=0, ieee=0;
    for (int s=0; s<cols/256; ++s,row+=210) {
        int16_t scale;
        if (!t64_q6_scale_pack_le(row+208,&scale)) abort();
        int32_t dot=slab_dot(row,v->q.qs[s]);
        sum=t64_q6_scale_add(sum,dot,scale,v->alpha[s]);
        ieee += (float)dot*(v->q.d[s]*scale_of(row+208));
        if (!isfinite(sum) || bits_of(sum)!=bits_of(ieee)) abort();
        ++n_signed;
        n_negative += scale < 0;
        n_subnormal += scale && abs(scale)<1024;
    }
    return sum;
}

#ifdef TB_PACKET_FREE
static float observed_q6(const uint8_t *row, const float *in, int cols, int t, int i)
{
    if (!down_variant) return tb_v8_dot_q6(row,in,cols);
    if (!i) quantize(primary+t,in,cols);
    return packet_dot(row,primary+t,cols);
}
#else
static float observed_q6(const uint8_t *row, const float *in, int cols, int t, int i)
{
    if (!i) prepare_job(t,in,cols);
    const float fp=tb_v8_dot_q6(row,in,cols);
    const float code=packet_dot(row,primary+t,cols);
    const float residual=code+packet_dot(row,secondary+t,cols);
    const float rounded_fp=tb_v8_dot_q6(row,rounded[t],cols);
    if (cols==D) {
        if (t || i>=TB_VOCAB) abort();
        head[0][i]=fp;
        head[1][i]=rounded_fp;
        head[2][i]=code;
        head[3][i]=residual;
        return fp;
    }
    if (cols!=HIDDEN || i>=D) abort();
    down_stats[0]+=1;
    down_stats[1]+=fabs((double)fp-code);
    down_stats[2]+=fabs((double)rounded_fp-code);
    down_stats[3]+=fabs((double)fp-residual);
    down_stats[4]+=bits_of(fp)!=bits_of(code);
    down_stats[5]+=bits_of(rounded_fp)!=bits_of(code);
    return down_variant==0 ? fp : down_variant==1 ? code : down_variant==2 ? residual : rounded_fp;
}
#endif

/* PARITY_DRIVER */
#ifdef TB_PACKET_FREE
int main(int argc,char **argv)
{
    int p,prompt[128];
    if (argc!=3 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    down_variant=atoi(argv[2]);
    if (down_variant<0 || down_variant>1 || scanf("%d",&p)!=1 ||
        p<1 || p>=TB_CONTEXT) return 2;
    for (int i=0; i<p; ++i) if (scanf("%d",&prompt[i])!=1) return 3;
    memset(observed_routes,0xff,sizeof observed_routes);
    int token=tb_prompt_step(prompt,p);
    if (token<0 || position!=p) return 4;
    /* The ordinary last-query-only reader and the full route observer must
     * have bit-identical first logits and every live key/value. */
    fwrite(head[0],sizeof head[0],1,stdout);
    for (int layer=0; layer<LAYERS; ++layer)
        for (int h=0; h<KV_HEADS; ++h) {
            fwrite(keys[layer][h],sizeof keys[layer][h][0],p,stdout);
            fwrite(values[layer][h],sizeof values[layer][h][0],p,stdout);
        }
#ifndef TB_LAST_ONLY
    for (int i=0; i<TB_CONTEXT-p; ++i) {
        if (i) token=tb_step(token);
        if (token<0 || position!=p+i) return 5;
        char piece[96];
        int size=TB_IS_STOP(token) ? 0 : tb_piece(token,piece,sizeof piece);
        if (size<0) return 6;
        fwrite(&token,sizeof token,1,stdout);
        fwrite(&size,sizeof size,1,stdout);
        fwrite(piece,1,size,stdout);
        fwrite(observed_routes+(i ? position-1 : 0),sizeof observed_routes[0],i ? 1 : p,stdout);
        if (TB_IS_STOP(token)) break;
    }
#endif
    return ferror(stdout) ? 7 : 0;
}
#else
int main(int argc,char **argv)
{
    int p,n,inputs[128];
    if (argc!=3 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    down_variant=atoi(argv[2]);
    if (down_variant<0 || down_variant>3 || scanf("%d%d",&p,&n)!=2 ||
        p<1 || n<1 || p+n>TB_CONTEXT) return 2;
    for (int i=0; i<p+n-1; ++i) if (scanf("%d",&inputs[i])!=1) return 3;
    memset(observed_routes,0xff,sizeof observed_routes);
    for (int i=0; i<n; ++i) {
        int token=i ? tb_step(inputs[p+i-1]) : tb_prompt_step(inputs,p);
        if (token<0 || position!=p+i) return 4;
        fwrite(&token,sizeof token,1,stdout);
        fwrite(head,sizeof head,1,stdout);
    }
    fwrite(observed_routes,sizeof observed_routes[0],position,stdout);
    fwrite(observed_attn,sizeof observed_attn[0],position,stdout);
    for (int layer=0; layer<LAYERS; ++layer)
        for (int h=0; h<KV_HEADS; ++h) {
            fwrite(keys[layer][h],sizeof keys[layer][h][0],position,stdout);
            fwrite(values[layer][h],sizeof values[layer][h][0],position,stdout);
        }
    fwrite(down_stats,sizeof down_stats,1,stdout);
    uint64_t checks[3]={n_signed,n_negative,n_subnormal};
    fwrite(checks,sizeof checks,1,stdout);
    return ferror(stdout) ? 5 : 0;
}
#endif

/* Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2 */
