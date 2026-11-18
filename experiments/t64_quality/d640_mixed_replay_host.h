/* Included only by the staged native replay, after its read_file / rd32be. */
#include "d640_mixed_group_reference.c"

_Static_assert(E_D==640 && E_F==576 && E_CTX==256 && E_VOCAB==8192 &&
               X5V6_G==5 && X5V6_R==2 && X5V6_MOE_E==10 &&
               X5V6_MOE_EXPERT==512, "wrong D640 host geometry");

extern int t64_i3_q15_gemv(const uint8_t *, size_t, unsigned, unsigned,
                           const int16_t *, int32_t *);
static const uint8_t *host_expert[E_LAYERS];
static size_t packed_len[E_LAYERS][E_NMAT];

static void host_floats(void *dst, const uint8_t *src, size_t n) {
    for (size_t i=0; i<n; ++i) {
        uint32_t u=rd32be(src+4*i);
        memcpy((uint8_t *)dst+4*i,&u,4);
    }
}

static bool host_bank(e_model *m, const char *dir, const uint8_t *b, size_t n,
                      bool legacy) {
    if (n<64 || memcmp(b,"T64X5R01",8) || rd32be(b+8)!=5 || rd32be(b+12))
        return false;
    void *dst[5]={NULL,NULL,m->final_norm,&m->rope_cos,&m->rope_sin};
    size_t elems[5]={0,0,E_D,E_CTX*32,E_CTX*32};
    size_t next=64;
    for (unsigned i=0; i<5; ++i) {
        size_t off=rd32be(b+16+8*i), len=rd32be(b+20+8*i);
        if (off!=next || len!=4*elems[i] || off>n || len>n-off) return false;
        if (len) host_floats(dst[i],b+off,elems[i]);
        next+=len;
    }
    if (next!=n) return false;

    m->n_layers=E_LAYERS; m->n_groups=X5V6_G;
    for (unsigned g=0; g<X5V6_G; ++g) {
        size_t bytes;
        char path[4096];
        if (snprintf(path,sizeof path,"%s/x5v6_core_%u.bin",dir,g)>=(int)sizeof path)
            return false;
        uint8_t *data=read_file(path,&bytes);
        if (!data || bytes<64) return false;
        if (legacy) {
            if (memcmp(data,"T64MOE01",8)) return false;
            /* Both wires have identical header fields and placement when
             * no masks are set; normalize only the in-memory header. */
            for (unsigned i=48;i<64;++i) if (data[i]) return false;
            memcpy(data,"T64MOE31",8);
        }
        mixed_layer layers[2];
        if (!t64_d640_mixed_group(data,bytes,layers)) return false;
        m->loops_per_group[g]=X5V6_R;
        for (unsigned l=0;l<2;++l) {
            unsigned layer=2*g+l;
            for (unsigned i=0;i<E_NMAT;++i) {
                const mixed_matrix *a=&layers[l].matrix[i];
                m->w[layer][i]=(e_mat){a->rows,a->cols,data+a->code_off,data+a->scale_off};
                if (a->bits==3) packed_len[layer][i]=a->code_bytes+a->scale_bytes;
            }
            const uint8_t *tail=data+layers[l].tail_off;
            host_floats(m->attn_norm[layer],tail,E_D);
            host_floats(m->ffn_norm[layer],tail+4*E_D,E_D);
            host_floats(m->step_embed[4*g+l],tail+8*E_D,E_D);
            host_floats(m->step_embed[4*g+2+l],tail+12*E_D,E_D);
            host_expert[layer]=data+layers[l].expert_off;
        }
    }
    return true;
}

static const e_model *host_model;
static unsigned packed_calls;
static bool host_gemv(void *ctx, const e_mat *w, const e_quant *q, int32_t *out) {
    for (unsigned l=0;l<E_LAYERS;++l)
        for (unsigned i=0;i<E_NMAT;++i)
            if (w==&host_model->w[l][i] && packed_len[l][i]) {
                ++packed_calls;
                return t64_i3_q15_gemv(w->codes,packed_len[l][i],w->rows,w->cols,q->act,out);
            }
    return e_cpu_backend.gemv(ctx,w,q,out);
}
