/* Opt-in guest-only pipelined attention. Each head's key output has its own
 * cache-line-aligned raw slice; the value outputs use separate buffers so the
 * CPU never races a later key DMA. FP operations preserve the scalar order. */
#include <math.h>
static uint16_t g3_val_first[E_NH * E_HD * 2] __attribute__((aligned(64)));
/* Head slices: K raw 512 B, V half 256 B, wcodes 512 B. */
_Static_assert(E_NH==8 && E_CTX==256 && E_HD==64, "head runahead ABI");
_Static_assert((E_CTX*2u)%64u==0 && (E_HD*2u)%64u==0, "DMA/cache slice alignment");
_Static_assert(__alignof__(e_state)>=64 &&
               __builtin_offsetof(e_state,wcodes)%64u==0, "wcode head cache-line ownership");

static rspq_syncpoint_t g3_key_submit(e_state *s, unsigned l, unsigned h) {
    for (unsigned half=0; half<2; half++)
        rspq_write(kv_overlay, 0, w7_phys24(s->kc[l][h/4]+half*128*E_HD),
                   w7_phys24(s->qcodes+h*E_HD),
                   w7_phys24(raw+h*E_CTX*2+half*128*2), 128);
    return w7_sp_new();
}

static bool g3_attention_pipeline(void *ctx, void *state_ptr, unsigned l) {
    (void)ctx;
    e_state *s = state_ptr;
    if (E_CTX != 256 || s->pos >= E_CTX) return false;
    unsigned n=s->pos+1;
    rspq_syncpoint_t key[E_NH];
    uint64_t wait_ticks=0;
    /* Queue K for independent heads before consuming any K result.
     * Each K command owns raw[h*512:(h+1)*512] until its fence. */
    for (unsigned ahead=0; ahead<4u; ahead++)
        key[ahead]=g3_key_submit(s,l,ahead);
    for (unsigned h=0; h<E_NH; h++) {
        if (!G3_ATTN_SP_WAIT(key[h],&wait_ticks)) return false;
        /* Invalidate exactly this head's 512-B slice, not the next
         * in-flight head's slice. Both ends are cache-line aligned. */
        kernel_cache_inv(raw+h*E_CTX*2,E_CTX*2u);
        unpack_dots(raw+h*E_CTX*2,E_CTX,s->kdots+h*E_CTX);
        if (h+4u<E_NH)
            key[h+4u]=g3_key_submit(s,l,h+4u);
        const float *ks=s->ks[l][h/4], *vs=s->vs[l][h/4];
        float sc[E_CTX], mxs=-3.402823466e+38f;
        for (unsigned t=0; t<n; t++) {
            float v=(float)s->kdots[h*E_CTX+t]*s->qscale[h];
            v=v*ks[t]; v=v*0.125f;
            sc[t]=v; if (v>mxs) mxs=v;
        }
        float sum=0.0f;
        for (unsigned t=0; t<n; t++) { sc[t]=e_expf(sc[t]-mxs); sum=sum+sc[t]; }
        float maxw=0.0f;
        for (unsigned t=0; t<n; t++) { float w=(sc[t]/sum)*vs[t]; sc[t]=w; if (w>maxw) maxw=w; }
        float ws=maxw/32767.0f;
        if (ws<1e-12f) ws=1e-12f;
        s->wscale[h]=ws;
        for (unsigned t=0; t<E_CTX; t++) {
            long c=0;
            if (t<n) { c=lrintf(sc[t]/ws); if (c<0) c=0; if (c>32767) c=32767; }
            s->wcodes[h*E_CTX+t]=(int16_t)c;
        }
        kernel_cache_wb(s->wcodes+h*E_CTX,E_CTX*sizeof(s->wcodes[0]));
        for (unsigned half=0; half<2; half++)
            rspq_write(kv_overlay, 1, w7_phys24(s->vc[l][h/4]+half*128*E_HD),
                       w7_phys24(s->wcodes+h*E_CTX+half*128),
                       w7_phys24((half?g3_val_second:g3_val_first)+h*E_HD*2), 128);
        rspq_flush();
    }
    rspq_syncpoint_t done=w7_sp_new();
    if (!G3_ATTN_SP_WAIT(done,&wait_ticks)) return false;
    kernel_cache_inv(g3_val_first,sizeof g3_val_first);
    kernel_cache_inv(g3_val_second,sizeof g3_val_second);
    for (unsigned h=0; h<E_NH; h++) {
        int32_t second[E_HD];
        unpack_dots(g3_val_first+h*E_HD*2,E_HD,s->vdots+h*E_HD);
        unpack_dots(g3_val_second+h*E_HD*2,E_HD,second);
        for (unsigned d=0; d<E_HD; d++) {
            int64_t sum=(int64_t)s->vdots[h*E_HD+d]+second[d];
            if (sum<INT32_MIN || sum>INT32_MAX) return false;
            s->vdots[h*E_HD+d]=(int32_t)sum;
        }
    }
    return true;
}
