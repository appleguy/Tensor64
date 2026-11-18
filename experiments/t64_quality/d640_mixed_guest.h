/* Private guest staging companion. T64M31P1 uses paired RSP INT4 in unmasked
 * spans, dense INT3 in masked spans, and legacy BE scales for both. */
#include "d640_mixed_group_reference.c"
#include "dense_int3_q15_reference.c"

_Static_assert(E_D==640 && E_F==576 && X5_GROUPS==5 &&
               LAYERS_PER_GROUP==2 && LOOPS_PER_GROUP==2 &&
               X5V6_MOE_E==10 && X5V6_MOE_EXPERT==512 && !X5V6_FFN_DATA_PAD,
               "wrong mixed guest profile");

static uint8_t guest_packed[E_LAYERS];
static unsigned guest_packed_calls;

static bool mixed_directory(core_image *im, uint8_t hdr[64]) {
    if (memcmp(hdr,"T64M31P1",8)) return false;
    uint32_t gap=rd32be(hdr+56), shared1=rd32be(hdr+32), expert1=rd32be(hdr+40);
    if ((gap&63) || gap>shared1 || gap>expert1 || gap>=im->file_bytes) return false;
    /* Validate the canonical layout in gap-free coordinates, then restore
     * the real offsets. No loader ever reads alignment-hole bytes. */
    uint32_t adjusted[2]={shared1-gap,expert1-gap};
    for (unsigned i=0;i<2;++i) {
        uint32_t v=adjusted[i];
        uint8_t *at=hdr+32+8*i;
        at[0]=v>>24; at[1]=v>>16; at[2]=v>>8; at[3]=v;
    }
    memset(hdr+56,0,4);
    memcpy(hdr,"T64MOE31",8);
    mixed_layer desc[2];
    /* The shared wire parser reads only the 64-byte directory; the size
     * argument is the full DragonFS file extent for bounds validation. */
    if (!t64_d640_mixed_group(hdr,im->file_bytes-gap,desc)) return false;
    for (unsigned l=0;l<2;++l) {
        const uint8_t *entry=hdr+16+16*l;
        im->layer_off[l]=rd32be(entry)+(l==1 ? gap : 0);
        im->layer_bytes[l]=rd32be(entry+4);
        im->expert_off[l]=desc[l].expert_off+(l==1 ? gap : 0);
        im->expert_bytes[l]=EXP_BYTES;
        im->packed_mask[l]=rd32be(hdr+48+4*l);
    }
    return true;
}

static bool mixed_mapped(const e_mat *m) {
    for (unsigned l=0;l<E_LAYERS;++l)
        for (unsigned k=0;k<E_NMAT;++k)
            if (m==&model.w[l][k]) return !!(guest_packed[l] & (1u<<k));
    return false;
}

static bool mixed_cpu_gemv(const e_mat *m, const e_quant *q, int32_t *out) {
    size_t tiles=(size_t)(m->rows/8)*(m->cols/64);
    if (!t64_i3_q15_gemv(m->codes,tiles*194,m->rows,m->cols,q->act,out)) return false;
    ++guest_packed_calls;
    return true;
}
