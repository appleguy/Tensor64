#include "activation.h"

extern unsigned tbqt_new, tbqt_audit;
static _Alignas(16) struct {
    uint32_t lo[4];
    struct tb_pk_input data;
    uint32_t hi[4];
} ap_plane;

static const shape qt_cases[] = {
    {"gup4",64,3,2,false}, {"dn4",64,2,1,false}, {"dn6",64,2,1,true},
    {"head104",104,3,1,true}, {"tail72",72,3,1,true}, {"q4",64,3,1,false}
};

#ifdef TB_PK_N64_CHECK
static struct {
    unsigned arm, asp, raw, drain;
} extra[24];
#else
static unsigned host_dots;
#endif

/* Compare directly against the donor quantizer's sequential codes and
 * signed sums, independent of either indexing implementation. */
static unsigned qt_check_input(shape p, const struct tb_pk_input *a)
{
    unsigned bad = a->cols != p.slabs*256 || a->format != (p.q6 ? TB_PK_Q6_HALF : TB_PK_Q4);
    for (unsigned b=0; b<p.slabs; ++b) {
        bad += bits(a->alpha[b]) != bits(alpha[b]) || a->fixed[b];
        if (!p.q6) {
            bad += memcmp(a->act.q4[b], &acts4[b], sizeof acts4[b]) != 0;
            continue;
        }
        for (unsigned j=0; j<256; ++j) {
            unsigned k = tbqt_new ? (j & ~15u) + (j%8)*2 + (j%16)/8 : j;
            bad += a->act.q6[b].code[j] != acts6[b].code[k];
        }
        bad += memcmp(a->act.q6[b].correction, acts6[b].correction, 32) != 0;
    }
    return bad;
}

static bool qt_preflight(const uint8_t *packet, unsigned bytes, unsigned rows)
{
    const shape p = current;
    struct tb_pk_input *a = &ap_plane.data;
    prepare(p);
    if (qt_check_input(p, &prepared)) return false;
    memset(&ap_plane, 0xa5, sizeof ap_plane);
    const unsigned old = sp.loaded;
#ifdef TB_PK_N64_CHECK
    const unsigned stamp = tbpt_count();
#endif
    enum tb_pk_ap_result rc = tb_pk_prepare_rsp(&sp, a, prepared.format, inputs[0], prepared.cols);
#ifdef TB_PK_N64_CHECK
    extra[used-1].asp = tbpt_count()-stamp;
#endif
    if (rc != TB_PK_AP_RSP || sp.failed || sp.loaded != old || qt_check_input(p,a))
        return false;
    for (unsigned j=0; j<4; ++j)
        if (ap_plane.lo[j] != 0xa5a5a5a5u || ap_plane.hi[j] != 0xa5a5a5a5u) return false;
    /* Consume the independently prepared AP bytes with the low image
     * still resident. Check all raw words outside the timing series. */
    for (unsigned j=0;j<TB_PK_MAX_ROWS;++j) result.output[j]=from_bits(poison_word);
    audit_tiles = raw_errors = 0;
    tbqt_audit = 1;
    bool ok = tb_pk_project(&sp, a, packet, bytes, rows, result.output);
    tbqt_audit = 0;
    if (!ok || sp.failed || sp.loaded != old || audit_tiles != tile_count(p) || raw_errors)
        return false;
    unsigned words = audit_tiles*(p.q6 ? 8u : 16u);
#ifdef TB_PK_N64_CHECK
    extra[used-1].raw = words;
    extra[used-1].arm = tbqt_new;
#else
    host_dots += words;
#endif
    return true;
}
