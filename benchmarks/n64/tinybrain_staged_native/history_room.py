"""--history-room lends idle K and V planes to decode attention bands.

Based on t64-sim's K/V layout. Use one expiry per borrowed band. The normal
landing, queue and release paths see a permanent address or NULL for the
duration of each token. Only the first opening uses the initial V pitch.
"""
from mixed_direct_build import edit

FIELDS = """    _Alignas(16) int8_t key[4][16][64][8];
    int8_t value[4][8][128][8];
"""
ARRAYS = "int8_t tb_keys[16][12][4][64][8], tb_values[12*4*8*128*8];"
PLANES = """
_Alignas(64) """ + ARRAYS + """
static unsigned v_pitch=32;
static inline int8_t *v_row(const struct tb_pk_kv *kv,unsigned k,unsigned i,unsigned pos)
{
    return tb_values+(((kv->layer*4+k)*8+i)*v_pitch+pos)*8;
}
void tb_kv_room(struct tb_pk_kv *rows,unsigned had,unsigned live)
{
    const unsigned pitch=live<=32 ? 32 : live<=64 ? 64 : 128;
    for (unsigned l=0;l<12;l++) rows[l].layer=l;
    if (had && pitch>v_pitch) {
        /* Grow towards higher addresses. Preserve source rows still to move. */
        for (unsigned row=12*4*8;row--;) {
            int8_t *dst=tb_values+row*pitch*8;
            memmove(dst,tb_values+row*v_pitch*8,had*8);
            data_cache_hit_writeback(dst,had*8);
        }
    }
    v_pitch=pitch;
}
"""
LOANS = """
extern """ + ARRAYS + """
extern unsigned vl_live(void);
enum {
    VL_KEYS=(sizeof tb_keys-sizeof tb_keys[0])/VL_BAND,
    VL_VALUES=(sizeof tb_values*3/4)/VL_BAND,
    VL_LOANS=VL_KEYS+VL_VALUES
};
_Static_assert(VL_LOANS%7 && RQ_BANDS<=65535,"history band order");
static struct { uint16_t band,until; } vl_loan[VL_LOANS];
static unsigned vl_count;

static bool vl_candidate(unsigned i)
{
    return !vl.home[i] && !jpk_by_index[i] && jvt_attn_keys[i].bytes==28672u;
}
static void vl_history(void)
{
    unsigned total=0,seen=0;
    for (unsigned i=VL_CLEAR;i<RQ_BANDS;i++) total+=vl_candidate(i);
    for (unsigned i=VL_CLEAR;i<RQ_BANDS && vl_count<VL_LOANS;i++) {
        if (!vl_candidate(i) || seen++*VL_LOANS/total<vl_count) continue;
        /* Disperse simultaneous evictions across the attention read order. */
        unsigned slot=vl_count*7%VL_LOANS;
        unsigned until;
        if (slot<VL_KEYS) {
            unsigned at=sizeof tb_keys-(slot+1)*VL_BAND;
            vl.home[i]=(uint8_t *)tb_keys+at;
            until=at/sizeof tb_keys[0]*8;
        } else {
            unsigned at=sizeof tb_values-(slot-VL_KEYS+1)*VL_BAND;
            vl.home[i]=(uint8_t *)tb_values+at;
            until=at>=sizeof tb_values/2 ? 64 : 32;
        }
        vl_loan[vl_count].band=i;
        vl_loan[vl_count++].until=until;
    }
}
static void vl_expire(void)
{
    unsigned live=vl_live();
    for (unsigned j=vl_count;j--;) {
        if (live<=vl_loan[j].until) continue;
        unsigned i=vl_loan[j].band;
        vl.home[i]=NULL;
        vl.ready[i]=false;
        vl_loan[j]=vl_loan[--vl_count];
    }
}
"""


def kernels(data):
    data = edit(data, '_Static_assert(sizeof(struct tb_pk_kv) == 69648, "c128 layer lease");', PLANES)
    data = edit(data, "&kv->key[k][pos / 8][0][pos % 8]", "&tb_keys[pos / 8][kv->layer][k][0][pos % 8]")
    data = edit(data, "kv->key[k][pos / 8], 512", "tb_keys[pos / 8][kv->layer][k], 512")
    store = "kv->value[k][i][pos][j] = "
    flush = "data_cache_hit_writeback(kv->value[k][i][pos & ~1u], 16);"
    if not data.count(store) or data.count(flush) != data.count(store):
        raise ValueError("history value writer moved")
    data = data.replace(store, "v_row(kv,k,i,pos)[j] = ")
    data = data.replace(flush, "data_cache_hit_writeback(v_row(kv,k,i,pos & ~1u),16);")
    data = edit(data, "const unsigned stride = av ? 1024 : 512;",
                "const unsigned stride = av ? v_pitch*8 : sizeof tb_keys[0];")
    return edit(data, "av ? (const void *)&kv->value[k] : (const void *)&kv->key[k];",
                "av ? (const void *)v_row(kv,k,0,0) : (const void *)tb_keys[0][kv->layer][k];")


def core(data):
    data = edit(data, "static bool kv_failed;", "static bool kv_failed;\n"
                "extern void tb_kv_room(struct tb_pk_kv *,unsigned,unsigned);")
    start = "        n = count < TILE ? count : TILE;\n"
    data = edit(data, start+"        tbmt_switch(EMBED);",
                start+"        tb_kv_room(kv_rows,position,position+n);\n        tbmt_switch(EMBED);")
    data = edit(data, "void *vl_memory(unsigned i,unsigned *bytes)\n{",
                "unsigned vl_live(void) { return position+1u; }\nvoid *vl_memory(unsigned i,unsigned *bytes)\n{")
    if "static uint8_t *opening_walk" in data:
        data = edit(data, "static uint8_t *opening_walk",
                    "extern "+ARRAYS+"\nstatic uint8_t *opening_walk")
        data = data.replace("kv_rows[l].key[k][0]", "tb_keys[0][l][k]")
        data = edit(data, "kv_rows[l].value[k][i][p]", "(tb_values+(((l*4+k)*8+i)*32+p)*8)")
        data = edit(data, "kv_rows[l].value[k][i]", "(tb_values+((l*4+k)*8+i)*32*8)")
    return data


def apply(unit, data):
    if unit.name == "native.c":
        data = edit(data, "static void vl_open(void)", LOANS+"static void vl_open(void)")
        data = edit(data, "vl.home[i]=place[taken++];\n    }", "vl.home[i]=place[taken++];\n    }\n    vl_history();")
        token = "static void vs_token(void)\n{\n    vl_open();\n"
        return edit(data, token, token+"    vl_expire();\n")
    fn = {"tinybrain.c": core, "packed_kernels.c": kernels}.get(unit.name)
    if not fn:
        return data
    if FIELDS not in data:
        raise ValueError("history declaration moved")
    return fn(data.replace(FIELDS, "    unsigned layer;\n"))


# t64-kernels-astra GPT-6 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
