"""Four K or four AV projections per RSP launch, on the history-room layout."""
from mixed_direct_build import edit

# The RSP keeps its fixed operand/result-group pitches and uses the guest history strides.
# The group owns the existing flow buffers until all four transfers complete.
GROUP = """
static bool att_group(const struct tb_pk_kv *kv, unsigned live, bool av,
                      const int16_t *q, struct tb_att_result (*raw)[3])
{
    const unsigned blocks = (live + 7) / 8;
    const unsigned tiles = av ? 8 : blocks, depth = av ? blocks * 8 : 64;
    const void *data = av ? (const void *)v_row(kv,0,0,0) : (const void *)tb_keys[0][kv->layer][0];
    if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED)) return false;
    if (av) {
        for (unsigned k = 0; k < 4; ++k)
            data_cache_hit_writeback(flow_weight[k], 6 * depth);
        data_cache_hit_writeback_invalidate(flow_value, sizeof flow_value);
    } else {
        data_cache_hit_writeback(q, 4 * 3 * 64 * sizeof *q);
        for (unsigned k = 0; k < 4; ++k)
            data_cache_hit_writeback_invalidate(flow_score[k], tiles * 96);
    }
    SP_DMEM[CONFIG / 4] = PhysicalAddr(q);
    SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(data);
    SP_DMEM[CONFIG / 4 + 2] = PhysicalAddr(raw);
    SP_DMEM[CONFIG / 4 + 3] = tiles;
    SP_DMEM[CONFIG / 4 + 4] = depth;
    SP_DMEM[CONFIG / 4 + 5] = av ? 1024 : 512;
    SP_DMEM[CONFIG / 4 + 6] = av ? 0xc00 : 0x200;
    SP_DMEM[CONFIG / 4 + 7] = av ? 0xc00 : 0x800;
    SP_DMEM[CONFIG / 4 + 8] = av ? v_pitch*8 : sizeof tb_keys[0];
    SP_DMEM[CONFIG / 4 + 9] = av ? v_pitch*8*8 : sizeof tb_keys[0][0][0];
    start_tile(0);
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done)) return false;
    if (av)
        data_cache_hit_invalidate(flow_value, sizeof flow_value);
    else
        for (unsigned k = 0; k < 4; ++k)
            data_cache_hit_invalidate(flow_score[k], tiles * 96);
    return true;
}
"""

def apply(data):
    data = edit(data, "struct tb_att_result { uint16_t lo[8], hi[8]; };",
                "struct tb_att_result { int32_t words[8]; };")
    data = edit(data, "static _Alignas(16) int16_t att_operand[3 * 128];\n"
                "static _Alignas(16) struct tb_att_result att_raw[16][3];\n", "")
    data = edit(data, "    return 65536 * (int32_t)signed_half(r->hi[i % 8]) + r->lo[i % 8];",
                "    return r->words[i % 8];")
    i = data.index("/* One launch shares the K or V plane")
    j = data.index("static void att_weigh(", i)
    data = data[:i] + data[j:]
    i = data.index("static bool flow_code(")
    data = data[:i] + GROUP + data[i:]
    data = edit(data, """    for (unsigned k = 0; k < 4; ++k, q += 3 * 64)
        if (!att_launch(kv, k, live, false, q, flow_score[k])) return false;
    return true;""", """    return att_group(kv, live, false, q, flow_score[0]);""")
    data = edit(data, """    for (unsigned k = 0; k < 4; ++k)
        if (!att_launch(kv, k, live, true, flow_weight[k], flow_value[k])) return false;
    return true;""", """    return att_group(kv, live, true, flow_weight[0], flow_value[0]);""")
    i = data.index("    for (unsigned h", data.index("void tb_pk_flow_out("))
    j = data.index("\n}", i)
    data = data[:i] + """    for (unsigned h = 0; h < 3; ++h, out += 64) {
        const float scale = flow_scale[k][h];
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned n = 0; n < 8; ++n)
                out[i * 8 + n] = (float)flow_value[k][i][h].words[n] * scale;
    }""" + data[j:]
    # The single-position caller already has all 12 quantized queries.
    i = data.index("bool tb_pk_attend(", data.index("bool tb_pk_kv_quarter("))
    i = data.index("#ifndef TB_PK_HOST_TEST", i)
    j = data.index("fault:", i)
    return data[:i] + """    if (!tb_pk_flow_scores(sp, kv, live, q)) goto fault;
    for (unsigned k = 0; k < 4; ++k)
        tb_pk_flow_weigh(kv, k, live, scale + 3 * k, softmax);
    if (!tb_pk_flow_values(sp, kv, live)) goto fault;
    for (unsigned k = 0; k < 4; ++k)
        tb_pk_flow_out(k, out + 3 * 64 * k);
    return true;
""" + data[j:]

# Author — Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670
