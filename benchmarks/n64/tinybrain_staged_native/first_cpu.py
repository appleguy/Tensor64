"""Schedule router command preparation under the preceding RSP job."""

import sys

from mixed_direct_build import edit


def option():
    if "--first-cpu-inline" in sys.argv:
        sys.argv.remove("--first-cpu-inline")
        if "--router-stage" in sys.argv:
            if "--rsp" not in sys.argv:
                raise ValueError("--router-stage needs --rsp")
            sys.argv.remove("--router-stage")
            import queue_rsp, router_stage
            queue_rsp.assemble_router = router_stage.assemble
            return router_stage.apply
        return inline_router
    if "--first-cpu" not in sys.argv:
        return lambda unit, data: data
    sys.argv.remove("--first-cpu")
    return apply


def inline_router(unit, data):
    """Combine router preparation with inlining the RSP page selection."""
    data = apply(unit, data)
    if unit.name != "packed_kernels.c":
        return data
    return edit(data, "static bool rt_code(",
                "static inline __attribute__((always_inline)) bool rt_code(")


def apply(unit, data):
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, """    uint32_t peak = 0;
    for (unsigned i = 0; i < 768; ++i) {
        uint32_t m = *(const rt_word *)(x + i) & 0x7fffffffu;
        if (!rt_valid(m)) return false;
        if (peak < m) peak = m;
    }
    *shift = rt_step(peak);
    float bias = rt_bias(*shift);
    for (unsigned i = 0; i < 768; ++i)
        act[i] = rt_quant(x[i], bias);
""", """    /* As in rt_pack_wide, test the upper limit once on the maximum.
     * Subtracting one excludes zero from the small nonzero check. */
    uint32_t peak0 = 0, peak1 = 0, peak2 = 0, peak3 = 0, small = 0;
    const rt_word *bits = (const rt_word *)x;
    for (unsigned i = 0; i < 768; i += 4) {
        const uint32_t m0 = bits[i] & 0x7fffffffu;
        const uint32_t m1 = bits[i + 1] & 0x7fffffffu;
        const uint32_t m2 = bits[i + 2] & 0x7fffffffu;
        const uint32_t m3 = bits[i + 3] & 0x7fffffffu;
        small |= m0 - 1u < 0x2d7fffffu;
        small |= m1 - 1u < 0x2d7fffffu;
        small |= m2 - 1u < 0x2d7fffffu;
        small |= m3 - 1u < 0x2d7fffffu;
        if (peak0 < m0) peak0 = m0;
        if (peak1 < m1) peak1 = m1;
        if (peak2 < m2) peak2 = m2;
        if (peak3 < m3) peak3 = m3;
    }
    const uint32_t top01 = peak0 > peak1 ? peak0 : peak1;
    const uint32_t top23 = peak2 > peak3 ? peak2 : peak3;
    const uint32_t peak = top01 > top23 ? top01 : top23;
    if (small || peak > 0x477fe000u) return false;
    *shift = rt_step(peak);
    const float bias = rt_bias(*shift);
    for (unsigned i = 0; i < 768; i += 4) {
        act[i] = rt_quant(x[i], bias);
        act[i + 1] = rt_quant(x[i + 1], bias);
        act[i + 2] = rt_quant(x[i + 2], bias);
        act[i + 3] = rt_quant(x[i + 3], bias);
    }
""")
    begin = data.index("enum tb_pk_rt_result tb_pk_router_scores(struct tb_pk_sp *sp,\n",
                       data.index("static bool rt_code("))
    end = data.index("\n#undef RT_MARK", begin)
    body = data[begin:end]
    body = edit(body, "    if (rt_have == x) rt_act = other;\n",
                "    const bool prepared = rt_have == x;\n    if (prepared) rt_act = other;\n")
    # The router only reads e00..e2f. Retain it across a prepared successor
    # on the same page with the same immutable matrix.
    body = edit(body, "    if (sp->loaded != CODE_ROUTER) {\n",
                """    static const struct tb_pk_router *step_owner;
    const bool reuse_steps = prepared && sp->loaded == CODE_ROUTER && step_owner == matrix;
    if (sp->loaded != CODE_ROUTER) {
""")
    body = edit(body, "    data_cache_hit_writeback(rt_act, sizeof rt_acts[0]);",
                "    if (!prepared) data_cache_hit_writeback(rt_act, sizeof rt_acts[0]);")
    body = edit(body, """        !transfer(0xe00, matrix->step, sizeof matrix->step, false))
        goto fault;
""", """        (!reuse_steps && !transfer(0xe00, matrix->step, sizeof matrix->step, false)))
        goto fault;
    step_owner = matrix;
""")
    body = edit(body, """    if (tb_pk_router_next &&
        rt_code(rt_act == rt_acts[0] ? rt_acts[1] : rt_acts[0], tb_pk_router_next, &rt_shift)) rt_have = tb_pk_router_next;
""", """    int16_t *const next_act = rt_act == rt_acts[0] ? rt_acts[1] : rt_acts[0];
    if (tb_pk_router_next &&
        rt_code(next_act, tb_pk_router_next, &rt_shift)) {
        data_cache_hit_writeback(next_act, sizeof rt_acts[0]);
        rt_have = tb_pk_router_next;
    }
""")
    body = edit(body, "    if (!transfer(0xe30, rt_out, sizeof rt_out, true))\n",
                """    /* Already joined: the mailbox at e30 can be returned directly. */
    *SP_DMA_SPADDR = 0xe30;
    *SP_DMA_RAMADDR = PhysicalAddr(rt_out);
    *SP_DMA_WRLEN = sizeof rt_out - 1u;
    if (!wait_sp(DMA_MASK, 0))
""")
    return data[:begin] + body + data[end:]


# Author — Codex GPT-6.2 Sol · 01a2cd0c-fa26-7232-9af5-dc53c40c7162
# Inline mode · t64-kernels-astra Codex GPT-6 · 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
