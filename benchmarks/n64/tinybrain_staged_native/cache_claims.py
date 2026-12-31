"""--claim-lines: fewer cache operations around the RSP's results, for CPU time (same sums).

The CPU claims an output line it is about to fill instead of reading it from RDRAM (cache op 0x0d,
as fl_norm does). A Q6 job clears only the two lines of each result that the RSP writes, once, and its
input goes to RDRAM once when it is prepared, not again for each of its bands.
Study: t64-kernels' cpu-time/RESULT.md, sections 4 and 7.
"""
from mixed_direct_build import edit

CLEAR = """/* The RSP writes the first 32 of each 96 bytes; the CPU never writes there and reads only after the job. */
static inline void q6d_clear(unsigned slab)
{
    for (unsigned i = 0; i < 8; ++i) {
        void *at = &strip_raw[slab][i];
        __asm__ volatile("cache 0x11,0(%0)\\n\\tcache 0x11,16(%0)" :: "r"(at) : "memory");
    }
}
_Static_assert(sizeof strip_raw[0][0] == 96 && STRIP_RAW_BYTES == 32, "two lines hold a result");
"""


def apply(unit, data):
    """After quick_folds."""
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, """    for (unsigned r=0;r<64;r+=4) {
        const float a=(float)sum[r], b=(float)sum[r+1], c=(float)sum[r+2], d=(float)sum[r+3];
        out[r]=a*scale;""", """    const bool whole=!((uintptr_t)out&15);
    for (unsigned r=0;r<64;r+=4) {
        const float a=(float)sum[r], b=(float)sum[r+1], c=(float)sum[r+2], d=(float)sum[r+3];
        if (whole) fl_claim(out+r);
        out[r]=a*scale;""")
    data = edit(data, "/* q6d_fold() with two lanes per load;", CLEAR + "/* q6d_fold() with two lanes per load;")
    a = data.index("bool tb_pk_project_q6_down(struct tb_pk_sp *sp, const struct tb_pk_input *input,\n")
    b = data.index("\n}\n", a) + 3
    body = data[a:b]
    for slab, count in ((0, 2), (1, 1)):
        old = f"data_cache_hit_writeback_invalidate(strip_raw[{slab}], 8 * STRIP_RAW_STRIDE);"
        if body.count(old) != count:
            raise ValueError(f"slab {slab}: {body.count(old)} clears")
        body = body.replace(old, f"q6d_clear({slab});")
    body = edit(body, "        data_cache_hit_writeback(act, JPD_STRIP_ACTIVATION_BYTES);\n", "")
    body = edit(body, "            memset(out, 0, 64 * sizeof *out);\n", """            if (!((uintptr_t)out & 15))
                for (unsigned i = 0; i < 64; i += 4) {
                    fl_claim(out + i);
                    out[i] = out[i + 1] = out[i + 2] = out[i + 3] = 0.0f;
                }
            else
                memset(out, 0, 64 * sizeof *out);
""")
    data = data[:a] + body + data[b:]
    a = data.index("static void q6d_fold(")
    b = data.index("\n}\n", a) + 3
    data = data[:a] + edit(data[a:b], "        data_cache_hit_invalidate(words, STRIP_RAW_BYTES);\n", "") + data[b:]
    return data


def inputs(unit, data):
    """Last of the kernel edits: an input reaches RDRAM where it is made, not at the start of its jobs."""
    if unit.name != "packed_kernels.c":
        return data
    data = edit(data, "                return false;\n        }\n        prepared->format = format;\n",
                "                return false;\n"
                "            if (format == TB_PK_Q4) data_cache_hit_writeback(prepared->act.q4[slab], TB_PK_Q4_ACT);\n"
                "            else data_cache_hit_writeback(&prepared->act.q6[slab], JPD_STRIP_ACTIVATION_BYTES);\n"
                "        }\n        prepared->format = format;\n")
    line = "    if (!fl_prepare_q4(to->act.q4[slab], &to->alpha[slab], x + 256 * slab)) return false;\n"
    data = edit(data, line, line + "    data_cache_hit_writeback(to->act.q4[slab], TB_PK_Q4_ACT);\n")
    a = data.index("int tb_pk_q4o_start(struct tb_pk_sp *sp,const struct tb_pk_input *input,const void *packet,\n")
    b = data.index("\n}\n", a)
    data = data[:a] + edit(data[a:b], "        data_cache_hit_writeback(input->act.q4,slabs*TB_PK_Q4_ACT);\n", "") + data[b:]
    for name in ("x", "y"):         # --pair-q4
        line = f"    data_cache_hit_writeback({name}->act.q4,slabs*TB_PK_Q4_ACT);\n"
        if "tb_pk_qp_start(" in data:
            data = edit(data, line, "")
    return edit(data, "        data_cache_hit_writeback(input->act.q8.code,sizeof input->act.q8.code);\n", "")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
