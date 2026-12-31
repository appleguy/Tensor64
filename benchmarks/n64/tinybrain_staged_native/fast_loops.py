"""Faster CPU loops for a token: input codes, norms and the expert sum (fast_loops.h).

joint_wave_build.py --fast-loops applies this. All but the Q8 input codes keep their
bits; those use a reciprocal in place of a division. Norm weights are turned to native
byte order once, in their retained copy.
"""
from pathlib import Path

from mixed_direct_build import edit

HEADER = (Path(__file__).resolve().parent / "fast_loops.h").read_text()


def cut(data, begin, end, new):
    """Replace from `begin` up to `end`, both of which occur once after it."""
    if data.count(begin) != 1:
        raise ValueError(f"moved: {begin[:60]!r}")
    at = data.index(begin)
    return data[:at] + new + data[data.index(end, at):]


def kernels(data):
    data = edit(data, "static bool prepare_q8(struct tb_pk_input *input, enum tb_pk_format format, const float *x)\n{\n",
                HEADER + "static bool prepare_q8(struct tb_pk_input *input, enum tb_pk_format format, const float *x)\n{\n")
    data = cut(data, "        uint32_t peak_bits = 0;\n        for (unsigned c = 0; c < 32; ++c) {", "    }\n#ifndef TB_PK_HOST_TEST\n    data_cache_hit_writeback(input->act.q8.code",
               "        if (!fl_prepare_q8(input->act.q8.code[g / 8] + (g % 8) * 32, &input->act.q8.scale[g], x, limit))\n"
               "            return false;\n")
    return edit(data, """    if (!vector || !tb_pk_band_bytes(format, cols, TB_PK_LANES))
        return false;
    for (unsigned slab = 0; slab < cols / 256; ++slab) {
        uint32_t peak = 0;
""", """    if (!vector || !tb_pk_band_bytes(format, cols, TB_PK_LANES))
        return false;
    if (format == TB_PK_Q4 || format == TB_PK_Q6_HALF) {
        for (unsigned slab = 0; slab < cols / 256; ++slab) {
            const float *x = vector + 256 * slab;
            float *alpha = &prepared->alpha[slab];
            prepared->fixed[slab] = false;
            if (!(format == TB_PK_Q4 ? fl_prepare_q4(prepared->act.q4[slab], alpha, x) :
                  fl_prepare_q6(prepared->act.q6[slab].code, prepared->act.q6[slab].correction, alpha, x)))
                return false;
        }
        prepared->format = format;
        prepared->cols = cols;
        return true;
    }
    for (unsigned slab = 0; slab < cols / 256; ++slab) {
        uint32_t peak = 0;
""")


def core(data):
    data = edit(data, "static int norm(uint32_t offset, int count) {\n", HEADER + """extern void data_cache_hit_writeback(volatile const void *, unsigned long);
static bool norm_native[2*LAYERS+1];
_Static_assert(D % 4 == 0 && __builtin_offsetof(struct token_state, x) % 16 == 0, "norm output lines");
static int norm(uint32_t offset, int count, int id) {
""")
    data = edit(data, "    if (!weights) return fail(\"dense norm\");\n", """    if (!weights) return fail("dense norm");
    if (weights == buffer || !norm_native[id]) {
        fl_swap((uint8_t *)weights, D);
        if (weights != buffer) data_cache_hit_writeback(weights, D * 4);
        norm_native[id] = weights != buffer;
    }
""")
    data = edit(data, """        for (int i = 0; i < D; ++i)
            tile[t].x[i] = state[i] * inv * from_bits(u32(weights + i * 4));
""", "        fl_norm(state, (const float *)weights, tile[t].x, D, inv);\n")
    data = edit(data, "norm(l->attn_norm, count)", "norm(l->attn_norm, count, 2 * layer)")
    data = edit(data, "norm(l->ffn_norm, count)", "norm(l->ffn_norm, count, 2 * layer + 1)")
    data = edit(data, "norm(final_norm, 1)", "norm(final_norm, 1, 2 * LAYERS)")
    return edit(data, """        for (int i = 0; i < D; ++i) {
            float sum = 0;
            for (int r = 0; r < SELECTED; ++r)
                sum += s->ffn.prob[r] * s->ffn.result[r][i];
            s->residual[i] += sum;
        }
""", "        fl_combine(s->residual, s->ffn.result[0], s->ffn.prob, D);\n")


def apply(unit, data):
    part = {"packed_kernels.c": kernels, "tinybrain.c": core}.get(unit.name)
    return part(data) if part else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
