#!/usr/bin/env python3
"""Apply the G3 e_step boundary to an already-staged pinned decoder.

This is intentionally fail-closed on source drift. It does not stage assets,
install a PI reader, or turn the legacy builder into a G3 ROM builder.
"""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: expected exactly one matching pinned decoder fragment')
    path.write_text(text.replace(old, new, 1))


def stage(root):
    core = root / 'benchmarks/n64/e2e_decoder_v1'
    h, c = core / 'e2e_core.h', core / 'e2e_core.c'
    # Check all fragments before writing anything, so drift cannot half-patch a stage.
    patches = [
        (h, '    e_mat emb;\n', '''    e_mat emb;
    /* Both fields must be configured together. The row callback fills a
     * caller-owned float vector and must serialize with the PI/SD scheduler. */
    bool (*g3_read_input)(void *ctx, unsigned token, float *out);
    void *g3_input_ctx;
    e_mat g3_head_a, g3_head_b;
'''),
        (c, 'static bool __attribute__((aligned(4096))) attention(',
         'static bool __attribute__((aligned(4096), noinline)) attention('),
        (c, '#include "../kernels/t64_kernels.h"\n', '#include "../kernels/t64_kernels.h"\n#include "g3_rank_head.h"\n'),
        (c, '''        for (unsigned c = 0; c < E_D; c++) {
            float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;
            s->x[c] = (float)e_code(&m->emb, token, c) * sc;
        }
''', '''        if (m->g3_read_input) {
            if (!m->g3_read_input(m->g3_input_ctx, token, s->x)) return -1;
        } else {
            for (unsigned c = 0; c < E_D; c++) {
                float sc = (float)e_scale_q15(&m->emb, token, c / 64) / 32768.0f;
                s->x[c] = (float)e_code(&m->emb, token, c) * sc;
            }
        }
'''),
        (c, '        TICK(s, S_HEAD, ok = be->gemv(be->ctx ? be->ctx : s, &m->emb, q, s->q6));\n', '''        if (m->g3_read_input) {
            int best = -1;
            float rank[G3_HEAD_RANK];
            TICK(s, S_HEAD, best = g3_rank_head(be, s, &m->g3_head_a, &m->g3_head_b,
                                               q, s->q6, rank, s->logits));
            return best;
        }
        TICK(s, S_HEAD, ok = be->gemv(be->ctx ? be->ctx : s, &m->emb, q, s->q6));
'''),
    ]
    for path, old, _ in patches:
        if path.read_text().count(old) != 1:
            raise ValueError(f'{path}: expected exactly one matching pinned decoder fragment')
    for path, old, new in patches:
        replace_once(path, old, new)
    shutil.copyfile(HERE / 'rank_head.h', core / 'g3_rank_head.h')
    replace_once(core / 'g3_rank_head.h', '#include "t64_kernels.h"', '#include "../kernels/t64_kernels.h"')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged_source', type=Path)
    stage(parser.parse_args().staged_source)
