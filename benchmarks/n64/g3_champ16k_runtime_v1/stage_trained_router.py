"""Opt-in trained router hooks in the staged G3 decoder, fail closed on drift."""
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent

def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: expected one trained-router hook: {old[:80]!r}')
    path.write_text(text.replace(old, new, 1))

def stage(root):
    core = root / 'benchmarks/n64/e2e_decoder_v1'
    h, c = core/'e2e_core.h', core/'e2e_core.c'
    shutil.copyfile(HERE/'trained_router.h', core/'g3_trained_router.h')
    replace(h, '    e_mat g3_head_a, g3_head_b;\n',
            '    e_mat g3_head_a, g3_head_b;\n    const float *g3_router_asset;\n')
    replace(h, '    uint8_t moe_current[E_LAYERS], moe_next[E_LAYERS];\n',
            '    uint8_t moe_current[E_LAYERS], moe_next[E_LAYERS];\n    float g3_gate_current[E_LAYERS], g3_gate_next[E_LAYERS], g3_shared[E_D];\n')
    replace(c, '#include "g3_rank_head.h"\n', '#include "g3_rank_head.h"\n#include "g3_trained_router.h"\n')
    replace(c, '    memcpy(s->moe_current, s->moe_next, E_LAYERS);\n', '''    if (m->g3_router_asset && s->pos == 0) {
        float tmp[E_D];
        if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                              m->g3_router_asset,true,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;
        if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,0,s->moe_next,E_LAYERS);
    }
    memcpy(s->moe_current, s->moe_next, E_LAYERS);
    if (m->g3_router_asset) memcpy(s->g3_gate_current,s->g3_gate_next,sizeof s->g3_gate_current);
''')
    old = '''            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));
            /* The next token's routes are derived'''
    new = '''            if (m->g3_router_asset) memcpy(s->g3_shared,s->down,sizeof s->g3_shared);
            else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));
            /* The next token's routes are derived'''
    replace(c, old, new)
    old = '''                if (be->moe_route_defer) {
                    if (!be->moe_route_defer(be->ctx, s->pos + 1u, s->x, s->moe_next)) return -1;
                } else {'''
    new = '''                if (m->g3_router_asset) {
                    float src[E_D], tmp[E_D];
                    for (unsigned d=0;d<E_D;++d) src[d]=s->x[d]+s->g3_shared[d];
                    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                                          src,false,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;
                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);
                } else if (be->moe_route_defer) {
                    if (!be->moe_route_defer(be->ctx, s->pos + 1u, s->x, s->moe_next)) return -1;
                } else {'''
    if old in c.read_text():
        replace(c,old,new)
    else:
        old_sync = '''                if (!x5v6_moe_routes(s->x, E_LAYERS, X5V6_MOE_E, s->moe_next)) return -1;
                if (be->moe_routes_ready)
                    be->moe_routes_ready(be->ctx, s->pos + 1u, s->moe_next, E_LAYERS);'''
        new_sync = '''                if (m->g3_router_asset) {
                    float src[E_D], tmp[E_D];
                    for (unsigned d=0;d<E_D;++d) src[d]=s->x[d]+s->g3_shared[d];
                    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                                          src,false,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;
                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);
                } else {
''' + old_sync + '''
                }'''
        replace(c,old_sync,new_sync)
    old = '''            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;
            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'''
    new = '''            if (!linear(s, be, &EX[2], s->ff, s->down)) return -1;
            if (m->g3_router_asset) {
                TICK(s, S_ACT, for (unsigned d=0;d<E_D;++d) {
                    float routed=s->down[d]*s->g3_gate_current[layer];
                    float ffn=s->g3_shared[d]+routed;
                    s->x[d]=s->x[d]+ffn;
                });
            } else TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'''
    replace(c,old,new)
