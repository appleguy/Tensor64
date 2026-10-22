#!/usr/bin/env python3
"""Diagnostic-only X5v6 A2 builder; never changes production builder or N64 device.
Adds a second (polling) ring_steady and independent stage + DMA-slot receipts.
This module monkeypatches staging in-process, no canonical/repo source mutations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import build_heldout_x5_v6 as b
from scripts import x5v6_moe as moe

BASE_STAGED=b.staged_source
BASE_MAIN=b.staged_main_bytes
BASE_CASES=tuple(b.CASES)
ORIGINAL_CRC_HEADER="x5v6_a2_diag_expected.h"

def repl(txt: str, needle: str, subst: str, what: str) -> str:
    if txt.count(needle)!=1:
        raise ValueError(f'{what}: source needle count {txt.count(needle)} for {needle[:90]!r}')
    return txt.replace(needle,subst)

def staged_diag(source: Path, moe_e: int=0) -> dict[str,str]:
    if moe_e!=10:
        raise ValueError('A2 DIAG only: --moe-e=10')
    hashes=BASE_STAGED(source,moe_e)
    cdir=source/b.CORE
    h=cdir/'e2e_core.h'
    s=h.read_text()
    s=repl(s,'    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);',
        '''    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);
    /* Diagnostic-only hook, invoked after each of four x evolution stages. */
    void (*a2_diag_stage)(void *ctx, const void *state, unsigned pos,
                          unsigned layer, unsigned loop, unsigned stage);''','header diag callback')
    h.write_text(s)
    hashes['diag_patched_e2e_core.h']=hashlib.sha256(s.encode()).hexdigest()
    p=cdir/'e2e_core.c'
    s=p.read_text()
    s=repl(s,'''            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);''',
         '''            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);
            if (be->a2_diag_stage) be->a2_diag_stage(be->ctx,s,s->pos,layer,r,0);''','after attention')
    old='''            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'''
    assert s.count(old)==2,s.count(old)
    s=s.replace(old,old+'''
            if (be->a2_diag_stage) be->a2_diag_stage(be->ctx,s,s->pos,layer,r,1);''',1)
    s=repl(s,'''            /* Both FFNs consume the SAME normalized input. linear() overwrites''',
        '''            if (be->a2_diag_stage) be->a2_diag_stage(be->ctx,s,s->pos,layer,r,2);
            /* Both FFNs consume the SAME normalized input. linear() overwrites''','after router')
    old='''            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'''
    assert s.count(old)==2
    loc=s.rfind(old)
    s=s[:loc]+s[loc:].replace(old,old+'''
            if (be->a2_diag_stage) be->a2_diag_stage(be->ctx,s,s->pos,layer,r,3);''',1)
    p.write_text(s)
    hashes['diag_patched_e2e_core.c']=hashlib.sha256(s.encode()).hexdigest()
    # Host diag uses same hooks and CRC function as the guest. Outputs to stderr;
    # the ordinary oracle stdout remains exact "token_id logits_crc32".
    p=cdir/'host_oracle.c';s=p.read_text()
    s=repl(s,'''int main(int argc, char **argv) {''',
'''static void host_a2_diag_stage(void *ctx, const void *vs, unsigned pos,
                                unsigned layer, unsigned loop, unsigned stage) {
    (void)ctx;
    if (pos != 124u && pos != 125u) return;
    const e_state *s=vs;
    fprintf(stderr,"HOST,X5_A2_STAGE,pos=%u,layer=%u,loop=%u,stage=%u,xcrc=%08x\\n",
            pos,layer,loop,stage,(unsigned)e_crc32_be_floats(s->x,E_D));
}
int main(int argc, char **argv) {''','host diag callback')
    s=repl(s,'    be.moe_select = select_expert;',
        '    be.moe_select = select_expert;\n    be.a2_diag_stage = host_a2_diag_stage;', 'host diag callback link')
    p.write_text(s);hashes['diag_patched_host_oracle.c']=hashlib.sha256(s.encode()).hexdigest()
    p=cdir/'Makefile';s=p.read_text()
    s += '\n# Diagnostic build only, never staged in production\nCFLAGS += -DX5V6_A2_DIAG=1\n'
    p.write_text(s);hashes['diag_Makefile']=hashlib.sha256(s.encode()).hexdigest()
    # Independent bank expectations from the staged FSROOT source bytes.
    fsroot=source.parent/'build/obj/fsroot'
    bank=[]
    for g in range(5):
        blob=(fsroot/f'x5v6_core_{g}.bin').read_bytes()
        desc=moe.validate_group(blob,10,640)
        for layer in desc:
            off=layer['shared_off'];size=layer['shared_bytes'];eoff=layer['expert_off'];elen=layer['expert_bytes']
            shared=zlib.crc32(blob[off:off+size]) & 0xffffffff
            experts=[zlib.crc32(blob[eoff+e*elen:eoff+(e+1)*elen]) & 0xffffffff for e in range(10)]
            bank.append((shared,experts))
    assert len(bank)==10
    crc_h='''/* Generated from independent build asset bytes, diagnostic only. */
#ifndef X5V6_A2_DIAG_EXPECTED_H
#define X5V6_A2_DIAG_EXPECTED_H
#include <stdint.h>
static const uint32_t a2_diag_shared_crc[10] = {'''+', '.join('0x%08xu'%s for s,_ in bank)+'''};
static const uint32_t a2_diag_expert_crc[10][10] = {
'''+''.join('    {'+', '.join('0x%08xu'%x for x in e)+'},\n' for _,e in bank)+'''};\n#endif\n'''
    p=cdir/ORIGINAL_CRC_HEADER;p.write_text(crc_h)
    hashes['diag_expected_bank_crc_header']=hashlib.sha256(crc_h.encode()).hexdigest()
    return hashes

def main_diag(*,vi_off:bool,a2:bool=False)->bytes:
    raw=BASE_MAIN(vi_off=vi_off,a2=a2).decode()
    if not a2: raise ValueError('diag only A2')
    # Compile diagnostic flags into staged source only; a standalone script supplies
    # -DX5V6_A2_DIAG=1 in the staged Makefile. Production Makefile unchanged.
    raw=repl(raw,'#include "x5v6_expected.h"',
             '#include "x5v6_expected.h"\n#include "x5v6_a2_diag_expected.h"','diag header')
    raw=repl(raw,'    {"p5_steady", "p5", POL_P5, true},',
             '    {"ring_steady", "ring", POL_RING, true},\n    {"p5_steady", "p5", POL_P5, true},','polling ring case')
    raw=repl(raw,'static stream_context stream;',
'''static stream_context stream;
#if X5V6_A2_DIAG
/* Two timed tokens, two loops per physical layer, four stage checkpoints. */
static uint32_t diag_xcrc[2][10][2][4];
static uint32_t diag_slot_shared[2][10], diag_slot_expert[2][10];
static uint8_t diag_slot_route[2][10], diag_slot_seen[2][10];
static void a2_diag_stage(void *ctx, const void *vs, unsigned pos,
                          unsigned layer, unsigned loop, unsigned stage) {
    (void)ctx;
    if ((pos!=124u && pos!=125u) || layer>=10 || loop>=2 || stage>=4) return;
    const e_state *s=vs;
    diag_xcrc[pos-124u][layer][loop][stage]=e_crc32_be_floats(s->x,E_D);
}
#endif''','guest stage buffer')
    raw=repl(raw,'static bool stream_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {',
'''static bool stream_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {''','noop anchor')
    raw=repl(raw,'''        loaded = true;
    }
    if (s->trace_decode_boundaries''','''        loaded = true;
#if X5V6_A2_DIAG
        if (s->model_pass_index==124u || s->model_pass_index==125u) {
            unsigned jj=s->model_pass_index-124u, global_layer=2u*group+layer;
            const core_image *im=&s->images[group];
            unsigned expert=s->slot_route[ring_slot(k)];
            if (global_layer<10 && expert<X5V6_MOE_E) {
                /* Physical RDRAM via uncached KSEG1 alias. Snapshot while slot is
                   owned by this layer, before the ring may recycle it. */
                const uint8_t *ram=(const uint8_t *)(uintptr_t)(
                    0xa0000000u | w7_phys24(slot_ptr(k)));
                diag_slot_shared[jj][global_layer]=
                    x5e_crc32(0,ram,im->layer_bytes[layer]);
                diag_slot_expert[jj][global_layer]=
                    x5e_crc32(0,ram+im->layer_bytes[layer],im->expert_bytes[layer]);
                diag_slot_route[jj][global_layer]=(uint8_t)expert;
                diag_slot_seen[jj][global_layer]=1;
            }
        }
#endif
    }
    if (s->trace_decode_boundaries''','slot snapshot')
    raw=repl(raw,'''    memset(&stream, 0, sizeof(stream));
    stream.case_name''',
'''    memset(&stream, 0, sizeof(stream));
#if X5V6_A2_DIAG
    memset(diag_xcrc,0,sizeof(diag_xcrc));
    memset(diag_slot_seen,0,sizeof(diag_slot_seen));
    memset(diag_slot_shared,0,sizeof(diag_slot_shared));
    memset(diag_slot_expert,0,sizeof(diag_slot_expert));
    memset(diag_slot_route,0,sizeof(diag_slot_route));
#endif
    stream.case_name''','diag buffer reset')
    raw=repl(raw,'''    e_state_reset(&state); state.clock = clock_read;''',
'''    e_state_reset(&state); state.clock = clock_read;
#if X5V6_A2_DIAG
    rsp_backend.a2_diag_stage = a2_diag_stage;
#endif''','guest callback install')
    raw=repl(raw,'''    for (unsigned j = 0; j < num_timed; ++j) {
        unsigned exp_id = 0; uint32_t exp_crc = 0;''',
'''#if X5V6_A2_DIAG
    /* Outside timed windows, before the strict decode_mismatch exit. */
    for (unsigned jj=0; jj<2 && jj<num_timed; ++jj)
        for (unsigned layer=0; layer<LOADS_PER_STEP; ++layer) {
            unsigned route=diag_slot_route[jj][layer];
            debugf("T64BENCH,X5_A2_SLOT,case=%s,rep=%u,j=%u,pos=%u,layer=%u,seen=%u,route=%u,shared=%08x,expected_shared=%08x,expert=%08x,expected_expert=%08x\\n",
                   name,rep,jj,first_timed_pos+jj,layer,
                   (unsigned)diag_slot_seen[jj][layer],route,
                   (unsigned)diag_slot_shared[jj][layer],
                   (unsigned)a2_diag_shared_crc[layer],
                   (unsigned)diag_slot_expert[jj][layer],
                   (unsigned)a2_diag_expert_crc[layer][route<X5V6_MOE_E ? route:0]);
            for (unsigned loop=0; loop<LOOPS_PER_GROUP; ++loop)
                for (unsigned stage=0;stage<4;++stage)
                    debugf("T64BENCH,X5_A2_STAGE,case=%s,rep=%u,j=%u,pos=%u,layer=%u,loop=%u,stage=%u,xcrc=%08x\\n",
                           name,rep,jj,first_timed_pos+jj,layer,loop,stage,
                           (unsigned)diag_xcrc[jj][layer][loop][stage]);
        }
#endif
    for (unsigned j = 0; j < num_timed; ++j) {
        unsigned exp_id = 0; uint32_t exp_crc = 0;''','diag post-window print')
    return raw.encode()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',required=True,type=Path)
    p.add_argument('--variant',required=True,choices=('P1','P2'))
    a=p.parse_args()
    if a.output_root.exists():p.error('output-root is create-only')
    b.staged_source=staged_diag
    b.staged_main_bytes=main_diag
    b.CASES=['ring_steady',*BASE_CASES]
    b.STEADY_CASES=[*b.STEADY_CASES,'ring_steady']
    b.SCRIPT_FILES=[*b.SCRIPT_FILES, 'scripts/build_x5v6_a2_diag.py']
    print('DIAG_ONLY,variant='+a.variant,flush=True)
    original=sys.argv
    try:
        sys.argv=[original[0],'--builds','g5l2','--moe-e','10','--moe-shared','704',
                  '--moe-expert','640','--output-root',str(a.output_root),'--allow-dirty']
        if a.variant=='P2':sys.argv.append('--moe-router-gemv')
        b.main()
    finally:sys.argv=original

if __name__=='__main__':main()
