#!/usr/bin/env python3
"""Create-only SOL5 full-context probe from pinned SOL4 inputs; no console access."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,struct,subprocess,tempfile,zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/t64q1')
TASK_TMP=Path('/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign')
CORE='benchmarks/n64/e2e_decoder_v1/'
KERNEL='benchmarks/n64/kernels/'
N64='benchmarks/n64/'
HARNESS=ROOT/'benchmarks/n64/sol5_pipeline_v1/main.c'
KERNEL_NAMES=['t64_kernels.h','gemv_i4.c','norm_quant.c','swiglu.c','rope.c','attn_gqa.c',
              'head_argmax.c','kv_store.c','utils.c','rsp_scaled_i4.S','rsp_attention_kv.S']
PINNED=[CORE+n for n in ['Makefile','e2e_core.c','e2e_core.h','host_test.c']]+[
    KERNEL+n for n in KERNEL_NAMES]+[N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h','rsp/gemv_i4.h']]

def sha(b):return hashlib.sha256(b).hexdigest()
def git_bytes(ref,path):return subprocess.check_output(['git','show',ref+':'+path],cwd=ROOT)

def profile_core(src):
    """Change timing boundaries only; preserve every numerical operation."""
    for suffix,gamma,target in [('attn','attn_norm[l]','s->n'),('ffn','ffn_norm[l]','s->n')]:
        old=(f'            t64_quant tq_{suffix} = {{s->quant.act, s->quant.sums, 0.0f, E_D}};\n'
             f'            TICK(s, S_NORM, ok = t64_norm_quant(s->x, m->{gamma}, E_D, &tq_{suffix}, {target}));\n'
             f'            s->quant.scale = tq_{suffix}.scale;')
        new=(f'            TICK(s, S_NORM, {{\n'
             f'                t64_quant tq_{suffix} = {{s->quant.act, s->quant.sums, 0.0f, E_D}};\n'
             f'                ok = t64_norm_quant(s->x, m->{gamma}, E_D, &tq_{suffix}, {target});\n'
             f'                s->quant.scale = tq_{suffix}.scale;\n'
             f'            }});')
        if src.count(old)!=1:raise ValueError('pinned norm scope differs: '+suffix)
        src=src.replace(old,new)
    old=('        t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};\n'
         '        TICK(s, S_NORM, ok = t64_norm_quant(s->x, m->final_norm, E_D, &tq_final, s->n));\n'
         '        q->scale = tq_final.scale;')
    new=('        TICK(s, S_NORM, {\n'
         '            t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};\n'
         '            ok = t64_norm_quant(s->x, m->final_norm, E_D, &tq_final, s->n);\n'
         '            q->scale = tq_final.scale;\n'
         '        });')
    if src.count(old)!=1:raise ValueError('pinned final norm scope differs')
    src=src.replace(old,new)
    for old,new in [
        ('            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d];',
         '            TICK(s, S_EMBED, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d]);'),
        ('            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d];',
         '            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);')]:
        if src.count(old)!=1:raise ValueError('pinned untimed vector loop differs')
        src=src.replace(old,new)
    return src


def fixed_softmax_core(src):
    src=src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "softmax_adapter.h"',1)
    begin=src.index('    TICK(s, S_ASOFT, {')
    end=src.index('    TICK(s, S_AVAL,',begin)
    return (src[:begin]+'    TICK(s, S_ASOFT, {\n'
        '        ok = sol5_softmax_attention(s, l);\n'
        '        if (ok && be->sync_out) be->sync_out(be->ctx, s->wcodes, sizeof(s->wcodes));\n'
        '    });\n    if (!ok) return false;\n'+src[end:])


def batch_core(src):
    src=src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "batch_adapter.h"',1)
    old='            if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q)) return -1;\n            if (r == 0) {\n                if (!gemv_with_quant(s, be, &W[M_WK], &s->quant, s->k) || !gemv_with_quant(s, be, &W[M_WV], &s->quant, s->v)) return -1;\n            }'
    new='            if (r == 0) {\n                const e_mat *ms[3]={&W[M_WQ],&W[M_WK],&W[M_WV]};\n                float *ys[3]={s->q,s->k,s->v};\n                if (!sol5_batch_linears(s,be,ms,3,&s->quant,ys)) return -1;\n            } else if (!gemv_with_quant(s, be, &W[M_WQ], &s->quant, s->q)) return -1;'
    if src.count(old)!=1:raise ValueError('QKV batching boundary')
    src=src.replace(old,new)
    old='            if (!gemv_with_quant(s, be, &W[M_WG], &s->quant, s->gate) || !gemv_with_quant(s, be, &W[M_WU], &s->quant, s->up)) return -1;'
    new='            {\n                const e_mat *ms[2]={&W[M_WG],&W[M_WU]};float *ys[2]={s->gate,s->up};\n                if (!sol5_batch_linears(s,be,ms,2,&s->quant,ys)) return -1;\n            }'
    if src.count(old)!=1:raise ValueError('gate/up batching boundary')
    return src.replace(old,new)


def fixed_norm_core(src):
    # The adapter intentionally omits y_out; fail closed if this pinned core starts consuming it.
    if src.count('s->n')!=3 or src.count('t64_norm_quant(')!=3:raise ValueError('normalized vector has a new consumer')
    return src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "norm_adapter.h"',1).replace('t64_norm_quant(','sol5_norm_adapter(')


def validate_oracle_cache(cached,requested,ids):
    if (cached['blob_sha256']!=requested['blob_sha256'] or cached['source_commit']!=requested['source_commit']
        or cached.get('oracle')!=requested['oracle'] or [p['ids'] for p in cached['results']]!=ids
        or any(cached.get(k,'SOL4_FP32')!=requested.get(k,'SOL4_FP32') for k in ['norm_contract','softmax_contract','rope_contract','swiglu_contract','quant_contract'])):
        raise ValueError('CPU oracle cache input/contract mismatch')
    if any(len(p.get('tokens',[]))!=1 or len(p.get('logit_crc32',[]))!=1 for p in cached['results']):
        raise ValueError('CPU oracle cache output shape mismatch')


def fixed_rope_core(src):
    old='static void rope(const e_model *m, unsigned pos, float *x, unsigned heads) {\n    t64_rope(x, heads, pos, (const float (*)[32])m->rope_cos, (const float (*)[32])m->rope_sin);\n}'
    new='static bool rope(const e_model *m, unsigned pos, float *x, unsigned heads) {\n    return sol5_rope_adapter(m, pos, x, heads);\n}'
    if src.count(old)!=1:raise ValueError('RoPE function boundary')
    src=src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "rope_adapter.h"',1).replace(old,new)
    old='            TICK(s, S_ROPE, { rope(m, s->pos, s->q, E_NH); if (r == 0) rope(m, s->pos, s->k, E_NKV); });'
    new='            TICK(s, S_ROPE, { ok=rope(m,s->pos,s->q,E_NH); if(r==0&&ok)ok=rope(m,s->pos,s->k,E_NKV); });\n            if(!ok)return -1;'
    if src.count(old)!=1:raise ValueError('RoPE call boundary')
    return src.replace(old,new)


def fixed_swiglu_core(src):
    src=src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "swiglu_adapter.h"',1)
    old='            TICK(s, S_ACT, {\n                t64_swiglu(s->gate, s->up, E_F, s->ff);\n            });'
    new='            TICK(s, S_ACT, {\n                ok=sol5_swiglu_adapter(s->gate,s->up,E_F,s->ff);\n            });\n            if(!ok)return -1;'
    if src.count(old)!=1:raise ValueError('SwiGLU call boundary')
    return src.replace(old,new)

def fixed_quant_core(src):
    old='''    t64_quant tq = {q->act, q->sums, 0.0f, cols};
    bool ok = t64_quantize_act(x, cols, &tq);
    q->scale = tq.scale;
    return ok;'''
    if src.count(old)!=1:raise ValueError('standalone quant call boundary')
    return src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "quant_adapter.h"',1).replace(old,'    return sol5_quant_adapter(x,cols,q);')

def fused_swiglu_quant_core(src):
    # Only the down projection consumes the SwiGLU vector in this pinned core.
    old='''            TICK(s, S_ACT, {
                ok=sol5_swiglu_adapter(s->gate,s->up,E_F,s->ff);
            });
            if(!ok)return -1;
            if (!linear(s, be, &W[M_WD], s->ff, s->down)) return -1;'''
    new='''            TICK(s, S_ACT, ok=sol5_fusion_adapter(s->gate,s->up,E_F,&s->quant));
            if(!ok)return -1;
            if (!gemv_with_quant(s, be, &W[M_WD], &s->quant, s->down)) return -1;'''
    if src.count(old)!=1 or src.count('s->ff')!=2:raise ValueError('SwiGLU/down dataflow has a new consumer')
    return src.replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "fusion_adapter.h"',1).replace(old,new)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--source-ref',default='8e73370')
    ap.add_argument('--kernel-source',choices=['pinned','working'],default='pinned')
    ap.add_argument('--gemv-overlay',type=Path,help='explicit alternate library-ABI GEMV overlay')
    ap.add_argument('--sol6-gemv',action='store_true',help='build the optional SOL6 repacked-scale GEMV variant')
    ap.add_argument('--batch-linears',action='store_true',help='QKV and gate/up share one dispatch fence; baseline arithmetic')
    ap.add_argument('--quant-code-align',action='store_true',help='layout-only 4 KiB alignment probe for quantizer/lrintf I-cache conflicts (pinned kernels)')
    ap.add_argument('--layout-pad',help='layout-only control: unused padding in the harness main() (text, skipped by one branch) and data sections, e.g. text=0x2c0,rodata=0xe0,data=0x18,bss=0xa8 (shifts later code/data/heap like another build)')
    ap.add_argument('--fixed-swiglu',action='store_true',help='prepared-input RSP SwiGLU; CPU conversion remains timed')
    ap.add_argument('--direct-swiglu',action='store_true',help='RSP FP32 preparation and reconstruction, unchanged prepared SwiGLU numerical contract')
    ap.add_argument('--fused-swiglu-quant',action='store_true',help='integer SwiGLU staging to Q24 codes, two overlays and one fence; down GEMV reuses codes')
    ap.add_argument('--fixed-quant',action='store_true',help='standalone streamed RSP Q24 quantization; independent changed-contract oracle')
    ap.add_argument('--fixed-rope',action='store_true',help='Q14/Q15 RSP RoPE with restored FP32 output and local L1 gate')
    ap.add_argument('--fixed-norm',action='store_true',help='Q14/BFP RSP fused norm+quant with local restored-vector L1 gate')
    ap.add_argument('--norm-overlay',type=Path,help='alternate RSP implementation of the identical norm/quant contract')
    ap.add_argument('--fixed-softmax',action='store_true',help='Q8.8/BF RSP softmax; exact changed-contract CPU oracle and local coefficient gate')
    ap.add_argument('--softmax-overlay',type=Path,help='alternate RSP implementation of the identical fixed-softmax contract')
    ap.add_argument('--oracle-cache',type=Path,help='reuse exact same committed-core/weights/prompt CPU results')
    ap.add_argument('--vi-mode-word',action='store_true',help='include a ROM-patchable VI mode word and direct-register test modes')
    ap.add_argument('--export-dir',type=Path,default=PRIVATE/'e2e_L30_v1/export_v1')
    ap.add_argument('--prompts',type=Path,default=PRIVATE/'e2e_L30_v1/prompts_v1.json')
    ap.add_argument('--n64-inst',type=Path,default=Path.home()/'.local/share/n64-toolchain')
    a=ap.parse_args()
    if a.sol6_gemv:
        if a.gemv_overlay: ap.error('--sol6-gemv selects its own overlay')
        a.gemv_overlay=ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_sol6.S'
    if a.quant_code_align and a.kernel_source=='working':ap.error('--quant-code-align uses pinned kernels')
    if a.softmax_overlay and not a.fixed_softmax:ap.error('--softmax-overlay requires --fixed-softmax')
    if a.norm_overlay and not a.fixed_norm:ap.error('--norm-overlay requires --fixed-norm')
    if a.direct_swiglu and not a.fixed_swiglu:ap.error('--direct-swiglu requires --fixed-swiglu')
    if a.fused_swiglu_quant and not (a.direct_swiglu and a.fixed_quant):ap.error('--fused-swiglu-quant requires --direct-swiglu --fixed-quant')
    subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)
    ref=subprocess.check_output(['git','rev-parse',a.source_ref+'^{commit}'],cwd=ROOT,text=True).strip()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    original={p:git_bytes(ref,p) for p in PINNED};files=dict(original)
    # Match the working harness's shared crash/AUX hook in a source-bound copy.
    recovery_names=['crash_recovery.c','crash_recovery.h','sc64aux.c','sc64aux.h','common/t64_status.c','common/t64_status.h']
    for name in recovery_names:files[N64+name]=(ROOT/N64/name).read_bytes()
    mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/main.o','$(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/main.o',1)
    mk+='\n$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    mk+='\n$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.h\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    if '--wrap=debug_assert_func_f' not in mk:mk+='\nLDFLAGS += --wrap=debug_assert_func_f\n'
    files[CORE+'Makefile']=mk.encode()
    original_core=files[CORE+'e2e_core.c']
    numerical_core=original_core
    if a.batch_linears:
        for n in ['batch_adapter.c','batch_adapter.h','batch_backend.inc']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        numerical_core=batch_core(numerical_core.decode()).encode()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/main.o $(BUILD_DIR)/batch_adapter.o $(BUILD_DIR)/e2e_core.o')
        files[CORE+'Makefile']=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_BATCH_RSP=1',1).encode()
    if a.fixed_softmax:
        if a.oracle_cache:raise ValueError('softmax changed contract cannot use the baseline oracle cache')
        numerical_core=fixed_softmax_core(numerical_core.decode()).encode()
        softnames=['sol5_softmax.h','sol5_softmax_rsp.h','sol5_softmax_ref.c','sol5_softmax_convert.c','sol5_softmax_rsp.c','rsp_sol5_softmax.S','sol5_softmax_lut.h','sol5_softmax_lut_rsp.inc']
        for n in softnames:files['benchmarks/n64/sol5_softmax/'+n]=(ROOT/'benchmarks/n64/sol5_softmax'/n).read_bytes()
        if a.softmax_overlay:files['benchmarks/n64/sol5_softmax/rsp_sol5_softmax.S']=a.softmax_overlay.read_bytes()
        for n in ['softmax_adapter.c','softmax_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/softmax_adapter.o $(BUILD_DIR)/sol5_softmax_ref.o $(BUILD_DIR)/sol5_softmax_convert.o $(BUILD_DIR)/sol5_softmax_rsp.o $(BUILD_DIR)/rsp_sol5_softmax.o $(BUILD_DIR)/e2e_core.o')
        mk=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_SOFTMAX_RSP=1',1);files[CORE+'Makefile']=mk.encode()
        hosttest=files[CORE+'host_test.c'].decode().replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "softmax_adapter.h"',1).replace('    return 0;','    sol5_softmax_host_metrics();\n    return 0;')
        files[CORE+'host_test.c']=hosttest.encode()
    profiled_core=profile_core(numerical_core.decode()).encode()
    if a.fixed_norm:
        if a.oracle_cache:raise ValueError('fixed norm cannot reuse baseline oracle')
        normnames=['sol5_normq.h','sol5_normq_rsp.h','sol5_normq_ref.c','sol5_normq_rspq.c','rsp_sol5_normq.S']
        for n in normnames:files['benchmarks/n64/sol5_vector_ops/'+n]=(ROOT/'benchmarks/n64/sol5_vector_ops'/n).read_bytes()
        if a.norm_overlay:files['benchmarks/n64/sol5_vector_ops/rsp_sol5_normq.S']=a.norm_overlay.read_bytes()
        for n in ['norm_adapter.c','norm_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/norm_adapter.o $(BUILD_DIR)/sol5_normq_ref.o $(BUILD_DIR)/sol5_normq_rspq.o $(BUILD_DIR)/rsp_sol5_normq.o $(BUILD_DIR)/e2e_core.o')
        files[CORE+'Makefile']=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_NORM_RSP=1',1).encode()
        numerical_core=fixed_norm_core(numerical_core.decode()).encode();profiled_core=fixed_norm_core(profiled_core.decode()).encode()
        hosttest=files[CORE+'host_test.c'].decode().replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "norm_adapter.h"',1).replace('    return 0;','    sol5_norm_host_metrics();\n    return 0;')
        files[CORE+'host_test.c']=hosttest.encode()
    if a.fixed_rope:
        if a.oracle_cache:raise ValueError('fixed RoPE cannot reuse baseline oracle')
        ropenames=['sol5_rope.h','sol5_rope_rsp.h','sol5_rope_ref.c','sol5_rope_rspq.c','rsp_sol5_rope.S']
        for n in ropenames:files['benchmarks/n64/sol5_rope/'+n]=(ROOT/'benchmarks/n64/sol5_rope'/n).read_bytes()
        for n in ['rope_adapter.c','rope_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/rope_adapter.o $(BUILD_DIR)/sol5_rope_ref.o $(BUILD_DIR)/sol5_rope_rspq.o $(BUILD_DIR)/rsp_sol5_rope.o $(BUILD_DIR)/e2e_core.o')
        files[CORE+'Makefile']=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_ROPE_RSP=1',1).encode()
        numerical_core=fixed_rope_core(numerical_core.decode()).encode();profiled_core=fixed_rope_core(profiled_core.decode()).encode()
        hosttest=files[CORE+'host_test.c'].decode().replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "rope_adapter.h"',1).replace('    return 0;','    sol5_rope_host_metrics();\n    return 0;')
        old='    if (!e_model_load(&m, blob, n)) { puts("load failed"); return 1; }'
        if hosttest.count(old)!=1:raise ValueError('host table preparation boundary')
        files[CORE+'host_test.c']=hosttest.replace(old,old+'\n    if(!sol5_rope_prepare(&m))return 1;').encode()
    if a.fixed_swiglu:
        if a.oracle_cache:raise ValueError('fixed SwiGLU cannot reuse baseline oracle')
        swignames=['sol5_swiglu.h','sol5_swiglu_rsp.h','sol5_swiglu_ref.c','sol5_swiglu_rsp.c','rsp_sol5_swiglu.S','sol5_swiglu_lut.h','sol5_swiglu_lut_rsp.inc']
        if a.direct_swiglu:swignames+=['sol5_swiglu_direct_rsp.h','sol5_swiglu_direct_rsp.c','rsp_sol5_swiglu_direct.S']
        if a.fused_swiglu_quant:swignames+=['rsp_sol5_swiglu_bfp.S']
        for n in swignames:files['benchmarks/n64/sol5_swiglu/'+n]=(ROOT/'benchmarks/n64/sol5_swiglu'/n).read_bytes()
        for n in ['swiglu_adapter.c','swiglu_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/swiglu_adapter.o $(BUILD_DIR)/sol5_swiglu_ref.o $(BUILD_DIR)/sol5_swiglu_rsp.o $(BUILD_DIR)/rsp_sol5_swiglu.o $(BUILD_DIR)/e2e_core.o')
        mk=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_SWIGLU_RSP=1',1)
        if a.direct_swiglu:mk=mk.replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/sol5_swiglu_direct_rsp.o $(BUILD_DIR)/rsp_sol5_swiglu_direct.o $(BUILD_DIR)/e2e_core.o').replace('CFLAGS +=','CFLAGS += -DSOL5_SWIGLU_DIRECT_RSP=1',1)
        files[CORE+'Makefile']=mk.encode()
        numerical_core=fixed_swiglu_core(numerical_core.decode()).encode();profiled_core=fixed_swiglu_core(profiled_core.decode()).encode()
        hosttest=files[CORE+'host_test.c'].decode().replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "swiglu_adapter.h"',1).replace('    return 0;','    sol5_swiglu_host_metrics();\n    return 0;')
        files[CORE+'host_test.c']=hosttest.encode()
    if a.fixed_quant:
        if a.oracle_cache:raise ValueError('fixed quant cannot reuse baseline oracle')
        quantnames=['sol5_quant.h','sol5_normq.h','sol5_quant_ref.c','sol5_quant_rsp.c','rsp_sol5_quant.S']
        if a.fused_swiglu_quant:quantnames+=['rsp_sol5_quant_bfp.S']
        for n in quantnames:files['benchmarks/n64/sol5_vector_ops/'+n]=(ROOT/'benchmarks/n64/sol5_vector_ops'/n).read_bytes()
        for n in ['quant_adapter.c','quant_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/quant_adapter.o $(BUILD_DIR)/sol5_quant_ref.o $(BUILD_DIR)/sol5_quant_rsp.o $(BUILD_DIR)/rsp_sol5_quant.o $(BUILD_DIR)/e2e_core.o')
        files[CORE+'Makefile']=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_QUANT_RSP=1',1).encode()
        numerical_core=fixed_quant_core(numerical_core.decode()).encode();profiled_core=fixed_quant_core(profiled_core.decode()).encode()
        hosttest=files[CORE+'host_test.c'].decode().replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "quant_adapter.h"',1).replace('    return 0;','    sol5_quant_host_metrics();\n    return 0;')
        files[CORE+'host_test.c']=hosttest.encode()
    if a.fused_swiglu_quant:
        for n in ['fusion_adapter.c','fusion_adapter.h']:files[CORE+n]=(HARNESS.parent/n).read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/fusion_adapter.o $(BUILD_DIR)/rsp_sol5_swiglu_bfp.o $(BUILD_DIR)/rsp_sol5_quant_bfp.o $(BUILD_DIR)/e2e_core.o')
        files[CORE+'Makefile']=mk.replace('CFLAGS +=','CFLAGS += -DSOL5_FUSION_RSP=1',1).encode()
        numerical_core=fused_swiglu_quant_core(numerical_core.decode()).encode();profiled_core=fused_swiglu_quant_core(profiled_core.decode()).encode()
    files[CORE+'e2e_core.c']=profiled_core
    if a.sol6_gemv:
        files[CORE+'sol6_adapter.h']=(ROOT/'benchmarks/n64/sol5_pipeline_v1/sol6_adapter.h').read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('CFLAGS +=','CFLAGS += -DSOL6_GEMV=1',1)
        files[CORE+'Makefile']=mk.encode()
    files[CORE+'sol5_video.h']=(HARNESS.parent/'sol5_video.h').read_bytes()
    original_harness=HARNESS.read_bytes();harness=original_harness
    if a.vi_mode_word:
        vi_code = b'''\n/* Patched in the ROM image after linking; all VI variants share this ELF. */
struct t64_vi_cfg_word { uint32_t magic; volatile uint32_t mode; };
__attribute__((used,section(".rodata.t64_vi_cfg")))
const struct t64_vi_cfg_word t64_vi_cfg = { 0x54365649u, 0u };
#define T64_VI_REGS ((volatile uint32_t *)0xA4400000u)
static unsigned t64_vi_mode;
static uint32_t t64_vi_origin;
static uint32_t t64_vi_width;
static __attribute__((noinline)) int t64_vi_legacy_display_gate(unsigned mode) { return mode == 4u; }
static void t64_vi_select(unsigned mode, void *weights, size_t weights_n) {
    volatile uint32_t *r = T64_VI_REGS;
    t64_vi_mode = mode;
    if (mode == 0) { t64_vi_origin = r[1]; t64_vi_width = r[2]; return; }
    if (mode == 1) { r[0] = 0; t64_vi_origin = r[1]; t64_vi_width = r[2]; return; }
    if (mode != 2 && mode != 3) return;
    unsigned bpp = mode == 2 ? 2u : 4u;
    unsigned width = mode == 2 ? 320u : 640u;
    unsigned height = mode == 2 ? 240u : 480u;
    size_t need = (size_t)width * height * bpp;
    if (weights_n < need || ((uintptr_t)weights & 7u)) { t64_vi_mode = 0xffffffffu; return; }
    uint32_t origin = (uint32_t)((uintptr_t)weights & 0x1fffffffu);
    r[0] = 0; /* disable scanout while installing the register tuple */
    r[1] = origin;
    r[2] = width;
    r[3] = 2;
    r[5] = 0x03e52239u; /* NTSC burst: VI_BURST_SET(62,5,34,57) */
    r[6] = mode == 2 ? 0x0000020du : 0x0000020cu;
    r[7] = 0x00000c15u; /* VI_H_TOTAL_SET(0,773.5) */
    r[8] = 0x0c150c15u; /* VI_H_TOTAL_LEAP_SET(773.5,773.5) */
    r[9] = 0x006c02ecu; /* VI_H_VIDEO_SET(108,748) */
    r[10] = 0x00230203u; /* VI_V_VIDEO_SET(35,515) */
    r[11] = 0x000e0204u; /* VI_V_BURST_SET(14,516) */
    r[12] = mode == 2 ? 0x200u : 0x400u;
    r[13] = mode == 2 ? 0x400u : 0x800u;
    /* libdragon VI_PIXEL_ADVANCE_DEFAULT | VI_AA_MODE_RESAMPLE | TYPE, plus serrate for 480i */
    r[0] = 0x00003200u | (mode == 2 ? 2u : 0x43u);
    t64_vi_origin = r[1]; t64_vi_width = r[2];
}
'''
        if harness.count(b'int main(void) {\n') != 1: raise ValueError('VI mode main boundary')
        harness = harness.replace(b'int main(void) {\n', vi_code + b'int main(void) {\n', 1)
        harness = harness.replace(b'    t64_crash_recovery_install();\n',
            b'    t64_crash_recovery_install();\n'
            # GCC folds a const object's initializer even through a volatile member (v1 ran every
            # variant as mode 0); an opaque pointer forces the patched ROM word to be used.
            b'    const volatile struct t64_vi_cfg_word *vi_cfg_p = &t64_vi_cfg;\n'
            b'    __asm__ volatile("" : "+r"(vi_cfg_p));\n'
            b'    const uint32_t vi_magic = vi_cfg_p->magic;\n    const unsigned vi_mode = vi_cfg_p->mode;\n', 1)
        # Keep the baseline video call graph linked, but it is unreachable for modes 0-3.
        # This avoids turning the experiment into a large layout change from GC of display code.
        harness = harness.replace(b'    sol5_video_init();', b'    if (t64_vi_legacy_display_gate(vi_mode)) sol5_video_init();')
        harness = harness.replace(b'    t64_hwtelemetry_init();\n',
            b'    t64_hwtelemetry_init();\n'
            b'    if (vi_magic != 0x54365649u || vi_mode > 3u) { t64_hwtelemetry_logf("ERROR,vi_config\\n"); goto failed; }\n', 1)
        # Apply mode as soon as the weights are resident, before canaries or timed work.
        harness = harness.replace(b'    t_load = TICKS_READ() - t_load;\n',
            b'    t_load = TICKS_READ() - t_load;\n'
            b'    t64_vi_select(vi_mode, blob, blob_n);\n'
            b'    if (t64_vi_mode > 3u) { t64_hwtelemetry_logf("ERROR,vi_region_too_small\\n"); goto failed; }\n'
            b'    t64_hwtelemetry_logf("T64VI,mode=%u,ctrl=0x%08x,origin=0x%08x,width=%u\\n", vi_mode, (unsigned)T64_VI_REGS[0], t64_vi_origin, t64_vi_width);\n', 1)
        for call in [b'        sol5_video_progress(p+1,0,127);\n', b'            sol5_video_progress(p+1,i+1,127);\n']:
            if harness.count(call) != 1: raise ValueError('VI A/B video progress boundary missing')
            harness = harness.replace(call, b'    if (t64_vi_legacy_display_gate(vi_mode)) '+call.strip()+b'\n')
        if harness.count(b'    sol5_video_log();sol5_video_finish(true);\n') != 1: raise ValueError('VI A/B video finish boundary')
        harness = harness.replace(b'    sol5_video_log();sol5_video_finish(true);\n',
            b'    t64_hwtelemetry_logf("T64VI_AFTER_DECODE,ctrl=0x%08x\\n", (unsigned)T64_VI_REGS[0]);\n'
            b'    if (t64_vi_legacy_display_gate(vi_mode)) { sol5_video_log(); sol5_video_finish(true); }\n')
        harness = harness.replace(b'    sol5_video_finish(false);\n',
            b'    if (t64_vi_legacy_display_gate(vi_mode)) sol5_video_finish(false);\n')
    if a.batch_linears:
        harness=harness.replace(b'#include \"e2e_core.h\"',b'#include \"e2e_core.h\"\n#include \"batch_adapter.h\"')
        harness=harness.replace(b'static uint32_t lcg',b'#include \"batch_backend.inc\"\n\nstatic uint32_t lcg')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_batch_canary(model,st)) { t64_hwtelemetry_logf(\"ERROR,sol5_batch_canary\\n\"); goto failed; }\n    t64_hwtelemetry_logf(\"T64BENCH,SOL5_BATCH_CANARY,passed=1,contract=qkv_gate_up_v1\\n\");\n    st->clock = clock_read;',1)
    if a.fixed_softmax:
        harness=harness.replace(b'backend=rsp_kv_cpu_softmax',b'backend=rsp_kv_fixed_softmax_q8_bf')
        harness=harness.replace(b'#include "e2e_core.h"',b'#include "e2e_core.h"\n#include "softmax_adapter.h"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_softmax_canary()) { t64_hwtelemetry_logf("ERROR,sol5_softmax_canary\\n"); goto failed; }\n    t64_hwtelemetry_logf("T64BENCH,SOL5_SOFTMAX_CANARY,passed=1,contract=q8_bf_v1,bound_local_relative_l1=0.006\\n");\n    st->clock = clock_read;',1)
    if a.fixed_norm:
        harness=harness.replace(b'backend=rsp_kv_cpu_softmax',b'backend=rsp_norm_q14_kv_cpu_softmax')
        harness=harness.replace(b'backend=rsp_kv_fixed_softmax_q8_bf',b'backend=rsp_norm_q14_kv_fixed_softmax_q8_bf')
        harness=harness.replace(b'#include \"e2e_core.h\"',b'#include \"e2e_core.h\"\n#include \"norm_adapter.h\"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_norm_canary(model)) { t64_hwtelemetry_logf(\"ERROR,sol5_norm_canary\\n\"); goto failed; }\n    t64_hwtelemetry_logf(\"T64BENCH,SOL5_NORM_CANARY,passed=1,contract=q14_bfp_v1,bound_local_relative_l1=0.006\\n\");\n    st->clock = clock_read;',1)
    if a.fixed_rope:
        harness=harness.replace(b'#include \"e2e_core.h\"',b'#include \"e2e_core.h\"\n#include \"rope_adapter.h\"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_rope_canary(model)) { t64_hwtelemetry_logf(\"ERROR,sol5_rope_canary\\n\"); goto failed; }\n    t64_hwtelemetry_logf(\"T64BENCH,SOL5_ROPE_CANARY,passed=1,contract=q14_q15_v1,bound_local_relative_l1=0.006,invalid_rejected=1\\n\");\n    st->clock = clock_read;',1)
    if a.fixed_swiglu:
        harness=harness.replace(b'#include \"e2e_core.h\"',b'#include \"e2e_core.h\"\n#include \"swiglu_adapter.h\"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_swiglu_canary()) { t64_hwtelemetry_logf(\"ERROR,sol5_swiglu_canary\\n\"); goto failed; }\n    t64_hwtelemetry_logf(\"T64BENCH,SOL5_SWIGLU_CANARY,passed=1,contract=prepared_q14_bf32_v2,bound_local_relative_l1=0.006,tail_guards=1\\n\");\n    st->clock = clock_read;',1)
    if a.fixed_quant:
        harness=harness.replace(b'#include "e2e_core.h"',b'#include "e2e_core.h"\n#include "quant_adapter.h"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_quant_canary()) { t64_hwtelemetry_logf("ERROR,sol5_quant_canary\\n"); goto failed; }\n    t64_hwtelemetry_logf("T64BENCH,SOL5_QUANT_CANARY,passed=1,contract=q24_standalone_v1,bound_local_relative_l1=0.006,tail_guards=1,invalid_rejected=1\\n");\n    st->clock = clock_read;',1)
    if a.direct_swiglu:
        harness=harness.replace(b'    st->clock = clock_read;',b'    t64_hwtelemetry_logf("T64BENCH,SOL5_SWIGLU_DIRECT_CANARY,passed=1,tail_guards=1,invalid_rejected=1\\n");\n    st->clock = clock_read;',1)
    if a.fused_swiglu_quant:
        harness=harness.replace(b'act=swiglu_plus_both_residuals',b'act=swiglu_plus_both_residuals_and_ffn_quant')
        harness=harness.replace(b'#include "e2e_core.h"',b'#include "e2e_core.h"\n#include "fusion_adapter.h"')
        harness=harness.replace(b'    st->clock = clock_read;',b'    if (!sol5_fusion_canary()) { t64_hwtelemetry_logf("ERROR,sol5_fusion_canary\\n"); goto failed; }\n    t64_hwtelemetry_logf("T64BENCH,SOL5_FUSION_CANARY,passed=1,staging=integer_bfp24,fences=1,stage_bits=1,tail_guards=1,invalid_rejected=1\\n");\n    st->clock = clock_read;',1)
    layout_pad={}
    if a.layout_pad:
        for kv in a.layout_pad.split(','):
            k,v=kv.split('=');layout_pad[k.strip()]=int(v,0)
        if set(layout_pad)-{'text','rodata','data','bss'} or any(v<=0 or v%4 for v in layout_pad.values()):ap.error('--layout-pad keys text/rodata/data/bss, positive multiples of 4')
        # Text pad sits inside main() (where SOL6 grew), skipped by one branch; data pads are referenced from main()
        # because libdragon links with --gc-sections. Hot main.o functions keep their addresses.
        decl=b'\n/* --layout-pad: layout-only control; never read on the timed path. */\n'
        refs=[]
        if 'rodata' in layout_pad:decl+=b'const unsigned char t64_layout_pad_rodata[%d] = {1};\n'%layout_pad['rodata'];refs.append(b'"r"(t64_layout_pad_rodata)')
        if 'data' in layout_pad:decl+=b'unsigned char t64_layout_pad_data[%d] = {1};\n'%layout_pad['data'];refs.append(b'"r"(t64_layout_pad_data)')
        if 'bss' in layout_pad:decl+=b'unsigned char t64_layout_pad_bss[%d];\n'%layout_pad['bss'];refs.append(b'"r"(t64_layout_pad_bss)')
        body=b''
        if 'text' in layout_pad:body+=b'    __asm__ volatile(".set push\\n.set noreorder\\nb 1f\\nnop\\n.fill %d, 1, 0\\n1:\\n.set pop");\n'%layout_pad['text']
        if refs:body+=b'    __asm__ volatile("" :: '+b', '.join(refs)+b');\n'
        if harness.count(b'int main(void) {\n')!=1:raise ValueError('harness main boundary')
        harness=harness.replace(b'int main(void) {\n',decl+b'int main(void) {\n'+body,1)
        # On-screen title names the real build (owner 2026-10-20 14:2x).
        files[CORE+'Makefile']=files[CORE+'Makefile'].decode().replace('CFLAGS +=','CFLAGS += -DT64_SCREEN_TITLE=\'"Tensor64 layout control"\'',1).encode()
    files[CORE+'main.c']=harness
    if a.kernel_source=='working':
        for n in KERNEL_NAMES:files[KERNEL+n]=(ROOT/KERNEL/n).read_bytes()
    if a.gemv_overlay:files[KERNEL+'rsp_scaled_i4.S']=a.gemv_overlay.read_bytes()
    if a.quant_code_align:
        key=KERNEL+'norm_quant.c';old=b'bool t64_quantize_act('
        if files[key].count(old)!=1:raise ValueError('quantizer alignment boundary')
        files[key]=files[key].replace(old,b'__attribute__((aligned(4096))) '+old)
    weights=(a.export_dir/'weights.bin').read_bytes()
    wm=json.loads((a.export_dir/'manifest.json').read_text())
    if sha(weights)!=wm['blob_sha256']:raise ValueError('weights digest differs')
    prompts=json.loads(a.prompts.read_text())
    for p in prompts['prompts']:
        ids=p['ids'];p['ids']=(ids*((128+len(ids)-1)//len(ids)))[:128]
        p['name']+='_full128';p['fixture']='repeated_locked_prefix_not_quality_eval'
    pbin=b'T64PRM01'+struct.pack('>II',len(prompts['prompts']),1)
    for p in prompts['prompts']:
        body=b''.join(struct.pack('>H',x) for x in p['ids'])
        pbin+=struct.pack('>I',128)+body
    inst=a.n64_inst.expanduser().absolute();env=dict(os.environ,N64_INST=str(inst));env['PATH']=str(inst/'bin')+os.pathsep+env.get('PATH','')
    source=out/'source';source.mkdir()
    for p,b in files.items():
        dest=source/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    if a.fixed_softmax:
        for n in softnames:shutil.copyfile(source/'benchmarks/n64/sol5_softmax'/n,source/CORE/n)
    if a.fixed_norm:
        for n in normnames:shutil.copyfile(source/'benchmarks/n64/sol5_vector_ops'/n,source/CORE/n)
    if a.fixed_rope:
        for n in ropenames:shutil.copyfile(source/'benchmarks/n64/sol5_rope'/n,source/CORE/n)
    if a.fixed_swiglu:
        for n in swignames:shutil.copyfile(source/'benchmarks/n64/sol5_swiglu'/n,source/CORE/n)
    if a.fixed_quant:
        for n in quantnames:shutil.copyfile(source/'benchmarks/n64/sol5_vector_ops'/n,source/CORE/n)
    # Use library overlays, staged beside the harness as required by n64.mk.
    for n in ['rsp_scaled_i4.S','rsp_attention_kv.S']:shutil.copyfile(source/KERNEL/n,source/CORE/n)
    # Independent CPU oracle has no timing patch; baseline uses unmodified SOL4,
    # fixed softmax uses its exact changed-contract reference and local error gate.
    hostsrc=source/CORE/'reference_core.c';hostsrc.write_bytes(numerical_core)
    host=out/'host_reference'
    hostextra=([str(source/CORE/'softmax_adapter.c'),str(source/'benchmarks/n64/sol5_softmax/sol5_softmax_ref.c'),str(source/'benchmarks/n64/sol5_softmax/sol5_softmax_convert.c')] if a.fixed_softmax else [])
    if a.batch_linears:hostextra.append(str(source/CORE/'batch_adapter.c'))
    if a.fixed_norm:hostextra += [str(source/CORE/'norm_adapter.c'),str(source/'benchmarks/n64/sol5_vector_ops/sol5_normq_ref.c')]
    if a.fixed_rope:hostextra += [str(source/CORE/'rope_adapter.c'),str(source/'benchmarks/n64/sol5_rope/sol5_rope_ref.c')]
    if a.fixed_swiglu:hostextra += [str(source/CORE/'swiglu_adapter.c'),str(source/'benchmarks/n64/sol5_swiglu/sol5_swiglu_ref.c')]
    if a.fixed_quant:hostextra += [str(source/CORE/'quant_adapter.c'),str(source/'benchmarks/n64/sol5_vector_ops/sol5_quant_ref.c')]
    if a.fused_swiglu_quant:hostextra += [str(source/CORE/'fusion_adapter.c')]
    subprocess.run(['clang','-std=c17','-O2','-fno-fast-math','-ffp-contract=off',str(hostsrc),str(source/CORE/'host_test.c')]+hostextra+['-lm','-o',str(host)],check=True)
    expected={'blob_sha256':sha(weights),'results':[],'oracle':('SOL5_fixed_softmax_contract_CPU_with_local_relative_L1_gate_0.006' if a.fixed_softmax else 'SOL5_fixed_norm_C_CPU_backend_with_local_relative_L1_gate_0.006' if a.fixed_norm else 'SOL5_fixed_rope_C_CPU_backend_with_local_relative_L1_gate_0.006' if a.fixed_rope else 'SOL5_fixed_swiglu_C_CPU_backend_with_local_relative_L1_gate_0.006' if a.fixed_swiglu else 'unmodified_committed_SOL4_C_CPU_backend'),'source_commit':ref,'swiglu_contract':'prepared_q14_bf32_v2' if a.fixed_swiglu else 'SOL4_FP32','rope_contract':'q14_q15_v1' if a.fixed_rope else 'SOL4_FP32','norm_contract':'q14_bfp_v1' if a.fixed_norm else 'SOL4_FP32','softmax_contract':'q8_bf_v1' if a.fixed_softmax else 'SOL4_FP32'}
    expected['quant_contract']='q24_standalone_v1' if a.fixed_quant else 'SOL4_FP32'
    if a.fixed_quant and expected['oracle']=='unmodified_committed_SOL4_C_CPU_backend':expected['oracle']='SOL5_fixed_quant_C_CPU_backend_with_local_relative_L1_gate_0.006'
    cached=json.loads(a.oracle_cache.read_text()) if a.oracle_cache else None
    if cached is not None:
        validate_oracle_cache(cached,expected,[p['ids'] for p in prompts['prompts']])
    for i,p in enumerate(prompts['prompts']):
        if cached is not None:
            expected['results'].append(cached['results'][i]);continue
        ids=out/f'prompt_{i}.txt';ids.write_text(' '.join(map(str,p['ids']))+'\n')
        print(f'Host full-context reference {i+1}/{len(prompts["prompts"])}: {p["name"]}',flush=True)
        cp=subprocess.run([str(host),str(a.export_dir/'weights.bin'),str(ids),'1'],text=True,capture_output=True)
        (out/f'host_reference_{i}.log').write_text(cp.stdout+cp.stderr)
        cp.check_returncode()
        rows=[line.split() for line in cp.stdout.splitlines()]
        if len(rows)!=1:raise ValueError('host oracle output count')
        expected['results'].append({'name':p['name'],'ids':p['ids'],'tokens':[int(rows[0][0])],'logit_crc32':[rows[0][1]]})
    (out/'expected.json').write_text(json.dumps(expected,indent=2)+'\n')
    hashes={p:sha(b) for p,b in files.items()}
    hashes['weights.bin']=sha(weights);hashes['prompts.bin']=sha(pbin)
    hashes['expected.json']=sha((out/'expected.json').read_bytes())
    fingerprint=sha(json.dumps(hashes,sort_keys=True).encode());bid='t64rom1:e2e'+fingerprint[:20]
    work=out/'native';work.mkdir()
    fs=work/'obj/fsroot';fs.mkdir(parents=True);(fs/'weights.bin').write_bytes(weights);(fs/'prompts.bin').write_bytes(pbin)
    # Native make cannot parse SOURCE_DIR paths containing spaces.
    TASK_TMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sol5-native-',dir=TASK_TMP) as scratch:
        stage=Path(scratch)/'source';shutil.copytree(source,stage)
        tempwork=Path(scratch)/'work';shutil.copytree(work,tempwork)
        rel_stage=os.path.relpath(stage,tempwork)
        make_env=dict(env,N64_INST=os.path.relpath(inst,tempwork))
        subprocess.run(['make','-f',str(Path(rel_stage)/CORE/'Makefile'),'-j4',f'PROJECT_ROOT={rel_stage}',f'ROM_BUILD_ID={bid}','all'],cwd=tempwork,env=make_env,check=True)
        shutil.copytree(tempwork,work,dirs_exist_ok=True)
        for name in ['e2e_decoder_v1.z64','obj/e2e_decoder_v1.elf']:shutil.copyfile(tempwork/name,out/Path(name).name)
    rom=out/'e2e_decoder_v1.z64';elf=out/'e2e_decoder_v1.elf'
    subprocess.run(['python3',str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
    data=bytearray(rom.read_bytes());data[:4]=bytes.fromhex('801f0705');rom.write_bytes(data)
    woff=data.find(weights[:1024])
    if woff<0 or data.find(weights[:1024],woff+1)>=0:raise ValueError('nonunique weights ROM offset')
    meta={'schema':'tensor64-e2e-decoder-build-v1','rom_build_id':bid,'rom_sha256':sha(data),
        'elf_sha256':sha(elf.read_bytes()),'rom_bytes':len(data),'expected_sha256':hashes['expected.json'],'weights_rom_offset':woff,
        'weights_sha256':sha(weights),'weights_crc32':f'{zlib.crc32(weights)&0xffffffff:08x}',
        'prompts_sha256':sha(pbin),'prompts_crc32':f'{zlib.crc32(pbin)&0xffffffff:08x}',
        'n_prompts':len(prompts['prompts']),'gen_tokens':1,'ffn':1024,'loops':4,
        'checkpoint_sha256':wm['checkpoint_sha256'],'source_sha256':hashes,'source_fingerprint':fingerprint,
        'video_heartbeat_hz':1,'quant_code_alignment_bytes':4096 if a.quant_code_align else 0,'layout_pad':layout_pad,
        'baseline_source_commit':ref,'kernel_source':a.kernel_source,'harness':'sol5_full_context_v1','softmax_contract':'q8_bf_v1' if a.fixed_softmax else 'SOL4_FP32','batch_linears':a.batch_linears,'swiglu_contract':'prepared_q14_bf32_v2' if a.fixed_swiglu else 'SOL4_FP32','rope_contract':'q14_q15_v1' if a.fixed_rope else 'SOL4_FP32','norm_contract':'q14_bfp_v1' if a.fixed_norm else 'SOL4_FP32',
        'gemv_overlay_origin':str(a.gemv_overlay.resolve()) if a.gemv_overlay else KERNEL+'rsp_scaled_i4.S@'+ref,
        'gemv_variant':'sol6_repacked_scales_modular_carry' if a.sol6_gemv else 'baseline',
        'profile_contract':{'norm':'fused_rmsnorm_quant_including_setup_and_scale_handoff','quant':'standalone_only',
            'embed':'token_plus_step_embeddings','act':'swiglu_plus_both_residuals'},
        'physical_upload_performed':False,'physical_measurement_taken':False,'full_context':128,
        'aux_policy':'IRQ and explicit polls between all prefill/decode tokens and in terminal idle',
        'commit_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    if a.vi_mode_word:
        meta['video_heartbeat_hz']=0
        meta['vi_mode_word']=True
    meta['quant_contract']='q24_standalone_v1' if a.fixed_quant else 'SOL4_FP32'
    meta['swiglu_execution']='integer_bfp24_quant_one_fence' if a.fused_swiglu_quant else 'direct_fp32_rsp' if a.direct_swiglu else 'prepared_cpu'
    if a.fused_swiglu_quant:meta['profile_contract']['act']='swiglu_plus_both_residuals_and_ffn_quant'
    meta['gcc']=subprocess.check_output([str(inst/'bin/mips64-elf-gcc'),'--version'],text=True).splitlines()[0]
    meta['n64_mk_sha256']=sha((inst/'include/n64.mk').read_bytes())
    meta['libdragon_sha256']=sha((inst/'mips64-elf/lib/libdragon.a').read_bytes())
    meta['cflags']='-O2 -fno-fast-math -ffp-contract=off'
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    (out/'prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')
    if HARNESS.read_bytes()!=original_harness:raise ValueError('harness changed while building')
    if any((ROOT/N64/n).read_bytes()!=files[N64+n] for n in recovery_names):raise ValueError('recovery implementation changed during build')
    if a.gemv_overlay and a.gemv_overlay.read_bytes()!=files[KERNEL+'rsp_scaled_i4.S']:raise ValueError('GEMV overlay changed while building')
    if a.fixed_softmax and (any((a.softmax_overlay if n=='rsp_sol5_softmax.S' and a.softmax_overlay else ROOT/'benchmarks/n64/sol5_softmax'/n).read_bytes()!=files['benchmarks/n64/sol5_softmax/'+n] for n in softnames) or any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['softmax_adapter.c','softmax_adapter.h'])):raise ValueError('softmax input changed during build')
    if a.fixed_swiglu and (any((ROOT/'benchmarks/n64/sol5_swiglu'/n).read_bytes()!=files['benchmarks/n64/sol5_swiglu/'+n] for n in swignames) or any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['swiglu_adapter.c','swiglu_adapter.h'])):raise ValueError('SwiGLU input changed during build')
    if a.fixed_quant and (any((ROOT/'benchmarks/n64/sol5_vector_ops'/n).read_bytes()!=files['benchmarks/n64/sol5_vector_ops/'+n] for n in quantnames) or any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['quant_adapter.c','quant_adapter.h'])):raise ValueError('quant input changed during build')
    if a.fused_swiglu_quant and any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['fusion_adapter.c','fusion_adapter.h']):raise ValueError('fusion input changed during build')
    if a.fixed_rope and (any((ROOT/'benchmarks/n64/sol5_rope'/n).read_bytes()!=files['benchmarks/n64/sol5_rope/'+n] for n in ropenames) or any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['rope_adapter.c','rope_adapter.h'])):raise ValueError('RoPE input changed during build')
    if a.fixed_norm and (any((a.norm_overlay if n=='rsp_sol5_normq.S' and a.norm_overlay else ROOT/'benchmarks/n64/sol5_vector_ops'/n).read_bytes()!=files['benchmarks/n64/sol5_vector_ops/'+n] for n in normnames) or any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['norm_adapter.c','norm_adapter.h'])):raise ValueError('norm input changed during build')
    if a.batch_linears and any((HARNESS.parent/n).read_bytes()!=files[CORE+n] for n in ['batch_adapter.c','batch_adapter.h','batch_backend.inc']):raise ValueError('batch input changed during build')
    if a.kernel_source=='working' and any((ROOT/KERNEL/n).read_bytes()!=files[KERNEL+n] for n in KERNEL_NAMES):raise ValueError('working kernels changed during build')
    print(json.dumps({'build':str(out),'rom_sha256':meta['rom_sha256'],'build_id':bid,'expected':str(out/'expected.json')},indent=2),flush=True)

if __name__=='__main__':main()
