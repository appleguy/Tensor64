#!/usr/bin/env python3
"""Build the synthetic G3 stream runtime using the existing x5v6 pipeline.

This wrapper installs narrow staging hooks in-process. The upstream builder and
its default behavior remain unchanged; all modified sources live in the build.
"""
from pathlib import Path
import hashlib
import os
import re
import struct
import subprocess
import sys
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_heldout_x5_v6 as upstream
from scripts import build_g3_champ16k_runtime_v1 as assets
import numpy as np
from codesign.tools.sol11_sd_bank import architecture_geometry
from scripts.g3_pi_timing import FAST, SLOW, check_extra_flags, check_timing, manifest_timing
from codesign.binding_chain_750 import stage_attention_fusion as fused_attn
from codesign.binding_chain_750.lever2 import stage_kbank1024
from codesign.binding_chain_750.lever4 import stage_runahead
from codesign.tick_e2e.probe_attn_chunk import stage_probe

HERE = ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1'
spec = importlib.util.spec_from_file_location('g3_stage', HERE / 'stage_decoder.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
spec = importlib.util.spec_from_file_location('g3_sol11', HERE / 'configure_sol11.py')
sol11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol11)
spec = importlib.util.spec_from_file_location('g3_sustained_host', HERE / 'stage_sustained_host.py')
sustained_host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sustained_host)
spec = importlib.util.spec_from_file_location('g3_sustained_kv', HERE / 'stage_sustained_kv.py')
sustained_kv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sustained_kv)
spec = importlib.util.spec_from_file_location('g3_sustained_profile', HERE / 'stage_sustained_profile.py')
sustained_profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sustained_profile)
spec = importlib.util.spec_from_file_location('g3_sustained_guest', HERE / 'stage_sustained_guest.py')
sustained_guest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sustained_guest)
spec = importlib.util.spec_from_file_location('g3_t75', HERE / 'stage_t75.py')
t75_stage = importlib.util.module_from_spec(spec); spec.loader.exec_module(t75_stage)
spec = importlib.util.spec_from_file_location('g3_resident_prefix', HERE / 'stage_resident_prefix.py')
resident_prefix = importlib.util.module_from_spec(spec); spec.loader.exec_module(resident_prefix)
spec = importlib.util.spec_from_file_location('g3_resident_tensors', HERE / 'stage_resident_tensors.py')
resident_tensors = importlib.util.module_from_spec(spec); spec.loader.exec_module(resident_tensors)
RESIDENT_PREFIX = False
RESIDENT_TENSORS = False
RESIDENT_TENSOR_PLAN = None
T75 = False
ATTN_TAIL_CLEAR = False
ATTN_PIPELINE = False
ATTN_FUSED = False
ATTN_KBANK_1024 = False
ATTN_RUNAHEAD = 0
ATTN_CHUNK_PROBE = False
ATTN_CHUNK_STUB = False
FPGA_PROF = False
FFN_OVERLAP = False
FFN_TILE = False
SD_BASE = 8192
G3_VOCAB = 16384  # set from the --g3-architecture vocab_size (8192 for the D640 8K tokenizer)
SD_EXTENTS = None
SD_GEOMETRY = None
PHYSICAL = False
SUSTAINED_HOST = False
SUSTAINED = False
SUSTAINED_DEBUG = False
SUSTAINED_PROFILE = False
INPUT_ROW_CACHE = False
SD_ROWS_LBA = None  # --g3-sd-rows-lba N: rows extent LBA (default: guest header's 1048576)
ROWS_ON_SD = False  # --g3-rows-on-sd: g3_rows.bin read from microSD (LBA G3_SD_ROWS_LBA), not in ROM
INPUT_CACHE_WAYS = 1
TRAINED_ROUTER_ONLY = False
NO_TRACE_BUFFER = False
TWO_SLOT_RING = False
EXPERT_SLOTS = 0   # --g3-expert-slots N (<3): split ring, 3 shared slots + N expert slots
RSP_ATTN_SCHED = False
RSP_GEMV_SCHED = False
RSP_GEMV_PAIRED = False
CPU_GEMV_SPLIT = False
TILE_EPILOGUE = False
INPUT_PRIORITY = False
HEAD_B_PI = False   # --g3-head-b-pi: head B streamed from the cart image over PI (b-7bk.8.17)
RUNTIME_GUARD = False
GUARD_PROFILE = False
RING_REGIONS = False
SD_VERIFY_REUSE = False
RESOURCE_SAMPLE = False
STACK_PAINT = False
EDGE_TRACE = False
EDGE_RING_PROBE = False
EDGE_GROUP_COUNT = False
RSP_GROUP_TRACE = False
RSP_TRACE_TOKEN = 127
EDGE_TOKEN_SUMMARY = False
EDGE_STALL_PROBE = False
EDGE_STALL_EMU = False
EDGE_TOKEN_EVENTS = False
EDGE_STAGE_ACC = False
INSITU_GROUP = False
ATTN_ALIGN_1024 = False
ROUTER_PAYLOAD = None
TRAINED_EXPORT = None
TRAINED_MANIFEST = None
PI_BASELINE = FAST
ALLOW_PI_DRIFT = False

# The upstream manifest assumes the historical fixed LBA; rewrite the in-memory
# manifest before it is serialized so the build records its actual SD ABI.
old_json_write = upstream.w7.json_write
def g3_json_write(path, value):
    if Path(path).name == 'manifest.json' and isinstance(value, dict) and value.get('engram') == 'real':
        layout = value['engram_layout']
        layout['start_lba'] = SD_BASE
        layout['last_lba'] = SD_BASE + sol11.geometry_sectors(SD_GEOMETRY) - 1
        layout['missing_context_token'] = G3_VOCAB
        layout['sd_index_contract'] = 'g3-sol11-full-128-slot-v1'
        if SD_GEOMETRY is not None:
            r = SD_GEOMETRY['rows']
            layout.update(rows_per_table=r, rows_o2=r[0], rows_o3=r[4],
                          per_sector=15, stride=34, entry_bytes=34,
                          sectors_o2=(r[0]+14)//15, sectors_o3=(r[4]+14)//15,
                          sectors_needed=sol11.geometry_sectors(SD_GEOMETRY),
                          row='32B INT4 + exact BE IEEE-754 FP16 scale',
                          sd_index_contract='g3-trained-full-packed15-v1',
                          architecture_max_seq_len=SD_GEOMETRY['architecture_max_seq_len'],
                          architecture_sha256=SD_GEOMETRY['architecture_sha256'])
        if SD_EXTENTS is not None:
            layout['sector_extents'] = SD_EXTENTS
            layout['last_lba'] = max(lba + n - 1 for lba, n in SD_EXTENTS)
    return old_json_write(path, value)
upstream.w7.json_write = g3_json_write


def compact_resident(blob):
    parts = [b'', b''] + [assets.section(blob, i) for i in range(2, 5)]
    out = bytearray(64)
    out[:8] = b'T64X5R01'
    struct.pack_into('>I', out, 8, 5)
    for i, data in enumerate(parts):
        out.extend(bytes((-len(out)) % 64))
        struct.pack_into('>II', out, 16 + i * 8, len(out), len(data))
        out.extend(data)
    return bytes(out)


# The host oracle executes on this Mac; preserve the decoder's strict floating
# point flags while compiling for the actual host CPU, not a generic binary.
old_run = subprocess.run
def native_run(argv, *args, **kwargs):
    if isinstance(argv, list) and argv and Path(str(argv[0])).name == 'cc' and '-std=c11' in argv:
        argv = [argv[0], '-mcpu=native', *argv[1:]]
    return old_run(argv, *args, **kwargs)
subprocess.run = native_run

old_generate = upstream.generate_inputs
payload = {}
host_head = None
def geom_d_e():
    """(d_model, num_experts) from the architecture; D512/E10 without one."""
    return (SD_GEOMETRY['d_model'], SD_GEOMETRY['num_experts']) if SD_GEOMETRY else (512, 10)


def generate(*args, **kwargs):
    global host_head, RESIDENT_TENSOR_PLAN
    D, E = geom_d_e()
    upstream.base.set_d_model(D)
    widths = (SD_GEOMETRY['shared_ffn_hidden'], SD_GEOMETRY['expert_ffn_hidden']) if SD_GEOMETRY else (704, 640)
    if tuple(args[2:7]) != (5, 2, E, *widths):
        raise ValueError('G3 runtime geometry disagrees with architecture')
    if kwargs.get('vocab', 8192) != G3_VOCAB:
        raise ValueError(f'G3 runtime vocab disagrees with architecture ({G3_VOCAB})')
    if TRAINED_EXPORT is not None:
        from scripts.g3_trained_assets import oracle_inputs
        result = oracle_inputs(TRAINED_EXPORT, widths[0], widths[1], args[1], E)
        for g, gap in upstream.MOE_GAPS.items():
            if gap:
                blob = bytearray(result['x5_cores'][g])
                records = upstream.moe.validate_group(blob, E, widths[1])
                offset = records[1]['shared_off']
                blob[offset:offset] = bytes(gap)
                for header_offset in (32, 40):
                    struct.pack_into('>I', blob, header_offset, struct.unpack_from('>I', blob, header_offset)[0] + gap)
                upstream.moe.validate_group(blob, E, widths[1])
                result['x5_cores'][g] = bytes(blob)
        payload['g3_rows.bin'] = (TRAINED_EXPORT / 'g3_rows.bin').read_bytes()
        host_head = (TRAINED_EXPORT / 'z3_head.bin').read_bytes()
        ha, hs = 128 * D // 2, 128 * D // 256
        ac, asc = host_head[:ha], host_head[ha:ha + hs]
        bc, bsc = host_head[ha + hs:ha + hs + G3_VOCAB * 64], host_head[ha + hs + G3_VOCAB * 64:]
        if RSP_GEMV_PAIRED:
            from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix, pack_core
            result['x5_cores'] = [pack_core(blob, upstream.base.MAT_SHAPE, args[4], args[6], upstream.moe)
                                  for blob in result['x5_cores']]
            payload['z3_head.bin'] = pack_matrix(ac,128,D) + asc + pack_matrix(bc,G3_VOCAB,128) + bsc
        else:
            payload['z3_head.bin'] = host_head
        payload['g3_router.bin'] = ROUTER_PAYLOAD
        if RESIDENT_TENSORS:
            RESIDENT_TENSOR_PLAN = resident_tensors.make_plan()
            packed, resident_parts = [], []
            for group, core in enumerate(result['x5_cores']):
                packed_core, resident_part = resident_tensors.repack_group(core, group, RESIDENT_TENSOR_PLAN)
                packed.append(packed_core); resident_parts.append(resident_part)
            resident_blob = b''.join(resident_parts)
            if len(resident_blob) != RESIDENT_TENSOR_PLAN['resident_bytes']:
                raise ValueError('resident asset size disagrees with optimized plan')
            payload['g3_resident_tensors.bin'] = resident_blob
            result['x5_cores'] = packed
        return result
    result = old_generate(*args, **kwargs)
    resident = result['x5_resident']
    payload['g3_rows.bin'] = assets.packed_rows(assets.section(resident, 0), assets.section(resident, 1), D)
    rng = np.random.default_rng(args[0] + 70)
    ac, asc = assets.rand_mat(rng, 128, D, 0.5 / np.sqrt(D))
    bc, bsc = assets.rand_mat(rng, G3_VOCAB, 128, 0.5 / np.sqrt(128))
    host_head = ac + asc + bc + bsc
    if RSP_GEMV_PAIRED:
        from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix, pack_core
        result['x5_cores'] = [pack_core(blob, upstream.base.MAT_SHAPE, args[4], args[6], upstream.moe)
                              for blob in result['x5_cores']]
        payload['z3_head.bin'] = pack_matrix(ac, 128, D) + asc + pack_matrix(bc, G3_VOCAB, 128) + bsc
    else:
        payload['z3_head.bin'] = host_head
    if ROUTER_PAYLOAD is not None: payload['g3_router.bin'] = ROUTER_PAYLOAD
    result['x5_resident'] = compact_resident(resident)
    return result
upstream.generate_inputs = generate

old_engram_assets = upstream.engram_real_assets
def engram_assets(seed):
    if TRAINED_EXPORT is None:
        return old_engram_assets(seed)
    return {name: (TRAINED_EXPORT / name).read_bytes()
            for name in ('engram_kv_fused.bin', 'engram_norms.bin')}
upstream.engram_real_assets = engram_assets

old_stage = upstream.staged_source
def instrument_group_counter(asm):
    """Count completed paired groups in unused overlay DMEM, preserving live registers."""
    start = 'ScaledGemv_Batch:\n move s7, ra\n'
    # Before the D512/D640 conditional tail, so D640's serialized-DMA path
    # increments too. D512 compiles to exactly the old pre-swap instruction
    # stream, even though the source now has conditional memory maps.
    group_done = '\n#if E_D_CFG == 640\n /* The only W0 DMA is issued AFTER the preceding K group\'s VU reads. */\n'
    legacy_tail = '\n move t0, s3\n move s3, k0\n'
    if asm.count(start) != 1 or asm.count(group_done) != 1 or asm.count(legacy_tail) != 1:
        raise ValueError('group counter assembly drift')
    asm = asm.replace(start, start + ' li t0, GV_PARAM\n lw t1, 40(t0)\n sw t1, 44(t0)\n sw zero, 40(t0)\n', 1)
    return asm.replace(group_done, '\n li t0, GV_PARAM\n lw t1, 40(t0)\n addiu t1, t1, 1\n sw t1, 40(t0)\n' + group_done, 1)

def patch_fast_lrintf(source, hashes):
    kh = source / 'benchmarks/n64/kernels/t64_kernels.h'
    kh_text = kh.read_text()
    anchor = '#ifdef __cplusplus\nextern "C" {\n#endif\n'
    helper = (
        '\n/* VR4300 COP1 conversion uses the caller\'s FCSR rounding mode, just as\n'
        ' * lrintf does. Quantization inputs are finite and within signed 32-bit range.\n'
        ' * The host oracle deliberately stays on libm to detect guest drift in Ares. */\n'
        'static inline long t64_fast_lrintf(float x) {\n'
        '#if defined(__mips__)\n'
        '    int32_t out;\n'
        '    __asm__ volatile("cvt.w.s %1, %1\\n\\tmfc1 %0, %1"\n'
        '                     : "=r"(out), "+f"(x));\n'
        '    return (long)out;\n'
        '#else\n'
        '    return lrintf(x);\n'
        '#endif\n'
        '}\n'
    )
    if kh_text.count(anchor) != 1 or kh_text.count('lrintf(y)') != 1:
        raise ValueError('fast lrintf header drift')
    kh_text = kh_text.replace(anchor, anchor + helper, 1).replace('lrintf(y)', 't64_fast_lrintf(y)', 1)
    kh.write_text(kh_text)
    hashes['g3_source:fast_lrintf_t64_kernels.h'] = hashlib.sha256(kh_text.encode()).hexdigest()

    for rel, expected in [
        ('benchmarks/n64/kernels/norm_quant.c', 8),
        ('benchmarks/n64/kernels/attn_gqa.c', 2),
        ('benchmarks/n64/kernels/kv_store.c', 2),
        (f'{upstream.CORE}/e2e_core.c', 2),
    ]:
        p = source / rel
        body = p.read_text()
        if body.count('lrintf(') != expected:
            raise ValueError(f'fast lrintf drift in {rel}: {body.count("lrintf(")} != {expected}')
        body = body.replace('lrintf(', 't64_fast_lrintf(')
        p.write_text(body)
        hashes[f'g3_source:fast_lrintf_{p.name}'] = hashlib.sha256(body.encode()).hexdigest()


def staged(source, *args, **kwargs):
    hashes = old_stage(source, *args, **kwargs)
    if RUNTIME_GUARD:
        # Guard code changes link layout; keep the quantizer off lrintf's
        # direct-mapped I-cache lines (the builder still checks the result).
        norm = source / 'benchmarks/n64/kernels/norm_quant.c'
        old = 'bool t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {'
        body = norm.read_text()
        if body.count(old) != 1: raise ValueError('guard quantizer alignment drift')
        body = body.replace(old, 'bool __attribute__((aligned(4096))) t64_quantize_act(const float *x, unsigned cols, t64_quant *q) {', 1)
        norm.write_text(body)
        hashes['g3_source:guard_quant_alignment'] = hashlib.sha256(body.encode()).hexdigest()
    if RSP_GEMV_SCHED:
        target = source / upstream.CORE / 'rsp_scaled_i4.S'
        if hashlib.sha256(target.read_bytes()).hexdigest() != '81edb30a260fa62bae6fa8ed41828e0ff0afd20c389b6a180032a0905365cdb7':
            raise ValueError('pinned GEMV overlay drift')
        blob = (HERE / 'rsp_scaled_i4_sched.S').read_bytes()
        target.write_bytes(blob)
        hashes['g3_source:rsp_scaled_i4_sched.S'] = hashlib.sha256(blob).hexdigest()
        if RSP_GEMV_PAIRED:
            blob = (HERE / 'rsp_scaled_i4_paired.S').read_bytes()
            target.write_bytes(blob)
            hashes['g3_source:rsp_scaled_i4_paired.S'] = hashlib.sha256(blob).hexdigest()
            hashes['g3_source:pack_paired_gemv.py'] = hashlib.sha256((HERE / 'pack_paired_gemv.py').read_bytes()).hexdigest()
        if CPU_GEMV_SPLIT:
            blob = (HERE / 'rsp_scaled_i4_split.S').read_bytes()
            target.write_bytes(blob)
            hashes['g3_source:rsp_scaled_i4_split.S'] = hashlib.sha256(blob).hexdigest()
    if TILE_EPILOGUE:
        target = source / upstream.CORE / 'rsp_scaled_i4.S'
        asm = target.read_text()
        old = ' RSPQ_DefineCommand ScaledGemv_Batch, 32\n'
        if asm.count(old) != 1: raise ValueError('tile fence header drift')
        # rspq_write(overlay, 2, 0) emits one word: arg0 is embedded in it.
        # An 8-byte descriptor consumes the following syncpoint command.
        asm = asm.replace(old, old + ' RSPQ_DefineCommand ScaledGemv_FenceInit, 4\n', 1)
        old = ' bnez t2, .Lbatch_chunk_wait_idle\n nop\n vxor $v00'
        if asm.count(old) != 1: raise ValueError('tile fence loop drift')
        asm = asm.replace(old, ' bnez t2, .Lbatch_chunk_wait_idle\n nop\n li t4, GV_PARAM\n sw s2, 36(t4)\n vxor $v00', 1)
        old = ' jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop'
        if asm.count(old) != 1: raise ValueError('tile fence final drift')
        asm = asm.replace(old, ' jal DMAWaitIdle\n nop\n li t4, GV_PARAM\n sw s2, 36(t4)\n move ra, s7\n jr ra\n nop', 1)
        asm += '\nScaledGemv_FenceInit:\n li t0, GV_PARAM\n sw zero, 36(t0)\n jr ra\n nop\n'
        if EDGE_GROUP_COUNT:
            # GV_PARAM+36 belongs to the tile fence; +40/+44 hold current/previous counts.
            # s5 is the live next-weight pointer, so count in saved DMEM.
            asm = instrument_group_counter(asm)
        if RSP_GROUP_TRACE:
            from benchmarks.n64.g3_champ16k_runtime_v1.rsp_group_trace_build import instrument
            asm = instrument(asm)
            content = (HERE / 'rsp_group_trace_capture.h').read_bytes()
            (source / upstream.CORE / 'g3_rsp_group_trace_capture.h').write_bytes(content)
            hashes['g3_source:rsp_group_trace_capture'] = hashlib.sha256(content).hexdigest()
        target.write_text(asm)
        hashes['g3_source:tile_fence'] = hashlib.sha256(asm.encode()).hexdigest()
        cdir = source / upstream.CORE
        content = (HERE / 'tile_epilogue.h').read_bytes()
        if RSP_GROUP_TRACE:
            old = b'    rspq_write(scaled_overlay,1,w7_phys24(m->codes)'
            if content.count(old) != 1: raise ValueError('RSP trace tile enqueue drift')
            content = content.replace(old, b'    unsigned g3_cmd=g3_rsp_command_begin(m->rows,m->cols);\n' + old, 1)
            old = b'    if (stream.policy == POL_SD_SCHED && sd_pending &&'
            if content.count(old) != 1: raise ValueError('RSP trace tile completion drift')
            content = content.replace(old, b'    g3_rsp_command_end(g3_cmd);\n' + old, 1)
        if EDGE_GROUP_COUNT:
            content = b'#define G3_EDGE_GROUP_COUNT 1\n' + content
        (cdir / 'g3_tile_epilogue.h').write_bytes(content)
        hashes['g3_source:tile_epilogue'] = hashlib.sha256(content).hexdigest()
        path = cdir / 'e2e_core.h'
        stage.replace_once(path, '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);',
            '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);\n'
            '    bool (*gemv_tile)(void *ctx, const e_mat *m, const e_quant *q, float *out);')
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, '    bool ok = true;\n    TICK(s, S_GEMV, ok = be->gemv(be->ctx ? be->ctx : s, m, q, s->q6));',
            '    if (be->gemv_tile) return be->gemv_tile(be->ctx ? be->ctx : s,m,q,out);\n'
            '    bool ok = true;\n    TICK(s, S_GEMV, ok = be->gemv(be->ctx ? be->ctx : s, m, q, s->q6));')
    if RSP_ATTN_SCHED:
        target = source / upstream.CORE / 'rsp_attention_kv.S'
        if hashlib.sha256(target.read_bytes()).hexdigest() != 'a4c7f3c0d6456b5582393906d964e4b63ba892e832d2d3a4ab87f6cf985969f0':
            raise ValueError('pinned attention overlay drift')
        blob = (HERE / 'rsp_attention_kv_sched.S').read_bytes()
        if ATTN_FUSED: blob = fused_attn.patch_rsp(blob)
        if ATTN_KBANK_1024: blob = stage_kbank1024.patch_rsp(blob)
        if ATTN_CHUNK_PROBE: blob = stage_probe.patch_rsp(blob.decode(), stub=ATTN_CHUNK_STUB).encode()
        target.write_bytes(blob)
        hashes['g3_source:rsp_attention_kv_sched.S'] = hashlib.sha256(blob).hexdigest()
        if ATTN_KBANK_1024:
            hashes['g3_source:attention_kbank1024'] = hashlib.sha256(Path(stage_kbank1024.__file__).read_bytes()).hexdigest()
    stage.stage(source)
    if ATTN_CHUNK_PROBE or FPGA_PROF:
        probe_dir = ROOT / 'codesign/tick_e2e/probe_attn_chunk'
        files = (['g3_attn_chunk_probe.h'] if ATTN_CHUNK_PROBE else []) + (['g3_fpga_prof_probe.h'] if FPGA_PROF else [])
        if FPGA_PROF: files.append('t64_fpga_prof.h')
        for name in files:
            content = ((ROOT / 'benchmarks/n64/sc64_profiler_probe' / name) if name == 't64_fpga_prof.h' else probe_dir / name).read_bytes()
            (source / upstream.CORE / name).write_bytes(content)
            hashes['g3_source:probe:' + name] = hashlib.sha256(content).hexdigest()
    if CPU_GEMV_SPLIT:
        blob = (HERE / 'g3_cpu_split.h').read_bytes()
        (source / upstream.CORE / 'g3_cpu_split.h').write_bytes(blob)
        hashes['g3_source:g3_cpu_split.h'] = hashlib.sha256(blob).hexdigest()
    if ROUTER_PAYLOAD is not None:
        spec = importlib.util.spec_from_file_location('g3_trained_router_stage', HERE / 'stage_trained_router.py')
        router_stage = importlib.util.module_from_spec(spec); spec.loader.exec_module(router_stage)
        router_stage.stage(source)
        if TRAINED_ROUTER_ONLY:
            path = source / upstream.CORE / 'e2e_core.c'
            stage.replace_once(path,
                'int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits) {',
                'int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits) {\n'
                '    if (!m || !m->g3_router_asset) return -1; /* no synthetic-router fallback */')
        hashes['g3_source:trained_router'] = hashlib.sha256((HERE / 'trained_router.h').read_bytes() + (HERE / 'stage_trained_router.py').read_bytes()).hexdigest()
    cdir = source / upstream.CORE
    if RSP_GROUP_TRACE:
        # Token-127 per-op CPU stamps (kind 10/11) in e_step head/post; trace ROM only.
        (cdir / 'g3_cpu_op.h').write_text('#ifdef __mips__\nvoid g3_cpu_ev_ext(unsigned kind, unsigned arg);\n#ifndef G3_OP_B\n'
            '#define G3_OP_B(id) g3_cpu_ev_ext(10,(id))\n#define G3_OP_E(id) g3_cpu_ev_ext(11,(id))\n#endif\n'
            '#else\n#define G3_OP_B(id) ((void)0)\n#define G3_OP_E(id) ((void)0)\n#endif\n')
        path = cdir / 'e2e_core.c'
        for old, new in (
            ('#include "g3_trained_router.h"', '#include "g3_trained_router.h"\n#include "g3_cpu_op.h"'),
            ('    memcpy(s->moe_current, s->moe_next, E_LAYERS);\n    if (m->g3_router_asset) memcpy(s->g3_gate_current,s->g3_gate_next,sizeof s->g3_gate_current);\n',
             '    G3_OP_B(1);\n    memcpy(s->moe_current, s->moe_next, E_LAYERS);\n    if (m->g3_router_asset) memcpy(s->g3_gate_current,s->g3_gate_next,sizeof s->g3_gate_current);\n    G3_OP_E(1);\n'),
            ('            if (!m->g3_read_input(m->g3_input_ctx, token, s->x)) return -1;',
             '            G3_OP_B(2); bool g3_in_ok = m->g3_read_input(m->g3_input_ctx, token, s->x); G3_OP_E(2);\n            if (!g3_in_ok) return -1;'),
            ('                    float src[E_D], tmp[E_D];\n', '                    float src[E_D], tmp[E_D];\n                    G3_OP_B(3);\n'),
            ('                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);\n                } else {',
             '                    G3_OP_E(3); G3_OP_B(4);\n                    if (be->moe_routes_ready) be->moe_routes_ready(be->ctx,s->pos+1u,s->moe_next,E_LAYERS);\n                    G3_OP_E(4);\n                } else {'),
            ('    if (m->is_streamed && be->token_end && !be->token_end(be->ctx, (e_model *)m)) return -1;',
             '    G3_OP_B(5); bool g3_te_ok = !(m->is_streamed && be->token_end && !be->token_end(be->ctx, (e_model *)m)); G3_OP_E(5);\n    if (!g3_te_ok) return -1;'),
            ('        e_quant *q = &s->quant; bool ok = true;\n', '        e_quant *q = &s->quant; bool ok = true;\n        G3_OP_B(6);\n'),
            ('        if (!ok) return -1;\n        if (m->g3_read_input) {', '        G3_OP_E(6);\n        if (!ok) return -1;\n        if (m->g3_read_input) {'),
            ('            TICK(s, S_HEAD, best = g3_rank_head(', '            G3_OP_B(7);\n            TICK(s, S_HEAD, best = g3_rank_head('),
            ('q, s->q6, rank, s->logits));', 'q, s->q6, rank, s->logits)); G3_OP_E(7);'),
        ):
            stage.replace_once(path, old, new)
        path = cdir / 'g3_rank_head.h'
        stage.replace_once(path, '#include "e2e_core.h"', '#include "e2e_core.h"\n#include "g3_cpu_op.h"')
        stage.replace_once(path, '    f = q->scale / 64.0f;\n    int best = 0;', '    f = q->scale / 64.0f;\n    int best = 0;\n    G3_OP_B(8);')
        stage.replace_once(path, '    return best;\n}', '    G3_OP_E(8);\n    return best;\n}')
        hashes['g3_source:cpu_op_stamps'] = hashlib.sha256(path.read_bytes() + (cdir / 'e2e_core.c').read_bytes()).hexdigest()
    if ATTN_TAIL_CLEAR:
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, '''            for (unsigned t = 0; t < E_CTX; t++) {
                long c = 0;
                if (t < n) { c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767; }
                s->wcodes[h * E_CTX + t] = (int16_t)c;
            }''', '''            for (unsigned t = 0; t < n; t++) {
                long c = lrintf(sc[t] / ws); if (c < 0) c = 0; if (c > 32767) c = 32767;
                s->wcodes[h * E_CTX + t] = (int16_t)c;
            }
            memset(s->wcodes + h * E_CTX + n, 0, (E_CTX - n) * sizeof(s->wcodes[0]));''')
        hashes['g3_source:attention_tail_clear'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if FFN_OVERLAP:
        content = (HERE / 'ffn_overlap.h').read_bytes()
        if RSP_GROUP_TRACE:
            old = b'    for (unsigned k=0;k<2;k++) {\n        rspq_write(scaled_overlay,1,'
            if content.count(old) != 1: raise ValueError('RSP trace expert enqueue drift')
            content = content.replace(old, b'    unsigned g3_cmd[2];\n    for (unsigned k=0;k<2;k++) {\n        g3_cmd[k]=g3_rsp_command_begin(ex[k].rows,ex[k].cols);\n        rspq_write(scaled_overlay,1,', 1)
            old = b'    g3_expert_pending=true;'
            if content.count(old) != 1: raise ValueError('RSP trace expert completion drift')
            content = content.replace(old, b'    g3_rsp_command_end(g3_cmd[0]); g3_rsp_command_end(g3_cmd[1]);\n' + old, 1)
        (cdir / 'g3_ffn_overlap.h').write_bytes(content)
        hashes['g3_source:ffn_overlap'] = hashlib.sha256(content).hexdigest()
        path = cdir / 'e2e_core.h'
        stage.replace_once(path, '    bool (*ffn_gate_up)(void *ctx, const void *model, void *state, unsigned layer);',
            '    bool (*ffn_gate_up)(void *ctx, const void *model, void *state, unsigned layer);\n'
            '    bool (*ffn_expert_cached)(void *ctx, const void *model, void *state, unsigned layer);')
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, '''            if (!gemv_with_quant(s, be, &EX[0], &s->quant, s->gate) ||
                !gemv_with_quant(s, be, &EX[1], &s->quant, s->up)) return -1;
            TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));''',
            '''            if (be->ffn_expert_cached) {
                if (!be->ffn_expert_cached(be->ctx,m,s,layer)) return -1;
            } else {
                if (!gemv_with_quant(s, be, &EX[0], &s->quant, s->gate) ||
                    !gemv_with_quant(s, be, &EX[1], &s->quant, s->up)) return -1;
                TICK(s, S_ACT, t64_swiglu(s->gate, s->up, X5V6_MOE_EXPERT, s->ff));
            }''')
    if ATTN_PIPELINE:
        content = (HERE / 'attention_pipeline.h').read_bytes()
        if ATTN_FUSED: content = fused_attn.patch_pipeline(content)
        if ATTN_RUNAHEAD: content = stage_runahead.patch_pipeline(content, ATTN_RUNAHEAD)
        if ATTN_CHUNK_PROBE: content = stage_probe.patch_attention_pipeline(content.decode()).encode()
        (cdir / 'g3_attention_pipeline.h').write_bytes(content)
        hashes['g3_source:attention_pipeline'] = hashlib.sha256(content).hexdigest()
        if ATTN_FUSED:
            hashes['g3_source:attention_fused_halves'] = hashlib.sha256(Path(fused_attn.__file__).read_bytes()).hexdigest()
        if ATTN_RUNAHEAD:
            # Cache writeback of one 512-byte wcode head must never share a
            # cache line with an already submitted ValueDot head. The original
            # field had 16-byte alignment; promote the owning state to 64 B.
            header = cdir / 'e2e_core.h'
            stage.replace_once(header,
                'wcodes[E_NH * E_CTX] __attribute__((aligned(16)))',
                'wcodes[E_NH * E_CTX] __attribute__((aligned(64)))')
            hashes['g3_source:attention_runahead'] = hashlib.sha256(Path(stage_runahead.__file__).read_bytes()).hexdigest()
            hashes['g3_source:attention_runahead_state'] = hashlib.sha256(header.read_bytes()).hexdigest()
    if RING_REGIONS:
        path = cdir / 'x5v6_chain.h'
        path.write_text('#define G3_RING_REGIONS 1\n' + path.read_text())
        hashes['g3_source:ring_regions_chain'] = hashlib.sha256(path.read_bytes()).hexdigest()
        path = cdir / 'e2e_core.h'
        stage.replace_once(path, '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);',
            '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);\n'
            '    void (*shared_retire)(void *ctx);')
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, '            if (!linear(s, be, &W[M_WD], s->ff, s->down)) return -1;',
            '            if (!linear(s, be, &W[M_WD], s->ff, s->down)) return -1;\n'
            '            if (be->shared_retire) be->shared_retire(be->ctx);')
        hashes['g3_source:ring_regions_core'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if EXPERT_SLOTS:
        path = cdir / 'x5v6_ring_sched.h'
        stage.replace_once(path, '#ifndef X5V6_EXPERT_SLOTS', f'#define X5V6_EXPERT_SLOTS {EXPERT_SLOTS}u\n#ifndef X5V6_EXPERT_SLOTS')
        hashes['g3_source:ring_expert_slots'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if TWO_SLOT_RING:
        path = cdir / 'x5v6_ring_sched.h'
        stage.replace_once(path, '#define RING_SLOTS 3u', '#define RING_SLOTS 2u')
        hashes['g3_source:ring_scheduler'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if T75:
        for name in ('t75_sampler.c', 't75_sampler.h'):
            content = (HERE / name).read_bytes()
            (cdir / name).write_bytes(content)
            hashes['g3_source:' + name] = hashlib.sha256(content).hexdigest()
        hashes['g3_source:stage_t75'] = hashlib.sha256((HERE / 'stage_t75.py').read_bytes()).hexdigest()
    sol11.configure(cdir / 'x5v6_engram_real.h', SD_BASE, SD_EXTENTS, SD_GEOMETRY, G3_VOCAB)
    hashes['g3_source:configured_sol11'] = hashlib.sha256((cdir / 'x5v6_engram_real.h').read_bytes()).hexdigest()
    hashes['g3_source:configure_sol11'] = hashlib.sha256((HERE / 'configure_sol11.py').read_bytes()).hexdigest()
    fs = source.parent / 'build/obj/fsroot'
    if RSP_GEMV_PAIRED:
        from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix
        # Keep the host replay's top-level fused asset legacy; only the ROM
        # payload is transformed. Its Q15 scales stay at the original offset.
        raw = (fs / 'engram_kv_fused.bin').read_bytes()
        kv_rows = 2 * upstream.base.D_MODEL   # K then V, D rows each, 512 cols (264,192 B at D512)
        if len(raw) != kv_rows * 258: raise ValueError('unexpected fused Engram geometry')
        payload['engram_kv_fused.bin'] = pack_matrix(raw[:kv_rows * 256], kv_rows, 512) + raw[kv_rows * 256:]
    if HEAD_B_PI:
        # B region -> V/512 records [codes(g,T) | scales], each a 512-row sub-matrix; size unchanged.
        D = upstream.base.D_MODEL; ac_n = 128 * D // 2 + 128 * D // 256
        head = payload['z3_head.bin']; b_codes = G3_VOCAB * 128 // 2
        bc = np.frombuffer(head[ac_n:ac_n + b_codes], np.uint8).reshape(2, -1); bs = np.frombuffer(head[ac_n + b_codes:], np.uint8).reshape(2, -1)  # scales are g-major (g*rows/4 + r/4)
        t = 512 // 32 * 1024
        recs = b''.join(bc[:, c * t:(c + 1) * t].tobytes() + bs[:, c * 128:(c + 1) * 128].tobytes() for c in range(G3_VOCAB // 512))
        if len(recs) != len(head) - ac_n: raise ValueError('head B repack size drift')
        payload['z3_head.bin'] = head[:ac_n] + recs
        hashes['g3_head_b_pi_layout'] = hashlib.sha256(payload['z3_head.bin']).hexdigest()
    for name, data in payload.items():
        (fs / name).write_bytes(data)
        hashes['g3_asset:' + name] = hashlib.sha256(data).hexdigest()
    if RSP_GEMV_PAIRED:
        (fs.parent / 'z3_head_host.bin').write_bytes(host_head)
        hashes['g3_host_asset:z3_head_host.bin'] = hashlib.sha256(host_head).hexdigest()
    os.environ['T64_G3_ASSETS'] = str(fs.resolve())
    for name in ('input_row.h', 'guest_binding.h', 'host_binding.h'):
        target = cdir / ('g3_' + name if name == 'input_row.h' else name)
        content = (HERE / name).read_bytes()
        if name == 'guest_binding.h' and HEAD_B_PI:
            ld = b'    if (!load_asset("z3_head.bin", (void **)&g3_factors, &n) || n != G3_FACTOR_BYTES) return false;\n'
            hb = b'    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_factors + G3_AC + G3_AS,\n                           g3_factors + G3_AC + G3_AS + G3_BC};'
            if content.count(ld) != 1 or content.count(hb) != 1 or content.count(b'static uint8_t *g3_factors;\n') != 1:
                raise ValueError('head B PI guest binding anchor drift')
            content = content.replace(ld, b'''    /* --g3-head-b-pi: only head A resident; head B stays in the cart image (g3_head_pi.h). */
    n = G3_AC + G3_AS;
    g3_factors = memalign(64, (n + 63u) & ~63u);
    if (!g3_factors) return false;
    kernel_cache_wbi(g3_factors, (n + 63u) & ~63u);
    dma_read(g3_factors, head_addr, n);
    kernel_cache_inv(g3_factors, (n + 63u) & ~63u);
    g3_head_b_rom = head_addr + G3_AC + G3_AS;
''').replace(hb, b'    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_factors, g3_factors}; /* placeholder, never read */')
            content = content.replace(b'static uint8_t *g3_factors;\n', b'static uint8_t *g3_factors;\nstatic uint32_t g3_head_b_rom;\n')
        if name == 'guest_binding.h' and INPUT_PRIORITY:
            content = b'#define G3_INPUT_PRIORITY 1\n' + content
        if name == 'host_binding.h' and RSP_GEMV_PAIRED:
            if content.count(b'z3_head.bin') != 1: raise ValueError('host head asset anchor drift')
            content = content.replace(b'z3_head.bin', b'../z3_head_host.bin')
        if name == 'guest_binding.h' and ROWS_ON_SD:
            content = b'#define G3_INPUT_SD 1\n' + (f'#define G3_SD_ROWS_LBA {SD_ROWS_LBA}u\n'.encode() if SD_ROWS_LBA is not None else b'') + content
        if name == 'guest_binding.h' and INPUT_ROW_CACHE:
            content = f'#define G3_INPUT_ROW_CACHE 1\n#define G3_INPUT_CACHE_WAYS {INPUT_CACHE_WAYS}\n'.encode() + content
        target.write_bytes(content)
        hashes['g3_source:' + name] = hashlib.sha256(target.read_bytes()).hexdigest()
    if EDGE_TRACE or ATTN_ALIGN_1024:
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, 'static bool __attribute__((aligned(4096), noinline)) attention(',
                           'static bool __attribute__((aligned(%d), noinline)) attention(' % 1024)
        hashes['g3_source:edge_attention_alignment'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if EDGE_STAGE_ACC:
        path = cdir / 'e2e_core.c'
        stage.replace_once(path, 'void (*e_stage_hook)(unsigned stage, unsigned begin) = 0;',
                           'void (*e_stage_hook)(unsigned stage, unsigned begin) = 0;\n'
                           '#if defined(__mips__)\nextern void g3_sa_mark(unsigned id, unsigned begin);\n#define G3SA(id,begin) g3_sa_mark(id,begin)\n'
                           '#else\n#define G3SA(id,begin) ((void)0)\n#endif')
        for old, ident in (
            ('        if (m->is_streamed && be->stream_group && !be->stream_group(be->ctx, (e_model *)m, g)) return -1;\n', 24),
            ('            if (m->is_streamed && be->prepare_layer && !be->prepare_layer(be->ctx, (e_model *)m, g, l)) return -1;\n', 24),
            ('            if (be->moe_select && !be->moe_select(be->ctx, (e_model *)m, s, layer)) return -1;\n', 23),
            ('            if (be->shared_retire) be->shared_retire(be->ctx);\n', 26),
            ('            if (!quantize(s->n, E_D, &s->quant)) return -1;\n', 25),
            ('                if (!be->ffn_gate_up(be->ctx, m, s, layer)) return -1;\n', 27),
            ('                if (!be->ffn_expert_cached(be->ctx,m,s,layer)) return -1;\n', 28),
            ('    if (m->is_streamed && be->token_end && !be->token_end(be->ctx, (e_model *)m)) return -1;\n', 29)):
            ind = old[:len(old) - len(old.lstrip())]
            stage.replace_once(path, old, f'{ind}G3SA({ident},1);\n{old}{ind}G3SA({ident},0);\n')
        stage.replace_once(path, '                    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,\n'
                           '                                          src,false,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;\n',
                           '                    G3SA(22,1);\n'
                           '                    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,\n'
                           '                                          src,false,1e-6f,tmp,s->moe_next,s->g3_gate_next)) return -1;\n'
                           '                    G3SA(22,0);\n')
        hashes['g3_source:edge_stage_acc_marks'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if INSITU_GROUP:
        content = (HERE / 'insitu_group_probe.h').read_bytes()
        (cdir / 'g3_insitu_group_probe.h').write_bytes(content)
        hashes['g3_source:insitu_group_probe.h'] = hashlib.sha256(content).hexdigest()
        tile = cdir / 'g3_tile_epilogue.h'
        text = tile.read_text()
        marker = '    if (stream.policy == POL_SD_SCHED && sd_pending &&'
        if text.count(marker) != 1: raise ValueError('insitu tile completion drift')
        text = text.replace(marker, '    if (!g3_insitu_sample(m,q)) return false;\n' + marker, 1)
        tile.write_text(text)
        hashes['g3_source:insitu_tile'] = hashlib.sha256(text.encode()).hexdigest()
    if EDGE_TRACE:
        for src, dst in (('edge_ring.h', 'g3_edge_ring.h'), ('edge_capture.h', 'g3_edge_capture.h')):
            content = (HERE / src).read_bytes()
            if src == 'edge_capture.h' and EDGE_GROUP_COUNT:
                content = b'#define G3_EDGE_GROUP_COUNT 1\n' + content
            if src == 'edge_capture.h' and EDGE_TOKEN_SUMMARY:
                content = b'#define G3_EDGE_TOKEN_SUMMARY 1\n' + content
            if src == 'edge_capture.h' and EDGE_STALL_PROBE:
                content = b'#define G3_EDGE_STALL_PROBE 1\n' + content
            if src == 'edge_capture.h' and EDGE_TOKEN_EVENTS:
                content = b'#define G3_EDGE_TOKEN_EVENTS 1\n' + content
            if src == 'edge_capture.h' and EDGE_STAGE_ACC:
                content = b'#define G3_EDGE_STAGE_ACC 1\n' + content
            if src == 'edge_capture.h' and EDGE_RING_PROBE:
                content = b'#define G3_EDGE_RING_PROBE 1\n' + content
            if src == 'edge_capture.h':  # keep __LINE__ of the original text: the define prefixes shifted it
                original = (HERE / src).read_bytes()
                content = content.replace(b'#line 14\n', b'#line %d\n' % (14 + content.count(b'\n') - original.count(b'\n')), 1)
            (cdir / dst).write_bytes(content)
            hashes['g3_source:' + src] = hashlib.sha256(content).hexdigest()
        path = cdir / 'x5v6_trace.h'
        text = path.read_text()
        anchor = 'static inline void x5t(uint8_t type, uint16_t arg) {\n'
        if text.count(anchor) != 1: raise ValueError('edge x5t drift')
        text = text.replace(anchor, anchor + '    g3_edge_event(type, arg, 0);\n', 1)
        path.write_text(text)
        hashes['g3_source:edge_trace_header'] = hashlib.sha256(text.encode()).hexdigest()
    if RESOURCE_SAMPLE:
        # SIG0 is not used by this pinned libdragon RSPQ. The CPU samples it;
        # this is deliberately not claimed as a lossless command trace.
        for name, commands in (('rsp_scaled_i4.S', ('ScaledGemv_Run', 'ScaledGemv_Batch', 'ScaledGemv_FenceInit')),
                               ('rsp_attention_kv.S', ('KeyDot_Run', 'ValueDot_Run'))):
            path = cdir / name
            asm = path.read_text()
            for command in commands:
                start = command + ':\n'
                if asm.count(start) != 1: raise ValueError('resource marker entry drift: ' + command)
                a, b = asm.split(start, 1)
                end = ' jr ra\n nop'
                if end not in b: raise ValueError('resource marker return drift: ' + command)
                body, tail = b.split(end, 1)
                asm = a + start + ' li t0, 0x400\n mtc0 t0, COP0_SP_STATUS\n' + body + ' li t0, 0x200\n mtc0 t0, COP0_SP_STATUS\n' + end + tail
            path.write_text(asm)
            hashes['g3_source:resource_markers:' + name] = hashlib.sha256(asm.encode()).hexdigest()
        content = (HERE / 'resource_sample.h').read_bytes()
        (cdir / 'g3_resource_sample.h').write_bytes(content)
        hashes['g3_source:resource_sample'] = hashlib.sha256(content).hexdigest()
    if STACK_PAINT:
        content = (HERE / 'stack_paint.h').read_bytes()
        (cdir / 'g3_stack_paint.h').write_bytes(content)
        hashes['g3_source:stack_paint'] = hashlib.sha256(content).hexdigest()
    if RUNTIME_GUARD:
        content = (HERE / 'runtime_guard.h').read_bytes()
        (cdir / 'g3_runtime_guard.h').write_bytes(content)
        hashes['g3_source:runtime_guard'] = hashlib.sha256(content).hexdigest()
    if ROUTER_PAYLOAD is not None:
        for name in ('guest_binding.h', 'host_binding.h'):
            target=cdir/name
            target.write_bytes(b'#define G3_TRAINED_ROUTER 1\n' + target.read_bytes())
            hashes['g3_source:' + name] = hashlib.sha256(target.read_bytes()).hexdigest()
    make = cdir / 'Makefile'
    rows_dfs = '' if ROWS_ON_SD else 'g3_rows.bin '
    stage.replace_once(make, 'DFS_FILES = x5_resident.bin ', f'DFS_FILES = {rows_dfs}z3_head.bin x5_resident.bin ')
    if ROUTER_PAYLOAD is not None:
        stage.replace_once(make, f'DFS_FILES = {rows_dfs}z3_head.bin ', f'DFS_FILES = g3_router.bin {rows_dfs}z3_head.bin ')
    if RESIDENT_TENSORS:
        prefix = f"g3_router.bin {rows_dfs}z3_head.bin " if ROUTER_PAYLOAD is not None else f"{rows_dfs}z3_head.bin "
        stage.replace_once(make, f'DFS_FILES = {prefix}', f'DFS_FILES = g3_resident_tensors.bin {prefix}')
    if ROWS_ON_SD:
        # host/oracle keep reading fsroot/g3_rows.bin; the SD image is the same bytes, written at LBA G3_SD_ROWS_LBA
        os.environ['T64_G3_ROWS_ON_SD'] = '1'  # upstream build_one moves fsroot/g3_rows.bin to obj/g3_rows_sd_lba.bin before the ROM make
        hashes['g3_sd_rows'] = hashlib.sha256(payload['g3_rows.bin']).hexdigest()
        print(f'g3 rows on SD: write <build>/build/obj/g3_rows_sd_lba.bin raw to LBA {SD_ROWS_LBA or 1048576} (G3_SD_ROWS_LBA); not in ROM')
    for name in ('host_oracle.c', 'host_engram_replay.c'):
        host = cdir / name
        stage.replace_once(host, 'int main(int argc, char **argv) {', '#include "host_binding.h"\nint main(int argc, char **argv) {')
        stage.replace_once(host, '    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G)) return 4;',
                           '    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G) || !g3_host_setup(&m)) return 4;')
    if SUSTAINED_PROFILE:
        hashes['g3_source:sustained_profile'] = hashlib.sha256((HERE / 'stage_sustained_profile.py').read_bytes()).hexdigest()
    if SUSTAINED_HOST:
        kv = source / upstream.N64 / 'kernels/kv_store.c'
        kv.write_text(sustained_kv.patch(kv.read_text()))
        hashes['g3_source:sustained_kv'] = hashlib.sha256(kv.read_bytes()).hexdigest()
        sustained_host.stage(cdir / 'host_engram_replay.c')
        if T75: t75_stage.host(cdir / 'host_engram_replay.c')
        hashes['g3_source:sustained_host'] = hashlib.sha256((HERE / 'stage_sustained_host.py').read_bytes()).hexdigest()
    if RESIDENT_PREFIX:
        hashes['g3_source:resident_prefix'] = hashlib.sha256((HERE / 'stage_resident_prefix.py').read_bytes()).hexdigest()
    if RESIDENT_TENSORS:
        hashes['g3_source:resident_tensors'] = hashlib.sha256((HERE / 'stage_resident_tensors.py').read_bytes()).hexdigest()
        hashes['g3_source:resident_tensors_asset'] = hashlib.sha256(payload['g3_resident_tensors.bin']).hexdigest()
    hashes['g3_source:rank_head.h'] = hashlib.sha256((HERE / 'rank_head.h').read_bytes()).hexdigest()
    if HEAD_B_PI:
        content = (HERE / 'head_pi.h').read_bytes()
        (cdir / 'g3_head_pi.h').write_bytes(content)
        hashes['g3_source:head_pi.h'] = hashlib.sha256(content).hexdigest()
        stage.replace_once(cdir / 'e2e_core.h', '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);',
            '    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);\n'
            '    bool (*gemv_head_b)(void *ctx, const e_mat *m, const e_quant *q, int32_t *out);')
        stage.replace_once(cdir / 'g3_rank_head.h', '    if (!be->gemv(ctx, b, q, q6)) return -1;',
            '    if (!(be->gemv_head_b ? be->gemv_head_b(ctx, b, q, q6) : be->gemv(ctx, b, q, q6))) return -1;')
    # The two opt-in probes must not re-seed the legacy ROM build ID when off.
    # Pin only the unchanged stage_decoder.py ABI; a real stage change restores
    # the normal composite source fingerprint instead of silently hiding it.
    stage_blob = (HERE / 'stage_decoder.py').read_bytes()
    original_stage_sha = 'bb039dff2daa8e7e96bac843fc5056cb8b11df5b841d70a5b323a97e25432c6e'
    original_overlay_sha = '9d182c9b2bbaff638ab85a6d36493d70bf0ce7689bce237627aab30e91ebc692'
    hashes['g3_overlay'] = (original_overlay_sha if not (ATTN_CHUNK_PROBE or FPGA_PROF)
        and hashlib.sha256(stage_blob).hexdigest() == original_stage_sha
        else hashlib.sha256(stage_blob + Path(__file__).read_bytes()).hexdigest())
    patch_fast_lrintf(source, hashes)
    return hashes
upstream.staged_source = staged

# Include the real factor allocation in the legacy preflight, but never present
# its heuristic as an actual linked/runtime high-water measurement.
old_extra = upstream.extra_state_bytes
def extra_state(*args, **kwargs):
    return (old_extra(*args, **kwargs) + len(payload['z3_head.bin']) + len(payload.get('g3_router.bin', b''))
            + len(payload.get('g3_resident_tensors.bin', b'')))
upstream.extra_state_bytes = extra_state

old_layout = upstream.w7.find_asset_layout
def layout(image, files):
    # The builder later exports this asset for the CPU replay. Locate the
    # transformed ROM copy without replacing the caller's legacy host copy.
    host_kv = files.get('engram_kv_fused.bin') if RSP_GEMV_PAIRED else None
    rom_payload = {k: v for k, v in payload.items() if not (ROWS_ON_SD and k == 'g3_rows.bin')}
    files.update(rom_payload)
    try:
        found = old_layout(image, files)
    finally:
        if host_kv is not None: files['engram_kv_fused.bin'] = host_kv
    for name in rom_payload:
        start = found[name]['rom_offset']; end = start + found[name]['bytes']
        if (start < 0x3900000 and end > 0x3800000 or end > 0x3fe0000) and os.environ.get('T64_ALLOW_OVERSIZE_ROM') != '1':
            raise ValueError(f'{name} overlaps reserved cartridge window: {start:#x}..{end:#x}')
    return found
upstream.w7.find_asset_layout = layout

old_json = upstream.w7.json_write
def write_json(path, data):
    if isinstance(data, dict) and data.get('schema') == 'tensor64-x5v6-build-v1':
        data['rdram_estimate_kind'] = 'UNVERIFIED legacy heuristic plus actual G3 factors and router asset; not linked or measured high-water'
        data['g3_runtime'] = {'input': 'g3_rows.bin', 'head': 'z3_head.bin',
                              'resident_dense_input_bytes': 0, 'synthetic': TRAINED_EXPORT is None,
                              'physical_fit': 'not established', 'physical_sd_case_only': PHYSICAL}
        if ROWS_ON_SD: data['g3_runtime']['rows_on_sd'] = True
        if TRAINED_MANIFEST is not None:
            data['g3_runtime']['trained_export'] = TRAINED_MANIFEST
            actual = manifest_timing(data)
            check_timing(actual, PI_BASELINE, ALLOW_PI_DRIFT)
            data['g3_runtime']['dom1_timing'] = actual
            data['g3_runtime']['dom1_baseline'] = PI_BASELINE
            data['g3_runtime']['dom1_drift_override'] = ALLOW_PI_DRIFT
        data['g3_runtime']['resident_prefix'] = ({'layers_attention_prefix': 2, 'layers_norm_step_tail': 4,
            'preload_bytes': resident_prefix.TOTAL_BYTES,
            'nominal_pi_bytes_removed_per_token': resident_prefix.TOTAL_BYTES,
            'quality': 'bit-exact original INT4 bytes, no requantization'} if RESIDENT_PREFIX else None)
        if RESIDENT_TENSORS:
            plan = RESIDENT_TENSOR_PLAN
            projected = resident_tensors.BASELINE_HIGH_WATER + plan['rdram_increment_bytes']
            if projected >= resident_tensors.STRICT_LIMIT:
                raise ValueError(f"resident plan projected high-water {projected} exceeds strict limit {resident_tensors.STRICT_LIMIT}")
            geom = data['geometry']
            old_ring = int(geom['ring_bytes'])
            shared_stride = max(980416 - int(layer['bytes']) for layer in plan['layers'])
            expert_stride = 495360
            actual_ring = 3 * shared_stride + EXPERT_SLOTS * expert_stride
            data['rdram_estimated_bytes'] += actual_ring - old_ring
            if int(data['rdram_estimated_bytes']) >= resident_tensors.STRICT_LIMIT:
                raise ValueError(f"resident rdram_estimate {data['rdram_estimated_bytes']} exceeds strict limit {resident_tensors.STRICT_LIMIT}")
            geom['shared_stride_bytes'] = shared_stride
            geom['expert_stride_bytes'] = expert_stride
            geom['slot_bytes'] = shared_stride + expert_stride
            geom['slots'] = 3
            geom['ring_bytes'] = actual_ring
            data['g3_runtime']['resident_tensors'] = {
                'asset': 'g3_resident_tensors.bin', 'plan': plan,
                'projected_sampled_high_water_bytes': projected,
                'startup_dma_bytes': plan['resident_bytes'],
                'lifetime_audit': {'allocated_and_loaded_before_decode': True, 'immutable_after_preload': True,
                    'address_disjoint_from_shared_and_expert_rings': True,
                    'covers_all_cpu_norms_and_step_embeddings': True,
                    'matrix_pointers_live_through_both_passes_and_all_128_tokens': True,
                    'freed_only_after_case_completion': True,
                    'steady_state_pi_bytes_saved_per_token': plan['steady_state_pi_bytes_saved_per_token'],
                    '128_token_amortized_pi_bytes_saved_per_token': plan['128_token_amortized_pi_bytes_saved_per_token']}}
        data['g3_runtime']['sampler'] = 't75-q6-rep13-full-history-v1' if T75 and SUSTAINED else 'greedy-q6'
        data['g3_runtime']['host_replay_sampler'] = 't75-q6-rep13-full-history-v1' if T75 else 'greedy-q6'
        data['g3_runtime']['runtime_guard'] = RUNTIME_GUARD
        data['g3_runtime']['rsp_gemv_schedule'] = RSP_GEMV_SCHED
        data['g3_runtime']['rsp_gemv_paired'] = RSP_GEMV_PAIRED
        data['g3_runtime']['rsp_group_trace_experimental'] = RSP_GROUP_TRACE
        if RSP_GROUP_TRACE:
            data['g3_runtime']['rsp_group_trace_status'] = ('INCOMPLETE: Ares functional probe did not capture trace DMA; only last weight prefetch per chunk; '
                'CPU windows and DP clock continuity unverified; guest A/B exactness unverified; not console-ready')
        data['g3_runtime']['edge_group_count_tile_sync_expert_second'] = EDGE_GROUP_COUNT
        data['g3_runtime']['stall_emu_check'] = EDGE_STALL_EMU
        data['g3_runtime']['stall_probe'] = EDGE_STALL_PROBE
        data['g3_runtime']['edge_token_summary'] = EDGE_TOKEN_SUMMARY
        data['g3_runtime']['edge_token_events'] = EDGE_TOKEN_EVENTS
        if EDGE_STAGE_ACC: data['g3_runtime']['edge_stage_acc'] = True
        data['g3_runtime']['edge_ring_probe'] = EDGE_RING_PROBE
        data['g3_runtime']['attention_alignment_bytes'] = 1024 if EDGE_TRACE or ATTN_ALIGN_1024 else 4096
        data['g3_runtime']['resource_sample'] = RESOURCE_SAMPLE
        data['g3_runtime']['stack_paint'] = STACK_PAINT
        data['g3_runtime']['guard_profile'] = GUARD_PROFILE
        data['g3_runtime']['ring_regions'] = RING_REGIONS
        data['g3_runtime']['sd_verify_reuse'] = SD_VERIFY_REUSE
        data['g3_runtime']['input_row_cache'] = INPUT_ROW_CACHE
        data['g3_runtime']['input_cache_ways'] = INPUT_CACHE_WAYS if INPUT_ROW_CACHE else 0
        data['g3_runtime']['trained_router_only'] = TRAINED_ROUTER_ONLY
        data['g3_runtime']['ffn_expert_overlap'] = FFN_OVERLAP
        data['g3_runtime']['ffn_tile'] = FFN_TILE
        if RSP_GEMV_PAIRED:
            data['g3_runtime']['gemv_layout'] = 'paired-centered-v1'
            data['engram_layout']['kv_sha256'] = hashlib.sha256(payload['engram_kv_fused.bin']).hexdigest()
            data['engram_layout']['host_kv_layout'] = 'legacy-group-major'
        data['g3_runtime']['attention_pipeline'] = ATTN_PIPELINE
        data['g3_runtime']['attention_fused_halves'] = ATTN_FUSED
        if ATTN_RUNAHEAD:
            data['g3_runtime']['attention_runahead_depth'] = ATTN_RUNAHEAD
            data['g3_runtime']['attention_runahead_new_scratch_bytes'] = 0
            data['g3_runtime']['attention_runahead_wcode_alignment_bytes'] = 64
        if ATTN_KBANK_1024:
            data['g3_runtime']['attention_kbank1024'] = True
        data['g3_runtime']['attention_tail_clear'] = ATTN_TAIL_CLEAR
        data['g3_runtime']['trace_buffer_omitted'] = NO_TRACE_BUFFER
        data['g3_runtime']['ring_slots'] = 2 if TWO_SLOT_RING else 3
        if EXPERT_SLOTS:
            data['g3_runtime']['expert_slots'] = EXPERT_SLOTS
        if TWO_SLOT_RING:
            geom = data['geometry']
            if geom['slots'] == 3:
                data['rdram_estimated_bytes'] -= geom['slot_bytes']
            elif geom['slots'] != 2:
                raise ValueError('unexpected ring geometry')
            geom['slots'] = 2
            geom['ring_bytes'] = 2 * geom['slot_bytes']
            geom['slot_rule'] = 'load k maps to slot k%2; reuse only after k-2 last pass'
        data['g3_runtime']['trained_format_router'] = ROUTER_PAYLOAD is not None
        if ROUTER_PAYLOAD is not None:
            data['moe_router_schedule'] = 'synchronous_prev_token_early_full_fp32_v1'
        data['g3_runtime']['router_asset_bytes'] = len(ROUTER_PAYLOAD or b'')
        if SD_GEOMETRY is not None:
            data['g3_runtime']['architecture_compatibility'] = ('trained export validated structurally; numerical equivalence not established' if TRAINED_EXPORT is not None else ('not established: synthetic weights and configured context may be shorter' if ROUTER_PAYLOAD is not None else 'not established: synthetic router/weights, raw top-1 gate not implemented, configured context may be shorter'))
    return old_json(path, data)
upstream.w7.json_write = write_json

old_main = upstream.staged_main_bytes
def main_bytes(*args, **kwargs):
    s = old_main(*args, **kwargs).decode()
    s = s.replace('context=128,', 'context=configured,')
    if PHYSICAL:
        import re
        s, n = re.subn(r'(?s)static const case_cfg CASES\[\] = \{.*?\n\};',
                       'static const case_cfg CASES[] = {\n    {"p5_sd8_hold_steady", "p5_sd8_hold", POL_SD_HOLD, true},\n};', s, count=1)
        if n != 1: raise ValueError('physical case list source drift')
    changes = [
        ('sz[0] != E_VOCAB * E_D / 2 || sz[1] != E_VOCAB * E_D / 256', 'sz[0] != 0 || sz[1] != 0'),
        ('static void chain_resume(void)', '#include "guest_binding.h"\n' + ('#include "g3_head_pi.h"\n' if HEAD_B_PI else '') + 'static void chain_resume(void)'),
        ('    if (!read_resident_x5(&model, resident, resident_n)) goto fail;',
         '    if (!read_resident_x5(&model, resident, resident_n) || !g3_setup(&model)) goto fail;'),
        ('static void free_case_memory(void **resident) {', 'static void free_case_memory(void **resident) {\n    g3_free();'),
        ('    unsigned num_timed = cfg->steady ? 4 : 1;',
         '    if (irq && !chain_quiesce()) { X5_STEP_FAIL("g3_alloc_quiesce", "case=%s", name); goto fail; }\n'
         '    sample_heap();\n'
         '    w7_log("T64BENCH,G3_ALLOC,resident=%08x,resident_bytes=%u,head=%08x,head_bytes=%u,ring=%08x,ring_bytes=%u,state=%08x,state_bytes=%u,snapshot_bytes=%u\\n",\n'
         '           (unsigned)(uintptr_t)resident, (unsigned)resident_n, (unsigned)(uintptr_t)g3_factors, (unsigned)G3_FACTOR_BYTES,\n'
         '           (unsigned)(uintptr_t)core_buffer, (unsigned)(RING_SLOTS * stream.slot_bytes),\n'
         '           (unsigned)(uintptr_t)&state, (unsigned)sizeof(state), (unsigned)(cfg->steady ? 3 * sizeof(state.logits) : 0));\n'
         '    if (irq) chain_resume();\n'
         '    unsigned num_timed = cfg->steady ? 4 : 1;'),
    ]
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError('pinned main fragment drift: ' + old)
        s = s.replace(old, new, 1)
    if INPUT_PRIORITY:
        start = 'static bool sd_token_start(stream_context *s, unsigned tok) {'
        end = '#if !X5V6_ENGRAM_REAL'
        if s.count(start) != 1: raise ValueError('input priority token source drift')
        left, rest = s.split(start, 1)
        body, right = rest.split(end, 1)
        old = '        if (tok == 0) {'
        if body.count(old) != 1: raise ValueError('input priority hold drift')
        body = body.replace(old, '        if (true) {', 1)
        old = '            chain.sd_hold = 0;'
        if body.count(old) != 1: raise ValueError('input priority release drift')
        body = body.replace(old, '            /* Input read owns the handoff; leave weight issues held. */', 1)
        s = left + start + body + end + right
    if SUSTAINED:
        s = sustained_guest.stage(s, diagnostic=SUSTAINED_DEBUG, profiler=sustained_profile if SUSTAINED_PROFILE else None, compact_profile=NO_TRACE_BUFFER, synthetic=TRAINED_EXPORT is None)
    if EDGE_STALL_EMU and TWO_SLOT_RING:
        old = '(int)chain.ring.finished[2]'
        if s.count(old) != 1: raise ValueError('stall emu two-slot diagnostic drift')
        s = s.replace(old, '-1', 1)
    if SD_VERIFY_REUSE:
        marker = '#ifndef X5V6_SD_VERIFY_REUSE\n'
        if s.count(marker) != 1: raise ValueError('SD verification scratch source drift')
        s = s.replace(marker, '#define X5V6_SD_VERIFY_REUSE 1\n' + marker, 1)
    if T75 and SUSTAINED: s = t75_stage.guest(s)
    if ATTN_CHUNK_PROBE: s = stage_probe.attn_guest(s)
    if FPGA_PROF: s = stage_probe.fpga_guest(s)
    if RUNTIME_GUARD:
        marker = 'static case_result run_case('
        if s.count(marker) != 1: raise ValueError('runtime guard include drift')
        s = s.replace(marker, '#include "g3_runtime_guard.h"\n' + marker, 1)
        marker = '    for (unsigned pos=0; pos<255; ++pos) {'
        if s.count(marker) != 1: raise ValueError('runtime guard init drift')
        s = s.replace(marker, '    if (!g3_guard_init()) { X5_STEP_FAIL("runtime_guard_init", "heap_end=%08x,heap_top=%08x", (unsigned)__heap_end, (unsigned)__heap_top); goto fail; }\n' + marker, 1)
        marker = '        sample_heap(); sc64aux_poll();'
        if s.count(marker) != 1: raise ValueError('runtime guard check drift')
        check = '        if (!g3_guard_check()) { X5_STEP_FAIL("runtime_guard_corrupt", "pos=%u,heap=%08x,stack=%08x", pos, *(volatile uint32_t *)(g3_guard_heap | 0x20000000u), *(volatile uint32_t *)(g3_guard_stack | 0x20000000u)); goto fail; }\n'
        if GUARD_PROFILE:
            check = ('        uint32_t g0=TICKS_READ(); __asm__ volatile ("" ::: "memory"); uint32_t g1=TICKS_READ();\n' +
                     check + '        uint32_t g2=TICKS_READ(); g3_guard_control_ticks+=(uint32_t)(g1-g0); g3_guard_active_ticks+=(uint32_t)(g2-g1);\n')
            s = s.replace('#include "g3_runtime_guard.h"', '#include "g3_runtime_guard.h"\nstatic uint64_t g3_guard_control_ticks, g3_guard_active_ticks;', 1)
        s = s.replace(marker, check + marker, 1)
        marker = '    e_stage_hook=NULL; eng_apply=false;'
        if s.count(marker) != 1: raise ValueError('runtime guard log drift')
        if GUARD_PROFILE:
            s = s.replace(marker, '    w7_log("T64BENCH,G3_GUARD_PROFILE,control_ticks=%llu,active_ticks=%llu,checks=%u\\n", (unsigned long long)g3_guard_control_ticks, (unsigned long long)g3_guard_active_ticks, g3_guard_checks);\n' + marker, 1)
        s = s.replace(marker, '    w7_log("T64BENCH,G3_MEMORY_GUARD,checks=%u,heap=ok,stack=ok\\n", g3_guard_checks);\n' + marker, 1)
    if RING_REGIONS:
        marker = 'static void chain_pass_start(unsigned step, unsigned group, unsigned loop, unsigned layer) {'
        if s.count(marker) != 1: raise ValueError('ring regions callback drift')
        callback = '''static void g3_shared_retire(void *ctx) {
    stream_context *s = ctx;
    if (s != &stream || !policy_irq(s->policy)) return;
    disable_interrupts();
    ring_retire_shared(&chain.ring);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
'''
        s = s.replace(marker, callback + marker, 1)
        marker = '    .sync_out = rsp_sync, .stream_group = stream_group,'
        if s.count(marker) != 1: raise ValueError('ring regions backend drift')
        s = s.replace(marker, '    .shared_retire = g3_shared_retire,\n' + marker, 1)
    if TILE_EPILOGUE:
        marker = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
        if s.count(marker) != 1: raise ValueError('tile epilogue source drift')
        wait = 'g3_prof_sp_wait' if SUSTAINED_PROFILE else 'w7_sp_wait'
        begin = 'do { disable_interrupts(); g3_busy_update(g3_busy_pi,true); enable_interrupts(); } while (0)' if SUSTAINED_PROFILE else '((void)0)'
        end = 'do { disable_interrupts(); g3_busy_update(g3_busy_pi,false); enable_interrupts(); } while (0)' if SUSTAINED_PROFILE else '((void)0)'
        s = s.replace(marker, '#define G3_TILE_SP_WAIT ' + wait + '\n#define G3_TILE_WAIT_BEGIN() ' + begin + '\n#define G3_TILE_WAIT_END() ' + end + '\n#include "g3_tile_epilogue.h"\n' + marker, 1)
        old = '    .sync_out = rsp_sync, .stream_group = stream_group,'
        if s.count(old) != 1: raise ValueError('tile epilogue backend drift')
        s = s.replace(old, '    .gemv_tile = g3_tile_epilogue,\n' + old, 1)
    if HEAD_B_PI:
        old = '    .sync_out = rsp_sync, .stream_group = stream_group,'
        if s.count(old) != 1: raise ValueError('head B PI backend drift')
        s = s.replace(old, '    .gemv_head_b = g3_head_b_pi,\n' + old, 1)
    if ATTN_PIPELINE:
        marker = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
        if s.count(marker) != 1: raise ValueError('attention pipeline source drift')
        wait = 'g3_prof_sp_wait' if SUSTAINED_PROFILE else 'w7_sp_wait'
        s = s.replace(marker, '#define G3_ATTN_SP_WAIT ' + wait + '\n#include "g3_attention_pipeline.h"\n' + marker, 1)
        old = '    .sync_out = rsp_sync, .stream_group = stream_group,'
        if s.count(old) != 1: raise ValueError('attention backend source drift')
        s = s.replace(old, '    .attention_core = g3_attention_pipeline,\n' + old, 1)
    if FFN_OVERLAP:
        marker = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
        if s.count(marker) != 1: raise ValueError('FFN overlap source drift')
        wait = 'g3_prof_sp_wait' if SUSTAINED_PROFILE else 'w7_sp_wait'
        tile_define = '#define G3_FFN_TILE 1\n' if FFN_TILE else ''
        s = s.replace(marker, '#define G3_FFN_SP_WAIT ' + wait + '\n' + tile_define + '#include "g3_ffn_overlap.h"\n' + marker, 1)
        old = '    .sync_out = rsp_sync, .stream_group = stream_group,'
        if s.count(old) != 1: raise ValueError('FFN overlap backend drift')
        s = s.replace(old, '    .ffn_gate_up = g3_ffn_overlap, .ffn_expert_cached = g3_ffn_expert_cached,\n' + old, 1)
    if NO_TRACE_BUFFER:
        old = '''    trace_mem = memalign(64, (TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev));
    if (!trace_mem) { X5_STEP_FAIL("trace_alloc", "bytes=%u", (unsigned)((TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev))); goto failed; }
    memset(trace_mem, 0, (TRACE_MAIN_CAP + TRACE_ISR_CAP) * sizeof(x5_ev));
    x5t_main.buf = (x5_ev *)trace_mem; x5t_main.cap = TRACE_MAIN_CAP;
    x5t_isr.buf = (x5_ev *)trace_mem + TRACE_MAIN_CAP; x5t_isr.cap = TRACE_ISR_CAP;'''
        assignments = re.findall(r'\bx5t_on\s*=(?!=)\s*([^;]+);', s)
        if s.count(old) != 1 or not assignments or any(x.strip() != '0' for x in assignments):
            raise ValueError('sustained trace-disable source drift')
        s = s.replace(old, '    /* Sustained-only: x5t_on remains zero, so no trace buffers are allocated. */', 1)
    if CPU_GEMV_SPLIT:
        start = 'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {'
        end = 'static bool rsp_key('
        if s.count(start) != 1 or s.count(end) != 1: raise ValueError('CPU split source drift')
        left, rest = s.split(start, 1)
        body, right = rest.split(end, 1)
        changes = [
            ('    (void)ctx;', '    (void)ctx;\n    unsigned rsp_rows = m->rows;\n    if (m->rows >= 64 && m->rows < 65536 && g3_cpu_split_matrix(m)) rsp_rows -= 32;'),
            ('w7_phys24(raw), m->rows,', 'w7_phys24(raw), rsp_rows | (m->rows << 16),'),
            ('    rspq_flush(); x5t(EV_RSP_WAIT_BEG, id); rspq_wait(); x5t(EV_RSP_WAIT_END, id);',
             '    rspq_flush();\n    bool cpu_ok = rsp_rows == m->rows || g3_cpu_suffix(m, q, rsp_rows, out);\n    x5t(EV_RSP_WAIT_BEG, id); rspq_wait(); x5t(EV_RSP_WAIT_END, id);\n    if (!cpu_ok) return false;'),
            ('    kernel_cache_inv(raw, m->rows * 4u);\n    unpack_dots(raw, m->rows, out);',
             '    kernel_cache_inv(raw, rsp_rows * 4u);\n    unpack_dots(raw, rsp_rows, out);'),
            ('        for (unsigned row = 0; row < m->rows; ++row) {',
             '        for (unsigned row = 0; row < rsp_rows; ++row) {'),
        ]
        for old, new in changes:
            if body.count(old) != 1: raise ValueError('CPU split fragment drift: ' + old)
            body = body.replace(old, new, 1)
        s = left + '#include "g3_cpu_split.h"\n' + start + body + end + right
    if INSITU_GROUP:
        start = 'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {'
        end = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
        if s.count(start) != 1 or s.count(end) != 1: raise ValueError('insitu GEMV source drift')
        left, rest = s.split(start, 1)
        body, right = rest.split(end, 1)
        marker = 'x5t(EV_RSP_WAIT_END, id);'
        if body.count(marker) != 1: raise ValueError('insitu GEMV completion drift')
        body = body.replace(marker, marker + '\n    if (!g3_insitu_sample(m,q)) return false;', 1)
        s = left + '#include "g3_insitu_group_probe.h"\n' + start + body + end + right
        marker = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
        if s.count(marker) != 1: raise ValueError('insitu dump drift')
        s = s.replace(marker, '    g3_insitu_dump();\n' + marker, 1)
    if EDGE_TRACE:
        if EDGE_RING_PROBE:
            start = 'static bool chain_hw_start(void *hw, uint64_t k) {'
            end = 'static bool chain_hw_busy(void *hw) {'
            if s.count(start) != 1 or s.count(end) != 1: raise ValueError('ring probe shared DMA source drift')
            left, rest = s.split(start, 1)
            body, right = rest.split(end, 1)
            reasons = (
                ('if (PI_REG_STATUS & PI_STATUS_BUSY) return false;', 'if (PI_REG_STATUS & PI_STATUS_BUSY) { g3_edge_event(85,k,1); return false; }'),
                ('if (tok >= E_CTX || !route_known(tok, load_group(k) * 2 + l)) return false;', 'if (tok >= E_CTX || !route_known(tok, load_group(k) * 2 + l)) { g3_edge_event(85,k,2); return false; }'),
                ('if (tok >= E_CTX || !stream.route_ready[tok]) return false;', 'if (tok >= E_CTX || !stream.route_ready[tok]) { g3_edge_event(85,k,2); return false; }'),
                ('if (stream.slot_route[ring_slot(k)] >= X5V6_MOE_E) return false;', 'if (stream.slot_route[ring_slot(k)] >= X5V6_MOE_E) { g3_edge_event(85,k,3); return false; }'),
            )
            for old, new in reasons:
                if body.count(old) != 1: raise ValueError('ring probe shared refusal drift: ' + old)
                body = body.replace(old, new, 1)
            s = left + start + body + end + right
            start = 'static bool chain_hw_second(void *hw, uint64_t k) {'
            end = 'static const w7_chain_hw chain_hw = '
            if s.count(start) != 1: raise ValueError('ring probe expert DMA source drift')
            left, rest = s.split(start, 1)
            body, right = rest.split(end, 1)
            for old, new in (
                ('if (PI_REG_STATUS & PI_STATUS_BUSY) return false;', 'if (PI_REG_STATUS & PI_STATUS_BUSY) { g3_edge_event(86,k,1); return false; }'),
                ('if (expert >= X5V6_MOE_E) return false;', 'if (expert >= X5V6_MOE_E) { g3_edge_event(86,k,3); return false; }'),
            ):
                if body.count(old) != 1: raise ValueError('ring probe expert refusal drift: ' + old)
                body = body.replace(old, new, 1)
            s = left + start + body + end + right
        if EDGE_GROUP_COUNT:
            start = 'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {'
            end = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
            if s.count(start) != 1 or s.count(end) != 1: raise ValueError('group counter GEMV source drift')
            left, rest = s.split(start, 1)
            body, right = rest.split(end, 1)
            marker = 'x5t(EV_RSP_WAIT_END, id);'
            if body.count(marker) != 1: raise ValueError('group counter GEMV completion drift')
            body = body.replace(marker, marker + '\n    g3_edge_group_observe(m, 1);', 1)
            s = left + 'static void g3_edge_group_observe(const e_mat *m, unsigned path);\n' + start + body + end + right
        anchor = '#include "x5v6_chain.h"'
        if s.count(anchor) != 1: raise ValueError('edge chain include drift')
        s = s.replace(anchor, 'static void g3_edge_event(unsigned event, unsigned id, unsigned detail);\n'
            '#define W7_CHAIN_TRACE_EDGES 1\n'
            '#define W7_RING_OBSERVE(event,id) g3_edge_event(80+(event),(id),0)\n'
            '#define W7_CHAIN_OBSERVE(event,id,detail) g3_edge_event(64+(event),(id),(detail))\n' + anchor, 1)
        anchor = '#include "x5v6_trace.h"'
        if s.count(anchor) != 1: raise ValueError('edge trace include drift')
        s = s.replace(anchor, anchor + '\n#include "g3_edge_capture.h"', 1)
        if EDGE_STALL_EMU:
            anchor = '        w7_window_begin();'
            if s.count(anchor) != 1: raise ValueError('stall emu begin drift')
            s = s.replace(anchor, '        disable_interrupts();\n'
                '        g3_token_chain_begin(chain.isr_issued,chain.poll_issued,chain.isr_completed,chain.poll_completed,chain.isr_stale);\n'
                '        chain.max_in_flight=chain.in_flight;\n'
                '        enable_interrupts();\n'
                '        g3_token_begin(j); g3_edge_capture=(j<3); g3_edge_active=true;\n' + anchor, 1)
            anchor = '        w7_window_close_p5();'
            if s.count(anchor) != 1: raise ValueError('stall emu end drift')
            s = s.replace(anchor, anchor + '\n        g3_edge_active=false; g3_edge_capture=false; g3_token_end(j);\n'
                '        disable_interrupts();\n'
                '        g3_token_record_chain(j,chain.isr_issued,chain.poll_issued,chain.isr_completed,chain.poll_completed,chain.isr_stale,chain.max_in_flight);\n'
                '        enable_interrupts();', 1)
            anchor = '    if (!irq && stream.pending) { dma_wait(); stream.pending = false; stream.in_flight--; }'
            if s.count(anchor) != 1: raise ValueError('stall emu dump drift')
            s = s.replace(anchor, anchor + '\n    g3_edge_dump();', 1)
            anchor = '    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();'
            if s.count(anchor) != 1: raise ValueError('stall emu init drift')
            s = s.replace(anchor, anchor + '\n    g3_edge_enabled=1; g3_edge_init(&g3_edges,g3_edge_main,640,g3_edge_irq,256);', 1)
        else:
            anchor = '        uint32_t t0=TICKS_READ();'
            if s.count(anchor) != 1: raise ValueError('edge start drift')
            token_begin = ('        if (g3_edge_enabled && pos>=127) g3_token_event_begin(pos-127);\n' if EDGE_TOKEN_EVENTS else
                           ('        if (g3_edge_enabled && pos>=127) {\n'
                            '            disable_interrupts();\n'
                            '            g3_token_chain_begin(chain.isr_issued, chain.poll_issued, chain.isr_completed, chain.poll_completed, chain.isr_stale);\n'
                            '            chain.max_in_flight=chain.in_flight;\n'
                            '            enable_interrupts();\n'
                            '            g3_token_begin(pos-127);\n'
                            '        }\n') if EDGE_TOKEN_SUMMARY else '')
            capture = '(pos>=127 && pos<130)' if EDGE_STALL_PROBE else '(pos>=127)' if EDGE_TOKEN_EVENTS else '(pos>=126 && pos<=127)' if EDGE_RING_PROBE else '(pos==127)'
            active = '(pos>=126)' if EDGE_RING_PROBE else '(pos>=127)'
            boundary = '        if (g3_edge_capture) g3_edge_event(83,pos,0);\n' if EDGE_RING_PROBE else ''
            s = s.replace(anchor, token_begin + f'        g3_edge_capture=g3_edge_enabled && {capture}; g3_edge_active=g3_edge_enabled && {active};\n' + boundary + anchor, 1)
            anchor = '        uint32_t elapsed=TICKS_READ()-t0;'
            if s.count(anchor) != 1: raise ValueError('edge stop drift')
            token_end = ('\n        if (g3_edge_enabled && pos>=127) g3_token_event_end(pos-127);' if EDGE_TOKEN_EVENTS else
                         ('\n        if (g3_edge_enabled && pos>=127) {\n'
                          '            g3_token_end(pos-127);\n'
                          '            disable_interrupts();\n'
                          '            g3_token_record_chain(pos-127, chain.isr_issued, chain.poll_issued, chain.isr_completed, chain.poll_completed, chain.isr_stale, chain.max_in_flight);\n'
                          '            enable_interrupts();\n'
                          '        }') if EDGE_TOKEN_SUMMARY else '')
            stop = ('\n        if (g3_edge_capture) g3_edge_event(84,pos,0);\n'
                    '        if (pos!=126) { g3_edge_active=false; g3_edge_capture=false; }'
                    if EDGE_RING_PROBE else '\n        g3_edge_active=false; g3_edge_capture=false;')
            s = s.replace(anchor, anchor + stop + token_end, 1)
            anchor = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
            if s.count(anchor) != 1: raise ValueError('edge dump drift')
            ring_geometry = '''    for (unsigned g=0; g<X5_GROUPS; ++g) for (unsigned l=0; l<LAYERS_PER_GROUP; ++l)
            debugf("T64EDGE,RING_GEOMETRY,group=%u,layer=%u,shared_bytes=%u,expert_bytes=%u,descriptors=2\\n",
                   g,l,(unsigned)stream.images[g].layer_bytes[l],(unsigned)stream.images[g].expert_bytes[l]);
    ''' if EDGE_RING_PROBE else ''
            s = s.replace(anchor, ring_geometry + '    g3_edge_dump();\n' + anchor, 1)
            anchor = '    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();'
            if s.count(anchor) != 1: raise ValueError('edge timer drift')
            s = s.replace(anchor, '    debug_init_usblog(); sc64aux_init(NULL);\n'
                '    if (!g3_edge_startup()) goto failed;\n'
                '    t64_hwtelemetry_init();', 1)
    if RSP_GROUP_TRACE:
        marker = 'static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {'
        if s.count(marker) != 1: raise ValueError('RSP trace include drift')
        s = s.replace(marker, '#include "g3_rsp_group_trace_capture.h"\n' + marker, 1)
        old = '    rspq_write(scaled_overlay, 1, w7_phys24(m->codes)'
        if s.count(old) != 1: raise ValueError('RSP trace GEMV enqueue drift')
        s = s.replace(old, '    unsigned g3_cmd=g3_rsp_command_begin(m->rows,m->cols);\n' + old, 1)
        for old, new in (('#define G3_TILE_WAIT_BEGIN() ', '#define G3_TILE_WAIT_BEGIN() g3_cpu_ev(4,2); '),
                         ('#define G3_TILE_WAIT_END() ', '#define G3_TILE_WAIT_END() g3_cpu_ev(5,2); '),
                         ('    if (m->cols & 63u) {\n        unsigned g = m->cols / 64;',
                          '    if (m->cols & 63u) {\n        g3_cpu_ev(8,0);\n        unsigned g = m->cols / 64;'),
                         ('            out[row] = (int32_t)sum;\n        }\n    }\n',
                          '            out[row] = (int32_t)sum;\n        }\n        g3_cpu_ev(9,0);\n    }\n')):
            if s.count(old) != 1: raise ValueError('RSP trace CPU event anchor drift: ' + old[:40])
            s = s.replace(old, new, 1)
        left, body = s.split(marker, 1)
        body, right = body.split('static bool rsp_key(', 1)
        old = 'x5t(EV_RSP_WAIT_END, id);'
        if body.count(old) != 1: raise ValueError('RSP trace GEMV completion drift')
        body = body.replace(old, old + ' g3_rsp_command_end(g3_cmd);', 1)
        s = left + marker + body + 'static bool rsp_key(' + right
        for old, new in (
            ('            bool selected_ok=t64_t75_select(&g3_t75,state.q6,E_VOCAB,&selected);\n            if (selected_ok) selected_ok=t64_t75_observe(&g3_t75,selected);',
             '            G3_OP_B(9); bool selected_ok=t64_t75_select(&g3_t75,state.q6,E_VOCAB,&selected); G3_OP_E(9);\n            G3_OP_B(10);\n            if (selected_ok) selected_ok=t64_t75_observe(&g3_t75,selected);\n            G3_OP_E(10);'),
            ('        if (pos>=127 && !x5_pi_fast_set(true)) {', '        G3_OP_B(17); bool g3_pi_ok=pos<127 || x5_pi_fast_set(true); G3_OP_E(17);\n        if (pos>=127 && !g3_pi_ok) {'),
            ('            bool cleared=x5_pi_fast_set(false);', '            G3_OP_B(18); bool cleared=x5_pi_fast_set(false); G3_OP_E(18);'),
            ('        bool ok=sd_token_start(&stream,pos);\n', '        G3_OP_B(16); bool ok=sd_token_start(&stream,pos); G3_OP_E(16);\n'),
            ('            rec[j].crc=e_crc32_be_floats(state.logits,E_VOCAB);', '            G3_OP_B(12); rec[j].crc=e_crc32_be_floats(state.logits,E_VOCAB); G3_OP_E(12);'),
            ('        t64_status_update(&x5_screen);\n        if (!g3_guard_check()) {',
             '        G3_OP_B(13); t64_status_update(&x5_screen); G3_OP_E(13);\n        G3_OP_B(14); bool g3_guard_ok=g3_guard_check(); G3_OP_E(14);\n        if (!g3_guard_ok) {'),
            ('        sample_heap(); sc64aux_poll();', '        G3_OP_B(15); sample_heap(); sc64aux_poll(); G3_OP_E(15);'),
            ('static bool engram_real(stream_context *s) {\n    x5t(EV_ENGRAM_BEG, 0);', 'static bool engram_real(stream_context *s) {\n    G3_OP_B(11);\n    x5t(EV_ENGRAM_BEG, 0);'),
            ('(eng_tok_rec){t1 - t, t2 - t1, t3 - t2, epi, (t3 - t) + epi, ev_snap, rewritten};\n    x5t(EV_ENGRAM_END, 0);',
             '(eng_tok_rec){t1 - t, t2 - t1, t3 - t2, epi, (t3 - t) + epi, ev_snap, rewritten};\n    x5t(EV_ENGRAM_END, 0); G3_OP_E(11);')):
            if s.count(old) != 1: raise ValueError('RSP trace op stamp anchor drift: ' + old[:40])
            s = s.replace(old, new, 1)
        marker = '    for (unsigned pos=0; pos<255; ++pos) {'
        if s.count(marker) != 1: raise ValueError('RSP trace prepare drift')
        s = s.replace(marker, '    g3_rsp_trace_prepare();\n' + marker, 1)
        marker = '        uint32_t t0=TICKS_READ();'
        if s.count(marker) != 1: raise ValueError('RSP trace start drift')
        s = s.replace(marker, '        if (pos==%u) g3_rsp_trace_set(true);\n'
                      '        else if (pos==%u) g3_rsp_trace_set(false);\n' % (RSP_TRACE_TOKEN, RSP_TRACE_TOKEN + 1) + marker, 1)
        marker = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
        if s.count(marker) != 1: raise ValueError('RSP trace dump drift')
        s = s.replace(marker, '    g3_rsp_trace_dump();\n' + marker, 1)
    if RESOURCE_SAMPLE:
        s = s.replace('static bool g3_busy_on, g3_busy_pi, g3_busy_wait;',
                      'static bool g3_busy_on, g3_busy_pi; static volatile bool g3_busy_wait;', 1)
        s = s.replace('static unsigned g3_prof_layer=E_LAYERS, g3_prof_stage=S_NSTAGE;',
                      'static volatile unsigned g3_prof_layer=E_LAYERS, g3_prof_stage=S_NSTAGE;', 1)
        marker = 'static case_result run_case('
        if s.count(marker) != 1: raise ValueError('resource sample include drift')
        s = s.replace(marker, '#include "g3_resource_sample.h"\n' + marker, 1)
        marker = '    for (unsigned pos=0; pos<255; ++pos) {'
        if s.count(marker) != 1: raise ValueError('stack paint start drift')
        s = s.replace(marker, '    if (!g3_stack_paint()) { X5_STEP_FAIL("stack_paint", "range=invalid"); goto fail; }\n' + marker, 1)
        marker = '        uint32_t t0=TICKS_READ();'
        if s.count(marker) != 1: raise ValueError('resource sample token start drift')
        s = s.replace(marker, '        g3_sample_token=pos>=127 ? pos-127 : 128; g3_sample_on=(pos>=127);\n' + marker, 1)
        marker = '        uint32_t elapsed=TICKS_READ()-t0;'
        if s.count(marker) != 1: raise ValueError('resource sample token stop drift')
        s = s.replace(marker, marker + '\n        g3_sample_on=0;', 1)
        marker = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
        if s.count(marker) != 1: raise ValueError('resource sample dump drift')
        s = s.replace(marker, '    g3_stack_paint_dump();\n    g3_sample_dump();\n' + marker, 1)
        marker = '    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init();'
        if s.count(marker) != 1: raise ValueError('resource sample timer drift')
        s = s.replace(marker, marker + '\n    timer_init(); if (!new_timer(TIMER_TICKS(G3_SAMPLE_PERIOD_US), TF_CONTINUOUS, g3_sample_tick)) goto failed;', 1)
    if STACK_PAINT:
        marker = 'static case_result run_case('
        if s.count(marker) != 1: raise ValueError('stack paint include drift')
        s = s.replace(marker, '#include "g3_stack_paint.h"\n' + marker, 1)
        marker = '    for (unsigned pos=0; pos<255; ++pos) {'
        if s.count(marker) != 1: raise ValueError('stack paint start drift')
        s = s.replace(marker, '    if (!g3_stack_paint()) { X5_STEP_FAIL("stack_paint", "range=invalid"); goto fail; }\n' + marker, 1)
        marker = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
        if s.count(marker) != 1: raise ValueError('stack paint dump drift')
        s = s.replace(marker, '    g3_stack_paint_dump();\n' + marker, 1)
    if RESIDENT_PREFIX:
        s = resident_prefix.stage(s)
    if RESIDENT_TENSORS:
        s = resident_tensors.stage(s, RESIDENT_TENSOR_PLAN)
    return s.encode()
upstream.staged_main_bytes = main_bytes

if __name__ == '__main__':
    def take_option(name):
        indices = [i for i, x in enumerate(sys.argv) if x == name]
        if len(indices) > 1: raise SystemExit('duplicate ' + name)
        if not indices: return None
        i = indices[0]
        if i+1 >= len(sys.argv): raise SystemExit(name + ' requires a path')
        value = Path(sys.argv[i+1]); del sys.argv[i:i+2]
        return value
    trained = take_option('--trained-export')
    checkpoint = take_option('--trained-checkpoint')
    baseline = take_option('--g3-pi-baseline')
    ALLOW_PI_DRIFT = '--g3-allow-pi-timing-drift' in sys.argv
    if ALLOW_PI_DRIFT: sys.argv.remove('--g3-allow-pi-timing-drift')
    no_pi_fast = '--g3-no-pi-fast' in sys.argv
    if no_pi_fast: sys.argv.remove('--g3-no-pi-fast')
    if (baseline or ALLOW_PI_DRIFT or no_pi_fast) and not trained:
        raise SystemExit('G3 PI timing options require a trained export')
    if no_pi_fast and '--pi-fast' in sys.argv:
        raise SystemExit('choose only one PI timing')
    if trained:
        import json
        for i, arg in enumerate(sys.argv):
            if arg == '--opt' and i + 1 < len(sys.argv):
                check_extra_flags(sys.argv[i + 1])
            elif arg.startswith('--opt='):
                check_extra_flags(arg.partition('=')[2])
        if baseline:
            PI_BASELINE = manifest_timing(json.loads(baseline.read_text()))
        check_timing(SLOW if no_pi_fast else FAST, PI_BASELINE, ALLOW_PI_DRIFT)
        if not no_pi_fast and '--pi-fast' not in sys.argv:
            sys.argv.append('--pi-fast')
    if bool(trained) != bool(checkpoint):
        raise SystemExit('--trained-export and --trained-checkpoint are required together')
    if trained:
        if '--g3-sustained-host' not in sys.argv and '--g3-sustained' not in sys.argv:
            raise SystemExit('trained export requires --g3-sustained-host for full-bank CPU replay')
        unsupported = ('--wcheck', '--wcheck-inject', '--overlap', '--ffn-data-pad', '--sd-bram')
        if any(arg.split('=', 1)[0] in unsupported for arg in sys.argv[1:]):
            raise SystemExit('trained export does not support legacy synthetic-layout options')
        import json
        from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import validate, sha
        from scripts.g3_trained_manifest import section_table
        if '--g3-router-intermediate' in sys.argv:
            raise SystemExit('trained export cannot use a different router')
        if '--g3-architecture' not in sys.argv or '--ctx' not in sys.argv:
            raise SystemExit('trained export requires --g3-architecture and --ctx')
        architecture = Path(sys.argv[sys.argv.index('--g3-architecture')+1])
        manifest = json.loads((trained / 'manifest.json').read_text())
        if int(sys.argv[sys.argv.index('--ctx')+1]) != manifest.get('context'):
            raise SystemExit('trained export context mismatch')
        table = section_table(manifest)
        missing = [entry['section'] for entry in table
                   if entry['status'] == 'MISSING' or not (trained / entry['section']).is_file()]
        if missing:
            raise SystemExit('trained export missing sections: ' + ', '.join(missing))
        validate(trained, checkpoint, architecture)
        TRAINED_EXPORT = trained.resolve()
        TRAINED_MANIFEST = {'checkpoint_sha256': sha(checkpoint), 'architecture_sha256': sha(architecture),
                            'export_manifest_sha256': sha(trained / 'manifest.json'),
                            'bank_path': str((trained / 'sol11_bank.bin').resolve()),
                            'sections': table}
        ROUTER_PAYLOAD = (trained / 'g3_router.bin').read_bytes()
        sys.argv.append('--g3-trained-router-only')
    ATTN_ALIGN_1024 = '--g3-attn-align1024' in sys.argv[1:]
    no_attn_align = '--g3-no-attn-align1024' in sys.argv[1:]
    if ATTN_ALIGN_1024 and no_attn_align: raise SystemExit('choose only one attention alignment')
    if ATTN_ALIGN_1024: sys.argv.remove('--g3-attn-align1024')
    if no_attn_align: sys.argv.remove('--g3-no-attn-align1024')
    INSITU_GROUP = '--g3-insitu-group' in sys.argv[1:]
    if INSITU_GROUP: sys.argv.remove('--g3-insitu-group')
    EDGE_TRACE = '--g3-edge-trace' in sys.argv[1:]
    if EDGE_TRACE: sys.argv.remove('--g3-edge-trace')
    EDGE_RING_PROBE = '--g3-edge-ring-probe' in sys.argv[1:]
    if EDGE_RING_PROBE: sys.argv.remove('--g3-edge-ring-probe')
    if EDGE_RING_PROBE and not EDGE_TRACE:
        raise SystemExit('--g3-edge-ring-probe requires --g3-edge-trace')
    RSP_GROUP_TRACE = '--g3-rsp-group-trace' in sys.argv[1:]
    if RSP_GROUP_TRACE: sys.argv.remove('--g3-rsp-group-trace')
    if '--g3-rsp-trace-token' in sys.argv:
        i = sys.argv.index('--g3-rsp-trace-token')
        RSP_TRACE_TOKEN = int(sys.argv[i + 1])
        if not RSP_GROUP_TRACE or not 0 <= RSP_TRACE_TOKEN < 254:
            raise SystemExit('--g3-rsp-trace-token N (0..253) requires --g3-rsp-group-trace')
        del sys.argv[i:i + 2]
    EDGE_GROUP_COUNT = '--g3-edge-group-count' in sys.argv[1:]
    if EDGE_GROUP_COUNT: sys.argv.remove('--g3-edge-group-count')
    if EDGE_GROUP_COUNT and not EDGE_TRACE:
        raise SystemExit('--g3-edge-group-count requires --g3-edge-trace')
    EDGE_STALL_EMU = '--g3-stall-emu' in sys.argv[1:]
    if EDGE_STALL_EMU: sys.argv.remove('--g3-stall-emu')
    EDGE_STALL_PROBE = '--g3-stall-probe' in sys.argv[1:]
    if EDGE_STALL_PROBE: sys.argv.remove('--g3-stall-probe')
    EDGE_TOKEN_SUMMARY = '--g3-edge-token-summary' in sys.argv[1:]
    if EDGE_TOKEN_SUMMARY: sys.argv.remove('--g3-edge-token-summary')
    if EDGE_STALL_EMU and not EDGE_STALL_PROBE:
        raise SystemExit('--g3-stall-emu requires --g3-stall-probe')
    if EDGE_STALL_PROBE and not (EDGE_TRACE and EDGE_TOKEN_SUMMARY):
        raise SystemExit('--g3-stall-probe requires --g3-edge-trace --g3-edge-token-summary')
    if EDGE_TOKEN_SUMMARY and not EDGE_TRACE:
        raise SystemExit('--g3-edge-token-summary requires --g3-edge-trace')
    EDGE_TOKEN_EVENTS = '--g3-edge-token-events' in sys.argv[1:]
    if EDGE_TOKEN_EVENTS: sys.argv.remove('--g3-edge-token-events')
    EDGE_STAGE_ACC = '--g3-edge-stage-acc' in sys.argv[1:]
    if EDGE_STAGE_ACC: sys.argv.remove('--g3-edge-stage-acc')
    if EDGE_STAGE_ACC and not EDGE_TOKEN_EVENTS: raise SystemExit('--g3-edge-stage-acc requires --g3-edge-token-events')
    if EDGE_TOKEN_EVENTS and (not EDGE_GROUP_COUNT or EDGE_TOKEN_SUMMARY):
        raise SystemExit('--g3-edge-token-events requires group count and excludes token summary')
    if EDGE_RING_PROBE and (EDGE_GROUP_COUNT or EDGE_TOKEN_SUMMARY or EDGE_TOKEN_EVENTS):
        raise SystemExit('--g3-edge-ring-probe excludes other edge modes')
    RESOURCE_SAMPLE = '--g3-resource-sample' in sys.argv[1:]
    if RESOURCE_SAMPLE: sys.argv.remove('--g3-resource-sample')
    STACK_PAINT = '--g3-stack-paint' in sys.argv[1:]
    if STACK_PAINT: sys.argv.remove('--g3-stack-paint')
    GUARD_PROFILE = '--g3-guard-profile' in sys.argv[1:]
    if GUARD_PROFILE: sys.argv.remove('--g3-guard-profile')
    if '--g3-production' in sys.argv[1:]:
        sys.argv.remove('--g3-production'); os.environ['X5V6_PROD'] = '1'
    if '--g3-status-small' in sys.argv[1:]:  # opt-in 160x32 status plane (b-7bk.13); default builds unchanged
        sys.argv.remove('--g3-status-small'); os.environ['X5V6_STATUS_SMALL'] = '1'
    RESIDENT_PREFIX = '--g3-resident-prefix' in sys.argv[1:]
    if RESIDENT_PREFIX: sys.argv.remove('--g3-resident-prefix')
    RESIDENT_TENSORS = '--g3-resident-tensors' in sys.argv[1:]
    if RESIDENT_TENSORS: sys.argv.remove('--g3-resident-tensors')
    ATTN_FUSED = '--g3-attention-fused-halves' in sys.argv[1:]
    if ATTN_FUSED: sys.argv.remove('--g3-attention-fused-halves')
    ATTN_KBANK_1024 = '--g3-attention-kbank1024' in sys.argv[1:]
    if ATTN_KBANK_1024: sys.argv.remove('--g3-attention-kbank1024')
    matches = [i for i,a in enumerate(sys.argv) if a == '--g3-attention-runahead']
    if len(matches) > 1: raise SystemExit('duplicate --g3-attention-runahead')
    if matches:
        i = matches[0]
        if i+1 >= len(sys.argv) or sys.argv[i+1] not in ('2','3','4','8'):
            raise SystemExit('--g3-attention-runahead requires depth 2, 3, 4 or 8')
        ATTN_RUNAHEAD = int(sys.argv[i+1])
        del sys.argv[i:i+2]
    ATTN_CHUNK_PROBE = '--g3-attn-chunk-probe' in sys.argv[1:]
    if ATTN_CHUNK_PROBE: sys.argv.remove('--g3-attn-chunk-probe')
    ATTN_CHUNK_STUB = '--g3-attn-chunk-stub' in sys.argv[1:]
    if ATTN_CHUNK_STUB: sys.argv.remove('--g3-attn-chunk-stub')
    if ATTN_CHUNK_STUB and not ATTN_CHUNK_PROBE:
        raise SystemExit('--g3-attn-chunk-stub requires --g3-attn-chunk-probe')
    FPGA_PROF = '--g3-fpga-prof' in sys.argv[1:]
    if FPGA_PROF: sys.argv.remove('--g3-fpga-prof')
    legacy = '--g3-legacy-runtime' in sys.argv[1:]
    if legacy: sys.argv.remove('--g3-legacy-runtime')
    RUNTIME_GUARD = not legacy and '--g3-sustained' in sys.argv and '--g3-physical' in sys.argv and '--g3-sustained-debug' not in sys.argv
    if RUNTIME_GUARD and not no_attn_align: ATTN_ALIGN_1024 = True
    if EDGE_TRACE and no_attn_align: raise SystemExit('edge trace requires 1024-byte attention alignment')
    # Explicit opt-outs suppress the corresponding guarded default. Reject
    # contradictory requests rather than silently changing an experiment.
    optional = ('--g3-input-priority', '--g3-tile-epilogue',
                '--g3-ffn-expert-overlap', '--g3-ffn-tile', '--g3-ring-regions',
                '--g3-rsp-gemv-sched')
    disabled = set()
    for flag in optional:
        off = flag.replace('--g3-', '--g3-no-', 1)
        if off in sys.argv[1:]:
            if flag in sys.argv[1:]: raise SystemExit('choose ' + flag + ' or ' + off + ', not both')
            sys.argv.remove(off); disabled.add(flag)
    if RUNTIME_GUARD:
        for flag in ('--g3-input-priority', '--g3-tile-epilogue', '--g3-rsp-gemv-sched',
                     '--g3-rsp-attention-sched', '--g3-attention-pipeline', '--g3-ffn-expert-overlap',
                     '--g3-attn-tail-clear', '--g3-input-cache', '--g3-no-trace-buffer',
                     '--g3-sustained-profile', '--g3-t75', '--g3-ring-regions'):
            if flag not in disabled and flag not in sys.argv[1:]: sys.argv.append(flag)
        if ('--g3-ffn-tile' not in disabled and '--g3-tile-epilogue' in sys.argv[1:]
                and '--g3-ffn-expert-overlap' in sys.argv[1:] and '--g3-ffn-tile' not in sys.argv[1:]):
            sys.argv.append('--g3-ffn-tile')
    RING_REGIONS = '--g3-ring-regions' in sys.argv[1:]
    if RING_REGIONS: sys.argv.remove('--g3-ring-regions')
    if RING_REGIONS and not RUNTIME_GUARD: raise SystemExit('--g3-ring-regions requires guarded physical sustained mode')
    if GUARD_PROFILE and not RUNTIME_GUARD: raise SystemExit('--g3-guard-profile requires guarded physical sustained mode')
    if STACK_PAINT and (not RUNTIME_GUARD or RESOURCE_SAMPLE): raise SystemExit('--g3-stack-paint requires guarded sustained mode without resource sampling')
    if RSP_GROUP_TRACE and (not RUNTIME_GUARD or EDGE_GROUP_COUNT or RESOURCE_SAMPLE):
        raise SystemExit('--g3-rsp-group-trace requires guarded mode without group count or resource sampling')
    if INSITU_GROUP and (not RUNTIME_GUARD or EDGE_TRACE or RESOURCE_SAMPLE): raise SystemExit('--g3-insitu-group requires guarded sustained mode without edge or resource sampling')
    if EDGE_TRACE and ((not RUNTIME_GUARD and not EDGE_STALL_EMU) or RESOURCE_SAMPLE): raise SystemExit('--g3-edge-trace requires guarded sustained mode or stall emulator check, without resource sampling')
    if RESOURCE_SAMPLE and not RUNTIME_GUARD: raise SystemExit('--g3-resource-sample requires guarded physical sustained mode')
    INPUT_PRIORITY = '--g3-input-priority' in sys.argv[1:]
    if INPUT_PRIORITY: sys.argv.remove('--g3-input-priority')
    HEAD_B_PI = '--g3-head-b-pi' in sys.argv[1:]
    if HEAD_B_PI: sys.argv.remove('--g3-head-b-pi')
    CPU_GEMV_SPLIT = '--g3-cpu-gemv-split' in sys.argv[1:]
    if CPU_GEMV_SPLIT: sys.argv.remove('--g3-cpu-gemv-split')
    if CPU_GEMV_SPLIT and '--g3-rsp-gemv-sched' not in sys.argv: raise SystemExit('--g3-cpu-gemv-split requires --g3-rsp-gemv-sched')
    if CPU_GEMV_SPLIT and '--g3-sustained-profile' in sys.argv: raise SystemExit('CPU split does not support sustained profile')
    TILE_EPILOGUE = '--g3-tile-epilogue' in sys.argv[1:]
    if TILE_EPILOGUE: sys.argv.remove('--g3-tile-epilogue')
    if INSITU_GROUP and not TILE_EPILOGUE: raise SystemExit('--g3-insitu-group requires tile epilogue')
    if EDGE_GROUP_COUNT and not TILE_EPILOGUE:
        raise SystemExit('--g3-edge-group-count requires --g3-tile-epilogue')
    paired_requested = '--g3-rsp-gemv-paired' in sys.argv[1:]
    legacy_requested = '--g3-rsp-gemv-legacy' in sys.argv[1:]
    if paired_requested: sys.argv.remove('--g3-rsp-gemv-paired')
    if legacy_requested: sys.argv.remove('--g3-rsp-gemv-legacy')
    if paired_requested and legacy_requested:
        raise SystemExit('choose paired or legacy GEMV, not both')
    legacy_only = CPU_GEMV_SPLIT or '--overlap' in sys.argv
    if paired_requested and legacy_only:
        raise SystemExit('paired GEMV is incompatible with CPU split and legacy --overlap')
    RSP_GEMV_PAIRED = not (legacy_requested or legacy_only)
    if RSP_GROUP_TRACE and (not RSP_GEMV_PAIRED or not TILE_EPILOGUE):
        raise SystemExit('--g3-rsp-group-trace requires paired GEMV and tile epilogue')
    if EDGE_GROUP_COUNT and not RSP_GEMV_PAIRED:
        raise SystemExit('--g3-edge-group-count requires paired GEMV')
    RSP_GEMV_SCHED = '--g3-rsp-gemv-sched' in sys.argv[1:] or RSP_GEMV_PAIRED
    if '--g3-rsp-gemv-sched' in sys.argv: sys.argv.remove('--g3-rsp-gemv-sched')
    RSP_ATTN_SCHED = '--g3-rsp-attention-sched' in sys.argv[1:]
    if RSP_ATTN_SCHED: sys.argv.remove('--g3-rsp-attention-sched')
    router_args = [i for i, arg in enumerate(sys.argv[1:], 1) if arg == '--g3-router-intermediate']
    if len(router_args) > 1: raise SystemExit('duplicate --g3-router-intermediate')
    if router_args:
        i=router_args[0]
        if i+1 == len(sys.argv): raise SystemExit('--g3-router-intermediate requires extractor directory')
        spec = importlib.util.spec_from_file_location('g3_router_pack', HERE / 'pack_trained_router.py')
        packer = importlib.util.module_from_spec(spec); spec.loader.exec_module(packer)
        ROUTER_PAYLOAD = packer.pack(Path(sys.argv[i+1]))
        del sys.argv[i:i+2]
    FFN_OVERLAP = '--g3-ffn-expert-overlap' in sys.argv[1:]
    if FFN_OVERLAP: sys.argv.remove('--g3-ffn-expert-overlap')
    FFN_TILE = '--g3-ffn-tile' in sys.argv[1:]
    if FFN_TILE: sys.argv.remove('--g3-ffn-tile')
    if RESOURCE_SAMPLE and (not RSP_GEMV_PAIRED or not RSP_ATTN_SCHED or not TILE_EPILOGUE):
        raise SystemExit('--g3-resource-sample requires paired GEMV, attention schedule and tile epilogue')
    if FFN_TILE and (not FFN_OVERLAP or not TILE_EPILOGUE):
        raise SystemExit('--g3-ffn-tile requires --g3-ffn-expert-overlap and --g3-tile-epilogue')
    ATTN_PIPELINE = '--g3-attention-pipeline' in sys.argv[1:]
    if ATTN_PIPELINE: sys.argv.remove('--g3-attention-pipeline')
    if ATTN_RUNAHEAD and not (RUNTIME_GUARD and RSP_ATTN_SCHED and ATTN_PIPELINE and '--g3-t75' in sys.argv[1:]):
        raise SystemExit('--g3-attention-runahead requires guarded physical sustained T75, scheduled attention and attention pipeline')
    if ATTN_RUNAHEAD and (ATTN_FUSED or ATTN_KBANK_1024 or ATTN_CHUNK_PROBE or FPGA_PROF):
        raise SystemExit('--g3-attention-runahead excludes fused, kbank1024 and attention/FPGA probes')
    if ATTN_FUSED and not (RUNTIME_GUARD and RSP_ATTN_SCHED and ATTN_PIPELINE):
        raise SystemExit('--g3-attention-fused-halves requires guarded physical sustained, scheduled attention and attention pipeline')
    if ATTN_KBANK_1024 and not (RUNTIME_GUARD and RSP_ATTN_SCHED and ATTN_PIPELINE and '--g3-t75' in sys.argv[1:]):
        raise SystemExit('--g3-attention-kbank1024 requires guarded physical sustained, T75, scheduled attention and attention pipeline')
    if ATTN_KBANK_1024 and (ATTN_FUSED or ATTN_CHUNK_PROBE or FPGA_PROF):
        raise SystemExit('--g3-attention-kbank1024 excludes fused halves and attention/FPGA probes')
    ATTN_TAIL_CLEAR = '--g3-attn-tail-clear' in sys.argv[1:]
    if ATTN_TAIL_CLEAR: sys.argv.remove('--g3-attn-tail-clear')
    T75 = '--g3-t75' in sys.argv[1:]
    if T75: sys.argv.remove('--g3-t75')
    TRAINED_ROUTER_ONLY = '--g3-trained-router-only' in sys.argv[1:]
    if TRAINED_ROUTER_ONLY: sys.argv.remove('--g3-trained-router-only')
    NO_TRACE_BUFFER = '--g3-no-trace-buffer' in sys.argv[1:]
    if NO_TRACE_BUFFER: sys.argv.remove('--g3-no-trace-buffer')
    TWO_SLOT_RING = '--g3-two-slot-ring' in sys.argv[1:]
    if TWO_SLOT_RING: sys.argv.remove('--g3-two-slot-ring')
    if '--g3-expert-slots' in sys.argv[1:]:
        i = sys.argv.index('--g3-expert-slots'); EXPERT_SLOTS = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
        if EXPERT_SLOTS not in (1, 2) or not RING_REGIONS: raise SystemExit('--g3-expert-slots N (1|2) requires --g3-ring-regions')
    SD_VERIFY_REUSE = '--g3-sd-verify-reuse' in sys.argv[1:]
    if SD_VERIFY_REUSE: sys.argv.remove('--g3-sd-verify-reuse')
    if RING_REGIONS and TWO_SLOT_RING: raise SystemExit('--g3-ring-regions requires the three-slot ring')
    ROWS_ON_SD = '--g3-rows-on-sd' in sys.argv[1:]
    if ROWS_ON_SD: sys.argv.remove('--g3-rows-on-sd')
    if '--g3-sd-rows-lba' in sys.argv[1:]:
        i = sys.argv.index('--g3-sd-rows-lba')
        if i + 1 == len(sys.argv) or not ROWS_ON_SD: raise SystemExit('--g3-sd-rows-lba N requires --g3-rows-on-sd')
        SD_ROWS_LBA = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
    INPUT_ROW_CACHE = '--g3-input-cache' in sys.argv[1:]
    if INPUT_ROW_CACHE: sys.argv.remove('--g3-input-cache')
    cache_args = [i for i, arg in enumerate(sys.argv[1:], 1) if arg == '--g3-input-cache-ways']
    if len(cache_args) > 1: raise SystemExit('duplicate --g3-input-cache-ways')
    if cache_args:
        i=cache_args[0]
        if i+1 == len(sys.argv): raise SystemExit('--g3-input-cache-ways requires a value')
        INPUT_CACHE_WAYS=int(sys.argv[i+1]); del sys.argv[i:i+2]
        if not INPUT_ROW_CACHE or not 1 <= INPUT_CACHE_WAYS <= 32:
            raise SystemExit('--g3-input-cache-ways requires --g3-input-cache and 1..32')
    SUSTAINED_PROFILE = '--g3-sustained-profile' in sys.argv[1:]
    if SUSTAINED_PROFILE: sys.argv.remove('--g3-sustained-profile')
    SUSTAINED_DEBUG = '--g3-sustained-debug' in sys.argv[1:]
    if SUSTAINED_DEBUG: sys.argv.remove('--g3-sustained-debug')
    SUSTAINED = '--g3-sustained' in sys.argv[1:]
    if (SUSTAINED_DEBUG or SUSTAINED_PROFILE) and not SUSTAINED: raise SystemExit('diagnostic/profile requires --g3-sustained')
    if SUSTAINED_DEBUG and SUSTAINED_PROFILE: raise SystemExit('choose diagnostic or profile')
    if T75 and SUSTAINED_DEBUG: raise SystemExit('--g3-t75 is incompatible with shortened diagnostic replay')
    if SUSTAINED: sys.argv.remove('--g3-sustained')
    SUSTAINED_HOST = SUSTAINED or '--g3-sustained-host' in sys.argv[1:]
    if '--g3-sustained-host' in sys.argv: sys.argv.remove('--g3-sustained-host')
    if T75 and not SUSTAINED_HOST:
        raise SystemExit('--g3-t75 requires --g3-sustained-host or --g3-sustained')
    PHYSICAL = '--g3-physical' in sys.argv[1:]
    if PHYSICAL: sys.argv.remove('--g3-physical')
    arch_args = [i for i, arg in enumerate(sys.argv[1:], 1) if arg == '--g3-architecture']
    if len(arch_args) > 1: raise SystemExit('duplicate --g3-architecture')
    if arch_args:
        i=arch_args[0]
        if i+1 == len(sys.argv): raise SystemExit('--g3-architecture requires JSON file')
        SD_GEOMETRY = architecture_geometry(Path(sys.argv[i+1]))
        G3_VOCAB = int(SD_GEOMETRY.get('vocab_size', 16384))
        del sys.argv[i:i+2]
    if ROUTER_PAYLOAD is not None and SD_GEOMETRY is None:
        raise SystemExit('--g3-router-intermediate requires --g3-architecture for routing semantics')
    extent_args = [i for i, arg in enumerate(sys.argv[1:], 1) if arg == '--g3-sd-extents']
    if len(extent_args) > 1: raise SystemExit('duplicate --g3-sd-extents')
    if extent_args:
        i = extent_args[0]
        if i + 1 == len(sys.argv): raise SystemExit('--g3-sd-extents requires JSON file')
        import json
        SD_EXTENTS = sol11.validate_extents(json.loads(Path(sys.argv[i+1]).read_text()), sol11.geometry_sectors(SD_GEOMETRY))
        del sys.argv[i:i+2]
    # Bank location is a build-time ABI, not an offset added to the old LBA.
    # It must be set only after filesystem ownership/contiguity is established.
    base_args = [i for i, arg in enumerate(sys.argv[1:], 1) if arg == '--g3-sd-base' or arg.startswith('--g3-sd-base=')]
    if len(base_args) > 1:
        raise SystemExit('duplicate --g3-sd-base')
    if base_args:
        i = base_args[0]
        if sys.argv[i] == '--g3-sd-base':
            if i + 1 == len(sys.argv): raise SystemExit('--g3-sd-base requires a value')
            value = sys.argv[i+1]; del sys.argv[i:i+2]
        else:
            value = sys.argv[i].split('=', 1)[1]; del sys.argv[i]
        SD_BASE = int(value, 0)
    if not sol11.BASE_MIN <= SD_BASE <= 0xffffffff-sol11.geometry_sectors(SD_GEOMETRY)+1:
        raise SystemExit('g3 SD base outside checked 32-bit LBA range')
    # Do not let later duplicate options undo the fixed runtime ABI or EMU-only safety.
    fixed = {'--builds', '--moe-e', '--moe-shared', '--moe-expert', '--engram', '--vocab', '--engram-rows12'}
    if any(arg.split('=', 1)[0] in fixed for arg in sys.argv[1:]):
        raise SystemExit('G3 wrapper fixes model geometry and real Engram; do not override them')
    if SUSTAINED_HOST and ('--ctx' not in sys.argv or sys.argv[sys.argv.index('--ctx')+1] != '256'):
        raise SystemExit('sustained mode requires --ctx 256 (128 prompt plus 127 generated inputs)')
    if SUSTAINED != PHYSICAL and SUSTAINED_HOST and PHYSICAL:
        raise SystemExit('physical sustained build requires --g3-sustained')
    if SUSTAINED and not PHYSICAL:
        raise SystemExit('--g3-sustained requires --g3-physical')
    if TRAINED_ROUTER_ONLY and ROUTER_PAYLOAD is None:
        raise SystemExit('--g3-trained-router-only requires --g3-router-intermediate')
    if NO_TRACE_BUFFER and (not SUSTAINED or SUSTAINED_DEBUG):
        raise SystemExit('--g3-no-trace-buffer requires non-diagnostic sustained mode')
    if TILE_EPILOGUE and CPU_GEMV_SPLIT:
        raise SystemExit('tile epilogue and CPU GEMV split are incompatible')
    if INPUT_PRIORITY and (not SUSTAINED or not PHYSICAL):
        raise SystemExit('--g3-input-priority requires physical sustained mode')
    if TILE_EPILOGUE and (not SUSTAINED or not RSP_GEMV_SCHED):
        raise SystemExit('--g3-tile-epilogue requires sustained physical and scheduled GEMV')
    if FFN_OVERLAP and not SUSTAINED:
        raise SystemExit('--g3-ffn-expert-overlap requires sustained physical mode')
    if ATTN_PIPELINE and not SUSTAINED:
        raise SystemExit('--g3-attention-pipeline requires sustained physical mode')
    if EDGE_STALL_EMU and (SUSTAINED or PHYSICAL):
        raise SystemExit('--g3-stall-emu is a non-sustained emulator-only check')
    if TWO_SLOT_RING and not (SUSTAINED or EDGE_STALL_EMU):
        raise SystemExit('--g3-two-slot-ring requires sustained physical mode or stall emulator check')
    if SD_VERIFY_REUSE and not SUSTAINED:
        raise SystemExit('--g3-sd-verify-reuse requires sustained physical mode')
    if (ATTN_CHUNK_PROBE or FPGA_PROF) and not (SUSTAINED and PHYSICAL and RUNTIME_GUARD and T75 and RSP_ATTN_SCHED):
        raise SystemExit('G3 probes require guarded physical sustained t75 with scheduled RSP attention')
    if ATTN_CHUNK_PROBE and (ATTN_FUSED or not ATTN_PIPELINE):
        raise SystemExit('--g3-attn-chunk-probe requires the unfused pipelined attention path')
    if RESIDENT_PREFIX and (not RSP_GEMV_PAIRED or TWO_SLOT_RING or RESOURCE_SAMPLE or EDGE_TRACE or
                            (not RUNTIME_GUARD and (SUSTAINED or PHYSICAL or SUSTAINED_HOST or TRAINED_EXPORT is not None))):
        raise SystemExit('--g3-resident-prefix requires paired three-slot physical guarded mode, or the synthetic emulator-only smoke')
    if RESIDENT_TENSORS and (not RSP_GEMV_PAIRED or TWO_SLOT_RING or not RING_REGIONS or EXPERT_SLOTS != 2 or
            not PHYSICAL or not SUSTAINED or not T75 or not RUNTIME_GUARD or not SUSTAINED_HOST or
            TRAINED_EXPORT is None or RESOURCE_SAMPLE or EDGE_TRACE or RESIDENT_PREFIX or
            '--ffn-data-pad' in sys.argv[1:]):
        raise SystemExit('--g3-resident-tensors requires trained guarded physical sustained T75, paired GEMV, three shared ring regions, two expert slots, and zero FFN data padding')
    if PHYSICAL:
        if SD_EXTENTS is None or '--emu' in sys.argv[1:]:
            raise SystemExit('physical mode requires explicit checked extents and forbids --emu')
        upstream.CASES = upstream.SD_CASES = upstream.STEADY_CASES = ['p5_sd8_hold_steady']
    # Restrict this wrapper to the shape its factor ABI and guest binding implement.
    widths = (SD_GEOMETRY['shared_ffn_hidden'], SD_GEOMETRY['expert_ffn_hidden']) if SD_GEOMETRY else (704, 640)
    sys.argv[1:1] = (['--a2-flex-widths'] if widths != (704, 640) else []) + ['--builds', 'g5l2', '--moe-e', str(geom_d_e()[1]), '--moe-shared', str(widths[0]), '--moe-expert', str(widths[1])] + ([] if TRAINED_ROUTER_ONLY else ['--moe-router-gemv', '--a2-router-defer']) + ['--engram', 'real', '--vocab', str(G3_VOCAB)] + ([] if PHYSICAL else ['--emu'])
    upstream.main()
