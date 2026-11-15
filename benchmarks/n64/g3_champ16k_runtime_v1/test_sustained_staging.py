"""Narrow source/stream contract checks for the sustained guest and host."""
import importlib.util
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts import build_g3_stream_decoder_v1 as builder

paired = (Path(__file__).parent / 'rsp_scaled_i4_paired.S').read_text()
counted = builder.instrument_group_counter(paired)
assert counted.count('sw zero, 40(t0)') == 1
assert counted.count('addiu t1, t1, 1\n sw t1, 40(t0)') == 1
assert counted.index('addiu t1, t1, 1') > counted.index('.Lbatch_no_prefetch:')
assert counted.index('addiu t1, t1, 1') < counted.index('bnez s6, .Lbatch_group_loop')
try:
    builder.instrument_group_counter(paired.replace('ScaledGemv_Batch:\n', '', 1))
    raise AssertionError('missing assembly anchor accepted')
except ValueError:
    pass
fenced = paired.replace(' RSPQ_DefineCommand ScaledGemv_Batch, 32\n',
                        ' RSPQ_DefineCommand ScaledGemv_Batch, 32\n RSPQ_DefineCommand ScaledGemv_FenceInit, 4\n', 1)
fenced = fenced.replace(' bnez t2, .Lbatch_chunk_wait_idle\n nop\n vxor $v00',
                        ' bnez t2, .Lbatch_chunk_wait_idle\n nop\n li t4, GV_PARAM\n sw s2, 36(t4)\n vxor $v00', 1)
fenced = fenced.replace(' jal DMAWaitIdle\n nop\n move ra, s7\n jr ra\n nop',
                        ' jal DMAWaitIdle\n nop\n li t4, GV_PARAM\n sw s2, 36(t4)\n move ra, s7\n jr ra\n nop', 1)
fenced += '\nScaledGemv_FenceInit:\n li t0, GV_PARAM\n sw zero, 36(t0)\n jr ra\n nop\n'
probe_overlay = Path(__file__).parent.parent / 'g3_group_counter_probe/rsp_scaled_i4.S'
# D640 adds conditional memory maps and a serialized DMA branch, so the
# generated source is intentionally different from this frozen D512 fixture.
# test_d640_rsp.py checks their D512 *assembled images* byte-for-byte.
instrumented = builder.instrument_group_counter(fenced)
legacy = probe_overlay.read_text()
for anchor in (' RSPQ_DefineCommand ScaledGemv_FenceInit, 4',
               'sw zero, 40(t0)', 'addiu t1, t1, 1\n sw t1, 40(t0)',
               'ScaledGemv_FenceInit:'):
    assert instrumented.count(anchor) == legacy.count(anchor) == 1

builder.PHYSICAL = True
builder.SUSTAINED = True
builder.RUNTIME_GUARD = True
builder.TILE_EPILOGUE = True
builder.RSP_GROUP_TRACE = True
builder.T75 = True
trace_main = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert trace_main.count('g3_rsp_trace_prepare();') == 1
assert trace_main.count('g3_rsp_trace_set(true);') == 1
assert trace_main.count('g3_rsp_trace_set(false);') == 1
assert trace_main.count('g3_rsp_trace_dump();') == 1
assert 'if (pos==127) g3_rsp_trace_set(true);' in trace_main and 'else if (pos==128) g3_rsp_trace_set(false);' in trace_main
assert 'G3_OP_B(17); bool g3_pi_ok=pos<127 || x5_pi_fast_set(true); G3_OP_E(17);' in trace_main
assert 'G3_OP_B(18); bool cleared=x5_pi_fast_set(false); G3_OP_E(18);' in trace_main
builder.RSP_TRACE_TOKEN = 40
assert 'if (pos==40) g3_rsp_trace_set(true);' in builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
builder.RSP_TRACE_TOKEN = 127
builder.RSP_GROUP_TRACE = False
builder.T75 = False
builder.TILE_EPILOGUE = False
builder.RUNTIME_GUARD = False
s = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 'LOADS_PER_STEP * 255u' in s
assert 'pos<255' in s and 'pos>=127' in s
assert 'eng_timed=false; eng_apply=true' in s
assert 'sd_token_start(&stream,pos)' in s
assert 'pos>=127 && !x5_pi_fast_set(true)' in s
assert 'held=x5_dom1_is(4u,0u)' in s and 'cleared=x5_pi_fast_set(false)' in s
assert 'history[2*(pos+1)]' in s
assert 'half*128*E_HD' in s and 'half*128*2' in s
assert 'g3_val_second' in s and '+second[d]' in s
assert 'kernel_cache_wbi(g3_val_second,sizeof g3_val_second)' in s
assert 'engram_ticks=%u' in s and 'g3_stage_eng_overlap' in s
assert 'G3_SUSTAINED_TOKEN' in s and 'G3_SUSTAINED_DONE' in s
assert s.count('"p5_sd8_hold_steady", "p5_sd8_hold"') == 1
assert 'G3_DIAG,pos=' not in s
builder.T75 = True
t75 = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 't64_t75_select(&g3_t75,state.q6,E_VOCAB,&selected)' in t75
assert 't64_t75_observe(&g3_t75,selected)' in t75 and 'G3_T75_SUMMARY,count=' in t75
assert 'sampler_total+=ticks' in t75 and 'sampler_min' in t75 and 'sampler_max' in t75
builder.T75 = False
builder.SUSTAINED_DEBUG = True
diag = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 'G3_DIAG,pos=' in diag and 'eng_timed=(pos==136)' in diag
assert 'e_cpu_backend.key_dots(&state' in diag and 'e_cpu_backend.value_dots(&state' in diag
assert 'pos<137' in diag and 'LOADS_PER_STEP * 137u' in diag and 'tokens=10,prompt=128' in diag
builder.SUSTAINED_DEBUG = False
builder.SUSTAINED_PROFILE = True
profile = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 'G3_PROFILE_IO' in profile and 'G3_PROFILE_STAGE' in profile and 'G3_PROFILE_TOTAL' in profile
assert profile.count('g3_prof_rspq_wait(); x5t') == 3
assert 'G3_BUSY_CHAIN,bins_ticks=' in profile
assert profile.count('g3_busy_update(true,g3_busy_wait);') == 2
assert 'if (!busy && g3_busy_pi) g3_busy_update(false,g3_busy_wait);' in profile
assert 'id=%u,crc=%08x,total_ticks=%u,sd_job_ticks=%u' not in profile
# The deployment's no-trace, sampled profile must compose; profiling has
# its own counters and must not silently allocate the large trace buffers.
builder.NO_TRACE_BUFFER = True
builder.T75 = True
lean_profile = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 'G3_PROFILE_IO' in lean_profile and 'G3_T75_SUMMARY,count=' in lean_profile
assert 'G3_PROFILE_STAGE,layer=' not in lean_profile and 'G3_PROFILE_OP,layer=' not in lean_profile
assert 'G3_BUSY_CHAIN,bins_ticks=' in lean_profile
assert 'id=%u,crc=%08x,total_ticks=%u,sd_job_ticks=%u' in lean_profile
assert 'Sustained-only: x5t_on remains zero' in lean_profile
assert 'trace_mem = memalign(64, (TRACE_MAIN_CAP + TRACE_ISR_CAP)' not in lean_profile
assert lean_profile.count('g3_prof_rspq_wait(); x5t') == 3
builder.ATTN_PIPELINE = True
pipe = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert '#define G3_ATTN_SP_WAIT g3_prof_sp_wait' in pipe
assert '#include "g3_attention_pipeline.h"' in pipe
assert '.attention_core = g3_attention_pipeline' in pipe
assert 'static bool g3_prof_sp_wait(' in pipe
builder.ATTN_PIPELINE = False
builder.FFN_OVERLAP = True
ffn = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert '#define G3_FFN_SP_WAIT g3_prof_sp_wait' in ffn
assert '#include "g3_ffn_overlap.h"' in ffn
assert '.ffn_gate_up = g3_ffn_overlap, .ffn_expert_cached = g3_ffn_expert_cached' in ffn
builder.TILE_EPILOGUE = True
builder.FFN_TILE = True
ffn_tile = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert '#define G3_FFN_TILE 1' in ffn_tile
assert ffn_tile.index('#include "g3_tile_epilogue.h"') < ffn_tile.index('#include "g3_ffn_overlap.h"')
builder.EDGE_TRACE = True
builder.EDGE_RING_PROBE = True
ring_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert 'W7_CHAIN_TRACE_EDGES 1' in ring_trace and 'W7_RING_OBSERVE' in ring_trace
assert 'g3_edge_event(85,k,1)' in ring_trace and 'g3_edge_event(85,k,2)' in ring_trace
assert 'g3_edge_event(86,k,1)' in ring_trace
assert 'T64EDGE,RING_GEOMETRY,group=' in ring_trace
assert 'pos>=126 && pos<=127' in ring_trace
assert 'if (pos!=126) { g3_edge_active=false; g3_edge_capture=false; }' in ring_trace
assert ring_trace.index('T64EDGE,RING_GEOMETRY,group=') > ring_trace.index('sustained_finish_quiesce')
builder.EDGE_RING_PROBE = False
# The emulator surrogate must surround the existing four-token loop; it does
# not use the physical SRAM configuration or claim an SD-path check.
builder.SUSTAINED = False
builder.RUNTIME_GUARD = False
builder.NO_TRACE_BUFFER = False
builder.SUSTAINED_PROFILE = False
builder.FFN_OVERLAP = False
builder.FFN_TILE = False
builder.TILE_EPILOGUE = False
builder.EDGE_TOKEN_SUMMARY = True
builder.EDGE_STALL_PROBE = True
builder.EDGE_STALL_EMU = True
emu_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=True).decode()
assert emu_trace.index('g3_token_begin(j)') < emu_trace.index('tok_id[j] = sd_ok ? e_step')
assert emu_trace.index('g3_token_record_chain(j,') > emu_trace.index('tok_id[j] = sd_ok ? e_step')
assert 'g3_edge_enabled=1; g3_edge_init(' in emu_trace and 'g3_edge_startup()' not in emu_trace
builder.TWO_SLOT_RING = True
two_emu_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=True).decode()
assert '(int)chain.ring.finished[2]' not in two_emu_trace
builder.TWO_SLOT_RING = False
builder.SUSTAINED = True
builder.RUNTIME_GUARD = True
builder.NO_TRACE_BUFFER = True
builder.SUSTAINED_PROFILE = True
builder.FFN_OVERLAP = True
builder.FFN_TILE = True
builder.TILE_EPILOGUE = True
builder.EDGE_TOKEN_SUMMARY = False
builder.EDGE_STALL_PROBE = False
builder.EDGE_STALL_EMU = False
builder.EDGE_GROUP_COUNT = True
count_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert count_trace.count('g3_edge_group_observe(m, 1);') == 1
assert 'static void g3_edge_group_observe(const e_mat *m, unsigned path);' in count_trace
builder.EDGE_TOKEN_SUMMARY = True
token_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert token_trace.count('g3_token_begin(pos-127)') == 1
assert token_trace.count('g3_token_end(pos-127)') == 1
assert token_trace.index('g3_token_chain_begin(') < token_trace.index('sd_token_start(&stream,pos)')
assert token_trace.index('g3_token_record_chain(') > token_trace.index('sd_token_start(&stream,pos)')
assert 'T64BENCH,W7_CHAIN_TOKEN' not in token_trace
builder.EDGE_TOKEN_SUMMARY = False
builder.EDGE_TOKEN_EVENTS = True
event_trace = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert event_trace.count('g3_token_event_begin(pos-127)') == 1
assert event_trace.count('g3_token_event_end(pos-127)') == 1
assert 'g3_edge_capture=g3_edge_enabled && (pos>=127)' in event_trace
builder.EDGE_TOKEN_EVENTS = False
builder.EDGE_GROUP_COUNT = False
builder.EDGE_TRACE = False
builder.TILE_EPILOGUE = False
builder.FFN_TILE = False
builder.FFN_OVERLAP = False
builder.T75 = False
builder.NO_TRACE_BUFFER = False
builder.SUSTAINED_PROFILE = False
if len(sys.argv) > 1:
    lines = [line.split() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    assert len(lines) == 128 and all(len(x) == 9 for x in lines)
    for i, row in enumerate(lines):
        assert int(row[0]) == i and 0 <= int(row[1]) < 16384 and 0 <= int(row[2]) < 16384
        if i: assert row[1] == lines[i-1][2]
print('sustained staging and optional full autoregressive replay: PASS')

# Expert DMA reuses dead attention scratch and must flush it before launch.
from pathlib import Path
overlap = (Path(__file__).parent / "ffn_overlap.h").read_text()
assert 'sizeof(((e_state *)0)->kdots)' in overlap
assert 'kernel_cache_wbi(g3_expert_raw(s,0),2u * G3_EXPERT_RAW_BYTES)' in overlap
assert overlap.index('kernel_cache_wbi(g3_expert_raw(s,0)') < overlap.index('rspq_write(scaled_overlay,1')
assert 'static uint16_t g3_expert_raw[2]' not in overlap

# The in-situ probe must use the real completed GEMV and dump only after quiesce.
builder.INSITU_GROUP = True
builder.PHYSICAL = True
builder.SUSTAINED = True
builder.RUNTIME_GUARD = True
builder.EDGE_TRACE = False
builder.RESOURCE_SAMPLE = False
insitu = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
assert insitu.count('#include "g3_insitu_group_probe.h"') == 1
assert insitu.count('if (!g3_insitu_sample(m,q)) return false;') == 1
assert insitu.count('g3_insitu_dump();') == 1
assert insitu.index('g3_insitu_dump();') > insitu.index('sustained_finish_quiesce')

# Visitor releases the diagnostic display before creating its own display;
# guest reset must never write to the released framebuffer.
from stage_visitor_guest import stage as stage_visitor
builder.INSITU_GROUP = False
builder.RUNTIME_GUARD = False
visitor_base = builder.main_bytes(vi_off=False, a2=True, router_defer=True, emu=False).decode()
visitor = stage_visitor(visitor_base, (Path(__file__).parent / 'visitor_guest_driver.inc').read_text())
reset = visitor.split('static bool visitor_guest_reset', 1)[1].split('static bool visitor_guest_step', 1)[0]
assert 't64_status_update' not in reset
assert 't64_status_close();\n    visitor_ui_run();' in visitor
