"""Fail-closed, default-off source staging for CPU-exclusive and PI ownership evidence.

Only transforms memory-resident source strings supplied to the existing builder.
The guest RSP command START/END and SP DMA edges remain unmeasured; snapshots of
SP registers and enqueue-to-sync wall must NOT be mistaken for those edges.
"""
from __future__ import annotations
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

def once(s: str, old: str, new: str) -> str:
    if s.count(old) != 1:
        raise ValueError(f"tick instrumentation anchor drift ({s.count(old)}): {old[:100]!r}")
    return s.replace(old, new, 1)

def patch_header(raw: bytes, *, class_mask: int = 0, route: bool = True) -> bytes:
    if class_mask < 0 or class_mask >= 1 << 10 or (route and class_mask):
        raise ValueError("route and CPU details are exclusive; mask must fit 10 classes")
    if not route and (class_mask==0 or class_mask.bit_count()>2):
        raise ValueError("CPU captures require one or two classes")
    s=raw.decode("utf-8")
    s=(f"#define G3TK_CLASS_MASK {class_mask}u\n"
       f"#define G3TK_ROUTE_DETAIL {int(route)}\n"
       f"#define G3TK_LIGHT {int(os.environ.get('T64_G3TK_LIGHT')=='1')}\n"
       "static bool g3_tick_edge_allowed(unsigned event);\n"+s)
    s=once(s,"static g3_edge g3_edge_main[640], g3_edge_irq[256];",
           "static g3_edge g3_edge_main[704], g3_edge_irq[192];")
    s=once(s,"g3_edge_init(&g3_edges,g3_edge_main,640,g3_edge_irq,256);",
           "g3_edge_init(&g3_edges,g3_edge_main,704,g3_edge_irq,192);")
    s=once(s,"    if (!(event==EV_FENCE_BEG || event==EV_FENCE_END ||\n",
           "    if (!g3_tick_edge_allowed(event)) return;\n"
           "    if (!(event==EV_PI_ISSUE || event==EV_PI_COMPLETE ||\n"
           "          (event>=90 && event<=119) ||\n"
           "          event==EV_FENCE_BEG || event==EV_FENCE_END ||\n")
    s=once(s,"static void g3_edge_timer(int overflow)",
           (HERE/"tick_evidence.h").read_text()+"\nstatic void g3_edge_timer(int overflow)")
    s=once(s,"static void g3_edge_dump(void) {\n",
           "static void g3_edge_dump(void) {\n    g3_tick_dump();\n")
    return s.encode()

def patch_main(s: str) -> str:
    # Existing builder adds the chain's edge hooks and root declarations.
    # Keep exact observed order and pre-existing PI ISR as single issuing owner.
    old="w7_chain_poll(&chain, &chain_hw);"
    old2="w7_chain_poll(&chain,&chain_hw);"
    c1,c2=s.count(old),s.count(old2)
    if c1<3 or c2<1:
        raise ValueError(f"missing chain poll calls: {c1},{c2}")
    s=s.replace(old,"g3_tick_poll_probe();").replace(old2,"g3_tick_poll_probe();")
    # In-pass stamps (pass 0 tail = prepare of pass 1; PI-wait passes 4/8/12/16/20): prepare entry, sd_pass1_ready, chain_pass_start, fence, map.
    s=once(s,"    unsigned pidx = s->tok_pass++;\n","    unsigned pidx = s->tok_pass++; g3pp_ps(pidx,0);\n")
    s=once(s,"    if (s->sd_active && pidx == 1 && !sd_pass1_ready(s)) return false;\n",
           "    if (s->sd_active && pidx == 1 && !sd_pass1_ready(s)) return false;\n    g3pp_ps(pidx,1);\n")
    s=once(s,"    if (!sd_done || sd_failed) { X5_STEP_FAIL(\"engram_rows_not_ready\"",
           "    g3pp_ps(1,6);\n    if (!sd_done || sd_failed) { X5_STEP_FAIL(\"engram_rows_not_ready\"")
    s=once(s,"    bool loaded = false;\n    uint32_t map_ticks = 0;\n    if (pass == 0) {\n        x5t(EV_FENCE_BEG",
           "    g3pp_ps(pidx,2);\n    bool loaded = false;\n    uint32_t map_ticks = 0;\n    if (pass == 0) {\n        x5t(EV_FENCE_BEG")
    s=once(s,"        x5t(EV_FENCE_END, (uint16_t)k);\n        if (irq) chain_cache_finalize(k);",
           "        x5t(EV_FENCE_END, (uint16_t)k); g3pp_ps(pidx,3);\n        if (irq) chain_cache_finalize(k);")
    s=once(s,"        loaded = true;\n    }\n    if (s->trace_decode_boundaries","        loaded = true;\n    }\n    g3pp_ps(pidx,4);\n    if (s->trace_decode_boundaries")
    s=once(s,"static void p5_pi_isr(void) {",
           "static void g3_tick_poll_probe(void) {\n"
           "    g3_tick_mark m=g3_tick_begin(G3TK_POLL);\n"
           "    w7_chain_poll(&chain,&chain_hw);\n"
           "    g3_tick_end(G3TK_POLL,m);\n"
           "}\n"
           "static void p5_pi_isr(void) {")
    s=once(s,"    w7_chain_isr(&chain, &chain_hw);",
           "    g3_tick_mark m=g3_tick_begin(G3TK_ISR);\n"
           "    w7_chain_isr(&chain, &chain_hw);\n"
           "    g3_tick_end(G3TK_ISR,m);")
    # Precise *software* phase boundaries. PI_WR_LEN is the final register
    # write, NOT physical bus acceptance; route_ready is under a short mask.
    s=once(s,"    PI_REG_WR_LEN = bytes - 1u;\n",
           "    PI_REG_WR_LEN = bytes - 1u;\n"
           "    g3_edge_event(92,(unsigned)k,0); /* shared PI registers programmed */\n")
    s=once(s,"    PI_REG_WR_LEN = im->expert_bytes[l] - 1u;\n",
           "    PI_REG_WR_LEN = im->expert_bytes[l] - 1u;\n"
           "    g3_edge_event(93,(unsigned)k,0); /* expert registers programmed */\n")
    s=once(s,"    PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);",
           "    g3_edge_event(90,(unsigned)k,0); /* expert launch requested */\n"
           "    PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);")
    s=once(s,"    s->route_ready[next_pos] = 1;\n    enable_interrupts();",
           "    s->route_ready[next_pos] = 1;\n"
           "    g3_edge_event(91,next_pos,0); /* route publish observed */\n"
           "    enable_interrupts();")
    # CPU-exclusive cache operation, excluding count and hook overhead.
    for call in ("data_cache_hit_writeback((void *)p, n)",
                 "data_cache_hit_invalidate(p, n)",
                 "data_cache_hit_writeback_invalidate(p, n)"):
        s=once(s,"    uint32_t t = TICKS_READ(); "+call+";",
               "    g3_tick_mark cm=g3_tick_begin(G3TK_CACHE);\n"
               "    uint32_t t = TICKS_READ(); "+call+";\n"
               "    g3_tick_end(G3TK_CACHE,cm);")
    # Record real CPU call spans for non-pipelined fallback as well.
    s=once(s,"    x5t(EV_PASS_BEG, (uint16_t)pidx);\n    return true;",
           "    x5t(EV_PASS_BEG, (uint16_t)pidx); g3pp_pass_begin(pidx);\n    return true;")
    # PI issue/complete notes; the shared and expert ring paths each carry one pair.
    for ev,ty in (("EV_PI_ISSUE",0),("EV_PI_COMPLETE",1)):
        old=f"    x5t({ev}, (uint16_t)k);"
        if s.count(old)!=2: raise ValueError(f"PI note anchor drift {ev}: {s.count(old)}")
        s=s.replace(old,old+f" g3pp_pi_note({ty},(unsigned)k);")
    s=s.replace("rspq_flush();", "g3_tick_rsp_flush();")
    if s.count("g3_tick_rsp_flush();")<3:
        raise ValueError("RSP flush staging missed")
    return s

def patch_attention(raw: bytes) -> bytes:
    s=raw.decode()
    s=once(s,"static rspq_syncpoint_t g3_key_submit(e_state *s, unsigned l, unsigned h) {\n",
           "static rspq_syncpoint_t g3_key_submit(e_state *s, unsigned l, unsigned h) {\n"
           "    g3_tick_mark sub=g3_tick_begin(G3TK_SUBMIT);\n")
    s=once(s,"    return G3SA_KRET(w7_sp_new());",
           "    g3_tick_end(G3TK_SUBMIT,sub);\n"
           "    return G3SA_KRET(g3_tick_sp_new());")
    s=once(s,"G3SA_B(G3SA_VSUB)\n",
           "G3SA_B(G3SA_VSUB)\n"
           "        g3_tick_mark sub=g3_tick_begin(G3TK_SUBMIT);\n")
    s=once(s,"        rspq_flush(); G3SA_OUT(1) G3SA_E(G3SA_VSUB)",
           "        g3_tick_end(G3TK_SUBMIT,sub); g3_tick_rsp_flush();\n"
           "        G3SA_OUT(1) G3SA_E(G3SA_VSUB)")
    s=once(s,"    rspq_syncpoint_t done=w7_sp_new(); G3SA_B(G3SA_VWAIT)",
           "    rspq_syncpoint_t done=g3_tick_sp_new(); G3SA_B(G3SA_VWAIT)")
    s=once(s,"        G3SA_B(G3SA_KWAIT); if (!G3_ATTN_SP_WAIT(key[h],&wait_ticks)) return false; G3SA_DONE(1)",
           "        G3SA_B(G3SA_KWAIT);\n"
           "        g3_tick_mark kw=g3_tick_begin(G3TK_RSP_WAIT); g3_tick_sp_status(0);\n"
           "        bool key_ok=G3_ATTN_SP_WAIT(key[h],&wait_ticks);\n"
           "        g3_tick_sp_status(1); g3_tick_end(G3TK_RSP_WAIT,kw);\n"
           "        if (!key_ok) return false; G3SA_DONE(1)")
    s=once(s,"    if (!G3_ATTN_SP_WAIT(done,&wait_ticks)) return false; G3SA_DONE(E_NH) G3SA_E(G3SA_VWAIT)",
           "    g3_tick_mark vw=g3_tick_begin(G3TK_RSP_WAIT); g3_tick_sp_status(0);\n"
           "    bool val_ok=G3_ATTN_SP_WAIT(done,&wait_ticks);\n"
           "    g3_tick_sp_status(1); g3_tick_end(G3TK_RSP_WAIT,vw);\n"
           "    if (!val_ok) return false; G3SA_DONE(E_NH) G3SA_E(G3SA_VWAIT)")
    s=once(s,"        float sc[E_CTX], mxs=-3.402823466e+38f;",
           "        g3_tick_mark soft=g3_tick_begin(G3TK_SOFTMAX);\n"
           "        float sc[E_CTX], mxs=-3.402823466e+38f;")
    s=once(s,"        kernel_cache_wb(s->wcodes+h*E_CTX,E_CTX*sizeof(s->wcodes[0]));",
           "        g3_tick_end(G3TK_SOFTMAX,soft);\n"
           "        kernel_cache_wb(s->wcodes+h*E_CTX,E_CTX*sizeof(s->wcodes[0]));")
    s=once(s,"        for (unsigned d=0; d<E_HD; d++) {\n",
           "        g3_tick_mark reduce=g3_tick_begin(G3TK_VREDUCE);\n"
           "        for (unsigned d=0; d<E_HD; d++) {\n")
    s=once(s,"            s->vdots[h*E_HD+d]=(int32_t)sum;\n        }\n",
           "            s->vdots[h*E_HD+d]=(int32_t)sum;\n        }\n"
           "        g3_tick_end(G3TK_VREDUCE,reduce);\n")
    return s.encode()

def patch_ffn(raw: bytes) -> bytes:
    s=raw.decode()
    s=once(s,"    for (unsigned k=0;k<2;k++) {\n        rspq_write(",
           "    g3_tick_mark sub=g3_tick_begin(G3TK_SUBMIT);\n"
           "    for (unsigned k=0;k<2;k++) {\n        rspq_write(")
    s=once(s,"    rspq_syncpoint_t done=w7_sp_new();",
           "    g3_tick_end(G3TK_SUBMIT,sub);\n"
           "    rspq_syncpoint_t done=g3_tick_sp_new();")
    s=once(s,"    if (!G3_FFN_SP_WAIT(done,&ticks)) return false;",
           "    g3_tick_mark wait=g3_tick_begin(G3TK_RSP_WAIT); g3_tick_sp_status(0);\n"
           "    bool ok=G3_FFN_SP_WAIT(done,&ticks);\n"
           "    g3_tick_sp_status(1); g3_tick_end(G3TK_RSP_WAIT,wait);\n"
           "    if (!ok) return false;")
    s=once(s,"        for (unsigned i=0;i<X5V6_MOE_EXPERT;i++) dst[i]=(float)s->q6[i]*f;",
           "        g3_tick_mark q6=g3_tick_begin(G3TK_Q6_FLOAT);\n"
           "        for (unsigned i=0;i<X5V6_MOE_EXPERT;i++) dst[i]=(float)s->q6[i]*f;\n"
           "        g3_tick_end(G3TK_Q6_FLOAT,q6);")
    return s.encode()

def patch_tile(raw: bytes) -> bytes:
    s=raw.decode()
    s=once(s,"    rspq_write(scaled_overlay,2,0);",
           "    g3_tick_mark init_sub=g3_tick_begin(G3TK_SUBMIT);\n"
           "    rspq_write(scaled_overlay,2,0);")
    s=once(s,"    rspq_syncpoint_t init=w7_sp_new();",
           "    g3_tick_end(G3TK_SUBMIT,init_sub);\n"
           "    rspq_syncpoint_t init=g3_tick_sp_new();")
    s=once(s,"    rspq_write(scaled_overlay,1,w7_phys24(m->codes)",
           "    g3_tick_mark submit=g3_tick_begin(G3TK_SUBMIT);\n"
           "    rspq_write(scaled_overlay,1,w7_phys24(m->codes)")
    s=once(s,"    rspq_flush();",
           "    g3_tick_end(G3TK_SUBMIT,submit);\n"
           "    g3_tick_rsp_flush();")
    s=once(s,"    rspq_syncpoint_t done=w7_sp_new();",
           "    rspq_syncpoint_t done=g3_tick_sp_new();")
    return s.encode()


def patch_generated_main(raw: bytes) -> bytes:
    """Final sustained loop is synthesized after the original main.c template.

    Switch telemetry on at the exact timed T75 token boundary, rather than
    including the previous token's route-publish tail in the aggregates.
    """
    s=raw.decode()
    if "exact sustained 128-token window" in s:
        raise ValueError("generated main timing already staged")
    s=once(s,"        uint32_t t0=TICKS_READ();",
           "        g3_tick_on=(pos>=127); /* exact sustained 128-token window */\n"
           "        if (pos>=127) g3pp_token_begin(pos-127);\n"
           "        uint32_t t0=TICKS_READ();")
    return s.encode()
