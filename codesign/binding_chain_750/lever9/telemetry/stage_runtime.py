#!/usr/bin/env python3
"""Experimental source-only producer injection. Not capture-ready or a ROM builder."""
from pathlib import Path
import re
import stage_hooks

HERE = Path(__file__).resolve().parent
HEADERS = ('probe.h', 'producer.h', 'chain_bridge.h', 'wire.h')


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('runtime anchor missing or duplicated: ' + before[:80])
    return source.replace(before, after, 1)


def transform_main(source, split, mode, build_id='0' * 64, heartbeat=False):
    if not re.fullmatch(r'[0-9a-f]{64}', build_id):
        raise ValueError('build identity')
    if mode not in ('null', 'stamp') or split not in (False, True):
        raise ValueError('arm or mode')
    if 'static void l9_observe(' in source:
        raise ValueError('runtime already instrumented')
    pre = '''static void l9_observe(unsigned, unsigned, unsigned);
static void l9_retire(unsigned, unsigned);
#define W7_RING_OBSERVE(e,k) l9_retire((e),(unsigned)(k))
#define W7_CHAIN_TRACE_EDGES 1
#define L9_CHAIN_HOOK(e,k,d) l9_observe((e),(k),(d))
'''
    source = once(source, '#include "x5v6_chain.h"', pre + '#include "x5v6_chain.h"')
    body = '''
#include "chain_bridge.h"
#include "wire.h"
static l9_probe l9_data;
/* 1898*24+16 byte probe plus 128*8 byte anchors = 46592 bytes. */
static uint64_t l9_anchors[128];
typedef char l9_total_size_check[(sizeof(l9_data)+sizeof(l9_anchors)==46592) ? 1 : -1];
static void l9_token_anchor(unsigned pos) {
    if (pos >= 127u && pos < 255u) {
        uint64_t tick = get_ticks();
        l9_anchors[pos - 127u] = L9_MODE_VALUE == L9_STAMP ? tick : 0;
    }
}
static void l9_irq_boundary(unsigned k, unsigned event) {
    unsigned pos = k / 10u;
    if (pos < 127u || pos >= 255u || !l9_selected(pos - 127u)) return;
    uint64_t tick = get_ticks();
    uint32_t pi = *(volatile uint32_t *)0xa4600010u;
    uint32_t sp = *(volatile uint32_t *)0xa4040010u;
    uint32_t mi = *(volatile uint32_t *)0xa4300008u;
    (void)l9_emit(&l9_data, 1, L9_SPLIT_VALUE, L9_MODE_VALUE, pos - 127u,
                  l9_key(0, 0, event), tick, pi, sp, mi);
}
static void l9_observe(unsigned event, unsigned k, unsigned detail) {
    (void)detail;
    if (k / 10u < 127u || k / 10u >= 255u || !l9_selected(k / 10u - 127u)) return;
    /* Existing chain callers hold the IRQ mask or execute inside the PI ISR. */
    uint64_t tick = get_ticks();
    uint32_t pi = *(volatile uint32_t *)0xa4600010u;
    uint32_t sp = *(volatile uint32_t *)0xa4040010u;
    uint32_t mi = *(volatile uint32_t *)0xa4300008u;
    (void)l9_chain_event(&l9_data, x5t_in_isr != 0, L9_SPLIT_VALUE,
                         L9_MODE_VALUE, event, k, tick, pi, sp, mi);
}
static void l9_mark(unsigned k, unsigned phase, unsigned event) {
    if (k < 1270u || k >= 2550u || !l9_selected(k / 10u - 127u)) return;
    uint64_t tick = get_ticks();
    uint32_t pi = *(volatile uint32_t *)0xa4600010u;
    uint32_t sp = *(volatile uint32_t *)0xa4040010u;
    uint32_t mi = *(volatile uint32_t *)0xa4300008u;
    (void)l9_emit(&l9_data, x5t_in_isr != 0, L9_SPLIT_VALUE, L9_MODE_VALUE,
                  k / 10u - 127u, l9_key(k % 10u, phase, event), tick, pi, sp, mi);
}
static void l9_retire(unsigned event, unsigned k) {
    unsigned phase;
    switch (event) {
    case W7_RING_SHARED_RETIRED: phase = L9_SPLIT_VALUE ? L9_T : L9_SHARED; break;
    case W7_RING_RETIRED: phase = L9_EXPERT; break;
L9_Q_CASE
    default: return;
    }
    l9_mark(k, phase, L9_FINAL_READER);
}
static void l9_dump_experimental(void) {
    unsigned char bytes[L9_WIRE_RECORD_BYTES];
    /* chain_quiesce has stopped issuance and drained pending PI. */
    debugf("L9IDENT,id=L9_BUILD_ID,arm=L9_ARM,mode=L9_MODE_NAME\\n");
    debugf("L9PART,experimental=1,clock=epoch,main=%u,main_lost=%u,irq=%u,irq_lost=%u\\n",
           (unsigned)l9_data.main.used, (unsigned)l9_data.main.lost,
           (unsigned)l9_data.irq.used, (unsigned)l9_data.irq.lost);
    for (unsigned i = 0; i < 128; ++i)
        debugf("L9ANCH,i=%u,hi=%08x,lo=%08x\\n", i,
               (unsigned)(l9_anchors[i] >> 32), (unsigned)l9_anchors[i]);
    for (unsigned part = 0; part < 2; ++part) {
        unsigned count = part ? l9_data.irq.used : l9_data.main.used;
        for (unsigned i = 0; i < count; ++i) {
            const l9_compact_record *r = part ? &l9_data.irq.records[i] : &l9_data.main.records[i];
            l9_record expanded;
            l9_expand(r, i, &expanded);
            l9_wire_record(bytes, &expanded);
            debugf("L9RAW,part=%u,i=%u,", part, i);
            for (unsigned j = 0; j < sizeof bytes; ++j) debugf("%02x", bytes[j]);
            debugf("\\n");
        }
    }
}
'''.replace('L9_SPLIT_VALUE', str(int(split))).replace('L9_MODE_VALUE', 'L9_STAMP' if mode == 'stamp' else 'L9_NULL').replace('L9_Q_CASE', '    case W7_RING_QKV_RETIRED: phase = L9_Q; break;' if split else '').replace('L9_BUILD_ID', build_id).replace('L9_ARM', 'B' if split else 'A').replace('L9_MODE_NAME', mode)
    if split:
        body = '\n#define L9_SPLIT_CHAIN 1\n' + body
    source = once(source, '#include "x5v6_trace.h"', '#include "x5v6_trace.h"\n' + body)
    # Each of these call sites runs under the existing chain interrupt mask.
    # Preserve the old generation before ring_pass_start/token_end clears it.
    for call, phase in [('ring_retire_shared(&chain.ring);', 'L9_T' if split else 'L9_SHARED'),
                        ('ring_pass_start(&chain.ring, step, group, loop, layer);', 'L9_EXPERT'),
                        ('ring_token_end(&chain.ring);', 'L9_EXPERT')] + (
                        [('ring_retire_qkv(&chain.ring);', 'L9_Q')] if split else []):
        replacement = ('uint32_t l9_old = (uint32_t)chain.ring.prev_load;\n'
                       '    bool l9_old_last = chain.ring.prev_valid && chain.ring.prev_last;\n'
                       '    ' + call + '\n'
                       '    if (l9_old_last) l9_mark(l9_old, ' + phase + ', L9_POLL);')
        source = once(source, call, replacement)
    source = once(source, '    for (unsigned pos=0; pos<255; ++pos) {',
                  '    for (unsigned pos=0; pos<255; ++pos) {\n        l9_token_anchor(pos);')
    source = once(source, '    x5t_on = 0; x5t_in_isr = 0; x5t_reset(); e_stage_hook = NULL;',
                  '    memset(&l9_data, 0, sizeof(l9_data)); memset(l9_anchors, 0, sizeof(l9_anchors));\n'
                  '    x5t_on = 0; x5t_in_isr = 0; x5t_reset(); e_stage_hook = NULL;')
    source = once(source,
                  '    x5t_in_isr = 1; x5t(EV_ISR_ENTER, 0);\n    w7_chain_isr(&chain, &chain_hw);\n    x5t(EV_ISR_EXIT, 0); x5t_in_isr = 0;',
                  '    x5t_in_isr = 1; x5t(EV_ISR_ENTER, 0);\n'
                  '    unsigned l9_had_pending = chain.pending; unsigned l9_pending_k = chain.pending_k;\n'
                  '    if (l9_had_pending) l9_irq_boundary(l9_pending_k, L9_IRQ);\n'
                  '    w7_chain_isr(&chain, &chain_hw);\n'
                  '    if (l9_had_pending) l9_irq_boundary(l9_pending_k, L9_IRQ_EXIT);\n'
                  '    x5t(EV_ISR_EXIT, 0); x5t_in_isr = 0;')
    anchor = '    if (!chain_quiesce()) { X5_STEP_FAIL("sustained_finish_quiesce", "rep=%u",rep); goto fail; }'
    source = once(source, anchor, anchor + '\n    l9_dump_experimental();')
    return add_heartbeat(source, mode) if heartbeat else source


def inject(directory, split, mode):
    """Inject only into an already-private staged copy, never the retained source."""
    directory = Path(directory)
    main, chain = directory / 'main.c', directory / 'x5v6_chain.h'
    new_main = transform_main(main.read_text(), split, mode)
    new_chain = stage_hooks.transform(chain.read_text())
    for name in HEADERS:
        if (directory / name).exists():
            raise ValueError('refusing to replace staged header: ' + name)
    for name in HEADERS:
        (directory / name).write_bytes((HERE / name).read_bytes())
    main.write_text(new_main)
    chain.write_text(new_chain)


# Optional staged-only, one main-context writer. Sampling is raw Count, not
# libdragon's shared highword. All state survives run_case/rep resets.
HEARTBEAT = r"""
static struct {
    uint64_t sum;
    uint32_t first, last, count, tokens, cases, bad;
} l9_hb;
static volatile uint32_t l9_hb_stamp = L9_HB_MODE;
static void l9_hb_sample(unsigned token) {
    uint32_t now = TICKS_READ();
    if (l9_hb.count == UINT32_MAX) { l9_hb.bad |= 1u; return; }
    if (!l9_hb.count) l9_hb.first = now;
    else {
        uint32_t delta = now - l9_hb.last;
        if (UINT64_MAX - l9_hb.sum < delta) l9_hb.bad |= 2u;
        else l9_hb.sum += delta;
    }
    l9_hb.last = now;
    ++l9_hb.count;
    if (token) {
        if (l9_hb.tokens == UINT32_MAX) l9_hb.bad |= 4u;
        else ++l9_hb.tokens;
    }
}
static void l9_hb_case_end(unsigned ok) {
    l9_hb_sample(0);
    if (l9_hb.cases == UINT32_MAX) l9_hb.bad |= 8u;
    else ++l9_hb.cases;
    if (!ok) l9_hb.bad |= 16u;
}
static void l9_hb_dump(void) {
    uint64_t cases = (uint64_t)T64_X5V6_REPS * N_CASES;
    uint32_t mask = 0u - (l9_hb_stamp != 0u);
    if (cases == 0 || cases > UINT32_MAX ||
        (uint64_t)l9_hb.cases != cases ||
        (uint64_t)l9_hb.tokens != cases * 255u ||
        (uint64_t)l9_hb.count != 4u + cases * 257u ||
        chain.pending || chain.in_flight || !chain.stopped) l9_hb.bad |= 32u;
    debugf("L9HB,version=1,id=L9_BUILD_ID,arm=L9_ARM,mode=L9_MODE_NAME,first=%08x,last=%08x,sum_hi=%08x,sum_lo=%08x,count=%u,tokens=%u,cases=%u,bad=%u\n",
           (unsigned)(l9_hb.first & mask), (unsigned)(l9_hb.last & mask),
           (unsigned)((l9_hb.sum >> 32) & mask), (unsigned)(l9_hb.sum & mask),
           (unsigned)l9_hb.count, (unsigned)l9_hb.tokens,
           (unsigned)l9_hb.cases, (unsigned)l9_hb.bad);
}
"""


def add_heartbeat(source, mode):
    # Require each exact anchor once; incompatible source fails before writing.
    body = HEARTBEAT.replace('L9_HB_MODE', '1u' if mode == 'stamp' else '0u')
    # l9_build_* metadata is replaced in transform_main's body, so derive it
    # from the already-injected L9IDENT format string without accepting input.
    match = re.search(r'L9IDENT,id=([0-9a-f]{64}),arm=([AB]),mode=(null|stamp)', source)
    if not match or match.group(3) != mode:
        raise ValueError('heartbeat identity')
    body = body.replace('L9_BUILD_ID', match.group(1)).replace('L9_ARM', match.group(2)).replace('L9_MODE_NAME', mode)
    source = once(source, 'typedef enum { CASE_OK = 0, CASE_FAIL = 1, CASE_STUB_FAILED = 2 } case_result;',
                  body + '\n' + 'typedef enum { CASE_OK = 0, CASE_FAIL = 1, CASE_STUB_FAILED = 2 } case_result;')
    source = once(source, '    t64_crash_recovery_install();',
                  '    t64_crash_recovery_install();\n    l9_hb_sample(0);')
    source = once(source, '    wait_ms(5000); sample_heap();',
                  '    l9_hb_sample(0);\n    wait_ms(5000); sample_heap();\n    l9_hb_sample(0);')
    source = once(source, '    for (unsigned pos=0; pos<255; ++pos) {\n        l9_token_anchor(pos);',
                  '    for (unsigned pos=0; pos<255; ++pos) {\n        l9_hb_sample(1);\n        l9_token_anchor(pos);')
    source = once(source, '        case_result r = run_case(cfg, rep, ids, prompt_len);',
                  '        l9_hb_sample(0);\n        case_result r = run_case(cfg, rep, ids, prompt_len);\n        l9_hb_case_end(r == CASE_OK);')
    source = once(source, '    w7_log("T64BENCH,X5V6_DONE,1\\n");',
                  '    l9_hb_sample(0);\n    l9_hb_dump();\n    w7_log("T64BENCH,X5V6_DONE,1\\n");')
    return source
