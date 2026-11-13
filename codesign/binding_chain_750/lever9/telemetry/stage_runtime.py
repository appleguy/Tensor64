#!/usr/bin/env python3
"""Experimental source-only producer injection. Not capture-ready or a ROM builder."""
from pathlib import Path
import stage_hooks

HERE = Path(__file__).resolve().parent
HEADERS = ('probe.h', 'producer.h', 'chain_bridge.h', 'wire.h')


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('runtime anchor missing or duplicated: ' + before[:80])
    return source.replace(before, after, 1)


def transform_main(source, split, mode):
    if mode not in ('null', 'stamp') or split not in (False, True):
        raise ValueError('arm or mode')
    if 'static void l9_observe(' in source:
        raise ValueError('runtime already instrumented')
    pre = '''static void l9_observe(unsigned, unsigned, unsigned);
#define W7_CHAIN_TRACE_EDGES 1
#define L9_CHAIN_HOOK(e,k,d) l9_observe((e),(k),(d))
'''
    source = once(source, '#include "x5v6_chain.h"', pre + '#include "x5v6_chain.h"')
    body = '''
#include "chain_bridge.h"
#include "wire.h"
static l9_probe l9_data;
static void l9_observe(unsigned event, unsigned k, unsigned detail) {
    (void)detail;
    /* Existing chain callers hold the IRQ mask or execute inside the PI ISR. */
    uint32_t tick = TICKS_READ();
    uint32_t pi = *(volatile uint32_t *)0xa4600010u;
    uint32_t sp = *(volatile uint32_t *)0xa4040010u;
    uint32_t mi = *(volatile uint32_t *)0xa4300008u;
    (void)l9_chain_event(&l9_data, x5t_in_isr != 0, L9_SPLIT_VALUE,
                         L9_MODE_VALUE, event, k, tick, pi, sp, mi);
}
static void l9_dump_experimental(void) {
    unsigned char bytes[L9_WIRE_RECORD_BYTES];
    /* chain_quiesce has stopped issuance and drained pending PI. */
    debugf("L9PART,experimental=1,main=%u,main_lost=%u,irq=%u,irq_lost=%u\\n",
           (unsigned)l9_data.main.used, (unsigned)l9_data.main.lost,
           (unsigned)l9_data.irq.used, (unsigned)l9_data.irq.lost);
    for (unsigned part = 0; part < 2; ++part) {
        unsigned count = part ? l9_data.irq.used : l9_data.main.used;
        for (unsigned i = 0; i < count; ++i) {
            const l9_record *r = part ? &l9_data.irq.records[i] : &l9_data.main.records[i];
            l9_wire_record(bytes, r);
            debugf("L9RAW,part=%u,i=%u,", part, i);
            for (unsigned j = 0; j < sizeof bytes; ++j) debugf("%02x", bytes[j]);
            debugf("\\n");
        }
    }
}
'''.replace('L9_SPLIT_VALUE', str(int(split))).replace('L9_MODE_VALUE', 'L9_STAMP' if mode == 'stamp' else 'L9_NULL')
    if split:
        body = '\n#define L9_SPLIT_CHAIN 1\n' + body
    source = once(source, '#include "x5v6_trace.h"', '#include "x5v6_trace.h"\n' + body)
    anchor = '    if (!chain_quiesce()) { X5_STEP_FAIL("sustained_finish_quiesce", "rep=%u",rep); goto fail; }'
    return once(source, anchor, anchor + '\n    l9_dump_experimental();')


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
