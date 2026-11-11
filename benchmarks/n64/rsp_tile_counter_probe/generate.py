#!/usr/bin/env python3
"""Production GEMV body with controlled SP input DMA placement."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('stopwatch', HERE.parent / 'rsp_stopwatch_probe/generate.py')
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)
macro, bodies = sw.variants()
for name in ('control', 'overlap', 'blocking', 'counter'):
    header = sw.HEADER.format(macro=macro)
    start = '''    lw s1, 0x180(zero)
    lw s2, 0x184(zero)
    lw s6, 0x190(zero)
    lw s7, 0x194(zero)
.Louter:
'''
    if name != 'control':
        start += '''    jal DMAWaitIdle
    nop
    move s0, s2
    li s4, 0xc00
    move t0, s6
    move t1, s7
    jal DMAInAsync
    nop
'''
        if name in ('blocking', 'counter'):
            start += '    jal DMAWaitIdle\n    nop\n'
    if name == 'counter':
        start += '    li t4, 0xf00\n    sw s1, 36(t4)\n'
    header = header.replace('    lw s0, 0x180(zero)\n.Louter:\n', start)
    old = '    addiu s0, -1\n    bnez s0, .Louter\n    nop\n    break\n    nop\n'
    tail = '    addiu s1, -1\n    bnez s1, .Louter\n    nop\n'
    if name != 'control':
        tail += '    jal DMAWaitIdle\n    nop\n'
    tail += '    break\n    nop\n#include <rsp_dma.inc>\n'
    assert old in sw.FOOTER
    (HERE / f'rsp_strided_{name}.S').write_text(header + bodies['baseline_batch'] + sw.FOOTER.replace(old, tail))
