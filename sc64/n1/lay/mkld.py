#!/usr/bin/env python3
"""mkld.py BASE.ld OUT.ld [t=CODE_ORDER] [b=DATA_ORDER]: linker script with the .text and/or .bss input sections in the given order.
Order files come from order.c: address, size, file|section, accesses. Anything not listed follows at the end, so the link stays complete."""
import sys
base, out, *o = sys.argv[1:]; s = open(base).read()
# t=FILE:END pins the end of the code, so that what follows keeps its address
for k, f in (x.split('=', 1) for x in o):
    f, _, end = f.partition(':'); rows = [l.split() for l in open(f)]; b0 = 0x400 if k == 't' else int(rows[0][0], 16); g = []
    for a, n, name, *_ in rows:
        fn, sec = name.split('|'); a = int(a, 16) - b0
        if fn == 'crt': g.append(f'        . = 0x{a:x}; *(.init) *(.fini)'); continue
        g.append(f"        . = 0x{a:x}; *{fn.replace('(', ':').replace(')', '')}({sec})")
    i = '        *(.boot)' if k == 't' else '        *(.bss)'; j = '        . = ALIGN(16);\n        __text_end' if k == 't' else '        . = ALIGN(8);\n         __bss_end'
    rest = '        *(.text) *(.text.*) KEEP(*(keep.text.*)) *(.gnu.linkonce.t.*)\n' if k == 't' else '        *(.bss) *(.bss*) *(.gnu.linkonce.b.*) *(COMMON)\n'
    p, q = s.index(i), s.index(j); s = s[:p] + '\n'.join(g) + '\n' + rest + (f'        . = 0x{int(end, 16) - b0:x};\n' if end else '') + s[q:]
open(out, 'w').write(s)
