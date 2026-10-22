# Prints structure only (no model text): fence blocks, def names, markers.
import re, sys, hashlib
for path in sys.argv[1:]:
    b = open(path, 'rb').read(); t = b.decode('utf-8', 'replace')
    print('==', path.split('full-batch-bench-20261019/')[-1], len(b), 'B sha256', hashlib.sha256(b).hexdigest()[:16])
    for m in ('<think>', '</think>', '[stats]', '```'):
        print('  marker', repr(m), 'count', t.count(m), 'last_at', t.rfind(m))
    blocks = [(m.start(), m.end(), m.group(1), m.group(2)) for m in re.finditer(r'```([a-zA-Z0-9_]*)\n(.*?)```', t, re.S)]
    for s, e, lang, body in blocks:
        defs = re.findall(r'^\s*def (\w+)\(', body, re.M)
        print(f'  block @{s}-{e} lang={lang or "-"} lines={body.count(chr(10))} defs={len(defs)} key={[d for d in defs if d in ("calibrate","predict","graphics_interleave","main")]}')
    j = [l for l in t.splitlines() if l.strip().startswith('{') and 'cheapest_load' in l]
    print('  json_lines', len(j), 'tail_after_last_fence_chars', len(t) - (blocks[-1][1] if blocks else 0))
