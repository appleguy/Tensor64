import re, sys, json
src, out_dir, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
t = open(src, encoding='utf-8', errors='replace').read()
le = t.find('\n', a)
code = t[le+1:b]
open(out_dir + '/rdram_contention_sim.py', 'w').write(code)
tail = t[t.find('\n', b) + 1:]
open(out_dir + '/answer_tail.md', 'w').write(tail)
j = [l.strip() for l in tail.splitlines() if l.strip().startswith('{') and l.strip().endswith('}')]
print('code lines', code.count('\n'), 'tail words', len(tail.split()))
print('JSON:', j[-1] if j else None)
print('imports:', [l.strip() for l in code.splitlines() if re.match(r'\s*(import|from)\s', l)])
for pat in ('os.', 'subprocess', 'socket', 'open(', 'eval(', 'exec(', '__import__', 'shutil', 'sys.'):
    print(f'  {pat!r}: {code.count(pat)}')
try:
    compile(code, 'rdram_contention_sim.py', 'exec'); print('compile OK')
except SyntaxError as e:
    print('SyntaxError line', e.lineno, e.msg)
