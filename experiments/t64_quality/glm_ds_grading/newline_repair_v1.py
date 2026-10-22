# Newline-only repair: re-inserts '\n' at splice points; never adds/removes any other character.
# Invariant checked at the end: repaired.replace('\n','') == original.replace('\n','').
import re, sys, json
src, dst, log = sys.argv[1], sys.argv[2], sys.argv[3]
orig = open(src).read()
lines = orig.split('\n')
STMT = re.compile(r'(def |class |for |while |if |elif |else:|return\b|try:|except\b|with |import |from |print\(|case\(|[A-Za-z_][A-Za-z0-9_\.\[\]\'"]*\s*(=|\+=|-=|\*=|/=|\()|@)')
def errline(ls):
    try: compile('\n'.join(ls), 'm', 'exec'); return None
    except SyntaxError as e: return e.lineno
used = set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', orig))
splits = []
for _ in range(200):
    ln = errline(lines)
    if ln is None: break
    best = None
    for cand in range(max(1, ln - 4), min(len(lines), ln + 1) + 1):
        t = lines[cand - 1]
        for p in range(1, len(t)):
            rest = t[p:]
            # split points: start of a whitespace run (rest keeps it as indentation), or inside a comment at an identifier start
            ws_start = t[p] == ' ' and t[p - 1] != ' '
            in_comment = '#' in t[:p] and t[p - 1] != ' ' and re.match(r'[A-Za-z_]', t[p])
            if not (ws_start or in_comment): continue
            if not STMT.match(rest.lstrip()): continue
            if in_comment:
                m = re.match(r'([A-Za-z_][A-Za-z0-9_]*)', rest)
                if not m or sum(1 for _ in re.finditer(r'\b%s\b' % re.escape(m.group(1)), orig)) < 2: continue
            trial = lines[:cand - 1] + [t[:p], rest] + lines[cand:]
            e2 = errline(trial)
            score = 10**9 if e2 is None else e2
            if score > ln and (best is None or score > best[0] or (score == best[0] and in_comment is False)):
                best = (score, cand, p, trial)
    if best is None:
        print('STUCK at line', ln, repr(lines[ln - 1][:120])); break
    _, cand, p, trial = best
    splits.append({'line': cand, 'col': p, 'left_tail': lines[cand - 1][max(0, p - 30):p], 'right_head': lines[cand - 1][p:p + 40]})
    lines = trial
out = '\n'.join(lines)
assert out.replace('\n', '') == orig.replace('\n', ''), 'invariant broken'
open(dst, 'w').write(out)
json.dump(splits, open(log, 'w'), indent=1)
print('splits', len(splits), 'compiles', errline(lines) is None, 'invariant OK')
