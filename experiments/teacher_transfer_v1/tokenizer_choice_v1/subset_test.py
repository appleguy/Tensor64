"""Fraction of each student's vocab present verbatim in each teacher's vocab (ByteLevel-mapped strings), and merge-rule subset test.
Usage: subset_test.py out.json. Exact-likelihood scoring (arXiv 2512.14954) needs student vocab subset of teacher vocab."""
import json, sys
import e2a_align as E
def vocab(p):
    j = json.load(open(p)); m = j['model']
    return set(m['vocab']), set(' '.join(x) if isinstance(x, list) else x for x in m.get('merges', []))
res = {}
S = {n: vocab(p) for n, p in E.STUDENTS.items()}
for tn, tp in E.TEACHERS.items():
    if tp.suffix == '.model': res[tn] = 'sentencepiece: not tested'; continue
    tv, tm = vocab(tp); res[tn] = {}
    for sn, (sv, sm) in S.items():
        res[tn][sn] = {'vocab_in_teacher': round(len(sv & tv) / len(sv), 4), 'merges_in_teacher': round(len(sm & tm) / max(1, len(sm)), 4)}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
