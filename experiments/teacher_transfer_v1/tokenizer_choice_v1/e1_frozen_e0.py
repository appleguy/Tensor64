#!/usr/bin/env python3
"""E1 re-measure on the frozen E0 dev split: bytes/token, vocab use, N_T/N_S and teacher-cut for P16, I12 and the TC tokenizers.

usage: e1_frozen_e0.py E0_PANEL.jsonl TC_DIR OUT.json
Reads only split == 'dev' rows (lockbox stays unread). Texts are the ASCII-normalised E0 prompts' stems and references.
"""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

import e2a_align as E
from build_tc_tokenizers import CONTROLS, TEACHERS, load_teacher, norm, sha

panel, tc_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = [json.loads(l) for l in panel.open(encoding='utf-8')]
dev = [r for r in rows if r['split'] == 'dev']
refs = [t for t in (norm(r['reference']) for r in dev) if t]
texts = [t for t in (norm(x) for r in dev for x in (r['prompt'], r['reference'])) if t]
cands = {'P16': E.STUDENTS['p1-16K'], 'I12': E.STUDENTS['bpe-12K']}
cands.update({f'{t}-TC{n}': tc_dir / f'{t}-TC{n}' / 'tokenizer.json' for t in TEACHERS for n in (4096, 8192, 16384)})
teachers = {name: load_teacher(name) for name in TEACHERS}
res = {'e0_panel_sha256': sha(panel), 'dev_items': len(dev), 'dev_ref_bytes': sum(len(t.encode()) for t in refs), 'rows': {}}
for label, path in cands.items():
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    ids = [tok.encode(t, add_special_tokens=False).ids for t in refs]
    used = {i for x in ids for i in x}
    row = dict(vocab=tok.get_vocab_size(), tokenizer_sha256=sha(path),
               bytes_per_tok=round(res['dev_ref_bytes'] / sum(map(len, ids)), 4),
               vocab_use=round(len(used) / (tok.get_vocab_size() - len(CONTROLS)), 4), vs_teacher={})
    for name, teacher in teachers.items():
        al = E.audit(teacher, tok, texts)
        row['vs_teacher'][name] = dict(nt_ns=al['NT_over_NS'], spans_per_stok=al['spans_per_student_token'],
                                       teacher_student_p95=f"{al['span_teacher_tok_p50_p95_p99'][1]}/{al['span_student_tok_p50_p95_p99'][1]}",
                                       classes=al['classes'])
    res['rows'][label] = row
    print(label, row['vocab'], row['bytes_per_tok'], {k: v['nt_ns'] for k, v in row['vs_teacher'].items()}, flush=True)
out.write_text(json.dumps(res, indent=2) + '\n')
