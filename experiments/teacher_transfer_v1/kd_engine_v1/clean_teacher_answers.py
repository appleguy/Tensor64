#!/usr/bin/env python3
"""Clean Nemotron teacher answers (items.jsonl from nemotron_gen_cache.py) for SFT. Rules (lead 2026-11-15):
 - think tags: drop; tables or code blocks: drop
 - finish 'limit' (384 cap): cut at the last sentence end if >=60% of the text remains, else drop
 - markdown -> plain text: strip ** and __, headers become plain lines, bullets become '- ' lines; has_markdown flag kept
Writes <out>/clean.jsonl (id, prompt, answer, has_markdown, truncated_cut, n_ids) and <out>/clean_counts.json. KD cache rows stay in items.jsonl (join by id; token ids of cut answers = first n_ids).
  clean_teacher_answers.py ITEMS.jsonl OUTDIR
"""
import json, re, sys
from collections import Counter
from pathlib import Path

HDR = re.compile(r'^\s{0,3}#{1,6}\s+', re.M)
BUL = re.compile(r'^\s*[\*\u2022]\s+', re.M)
NUM = re.compile(r'^\s*\d+[.)]\s+', re.M)
TABLE = re.compile(r'^\s*\|.*\|\s*$', re.M)
SENT = re.compile(r'[.!?][\"\')\]]?(?=\s|$)')


def plain(t):
    t = HDR.sub('', t)
    t = BUL.sub('- ', t)
    t = re.sub(r'\*\*(.+?)\*\*', r'\1', t, flags=re.S)
    t = re.sub(r'__(.+?)__', r'\1', t, flags=re.S)
    t = re.sub(r'(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])', r'\1', t)
    t = re.sub(r'`([^`\n]+)`', r'\1', t)
    return re.sub(r'\n{3,}', '\n\n', t).strip()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    c = Counter()
    with (out / 'clean.jsonl').open('w', encoding='utf-8') as f:
        for l in src.read_text(encoding='utf-8').splitlines():
            try:
                r = json.loads(l)
            except ValueError:
                c['bad_line'] += 1; continue
            c['in'] += 1
            a = r['answer']
            if '<think>' in a or '</think>' in a:
                c['drop_think'] += 1; continue
            if '```' in a or TABLE.search(a):
                c['drop_table_or_code'] += 1; continue
            cut = False
            if r['finish'] == 'limit':
                m = list(SENT.finditer(a))
                if not m or m[-1].end() < 0.6 * len(a):
                    c['drop_truncated'] += 1; continue
                a = a[:m[-1].end()]; cut = True; c['cut_truncated'] += 1
            md = bool(HDR.search(a) or BUL.search(a) or NUM.search(a) or '**' in a or '__' in a)
            a = plain(a)
            if not a:
                c['drop_empty'] += 1; continue
            md and c.update(['has_markdown'])
            c['out'] += 1
            f.write(json.dumps({'id': r['id'], 'prompt': r['prompt'], 'answer': a, 'has_markdown': md, 'truncated_cut': cut, 'n_ids': r['n']}, ensure_ascii=False) + '\n')
    (out / 'clean_counts.json').write_text(json.dumps(dict(c), indent=1))
    print(dict(c))


if __name__ == '__main__':
    main()
