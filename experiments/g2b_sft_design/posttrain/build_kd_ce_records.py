#!/usr/bin/env python3
"""kd_lfm3_d1 shards -> sft_open.py records.jsonl for the KD-off student-token CE control (t-train.10.6 step 1).

Teacher ids[1:] are decoded with the LFM3 (lfm-base-historical) tokenizer back to text, then the D640 student tokenizer
re-tokenizes it inside sft_open.py (--d640 packs documents into 512 windows). One record per doc: an empty user turn and
the text as the assistant turn. Docs at the 2047/2048 scoring cap are marked completion_finished=false (no invented EOS).
usage: build_kd_ce_records.py OUT.jsonl SHARD [SHARD ...] [--max-docs N] [--per-shard N]
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from kd_bin import read_bin
from tokenizers import Tokenizer

TEACHER_TOK = os.environ.get('KD_TEACHER_TOK', '/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/lfm-base-historical/tokenizer.json')
CAP = 2047


def docs(path, limit):
    p = Path(path)
    if p.suffix == '.bin':
        for i, (ids, _, _) in read_bin(p).items():
            yield i, ids.tolist()
            limit -= 1
            if limit <= 0:
                return
    else:
        with open(p, encoding='utf8') as f:
            for l in f:
                r = json.loads(l)
                yield r['id'], r['ids']
                limit -= 1
                if limit <= 0:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('shards', nargs='+')
    ap.add_argument('--max-docs', type=int, default=0)
    ap.add_argument('--per-shard', type=int, default=10**9)
    a = ap.parse_args()
    tok = Tokenizer.from_file(TEACHER_TOK)
    n = toks = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', encoding='utf8') as f:
        for s in a.shards:
            for i, ids in docs(s, a.per_shard):
                text = tok.decode(ids)
                if not text.strip():
                    continue
                f.write(json.dumps({'record_id': i, 'turns': [['user', ''], ['assistant', text]],
                                    'completion_finished': len(ids) < CAP}, ensure_ascii=False) + '\n')
                n += 1; toks += len(ids)
                if a.max_docs and n >= a.max_docs:
                    print(json.dumps({'docs': n, 'teacher_tokens': toks})); return
    print(json.dumps({'docs': n, 'teacher_tokens': toks}))


if __name__ == '__main__':
    main()
