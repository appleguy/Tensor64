#!/usr/bin/env python3
"""Build dependency-closed native BPE subsets and measure text compression.

A restricted BPE runs only source-ranked merges whose two operands and result
are in the selected vocabulary, with the source pretokenizer and decoder. It
is NOT a teacher-boundary refinement and may segment into fewer tokens.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'g2b_tokenizer'))
from train import CONTROLS, byte_alphabet
from tokenizers import Tokenizer


def build(source, texts, size, stats=None):
    doc = json.loads(Path(source).read_text())
    model = doc['model']
    if model['type'] != 'BPE':
        raise ValueError('requires byte-level BPE')
    # A student must preserve all UTF-8, even when the teacher normalizes.
    doc['normalizer'] = None
    if model.get('continuing_subword_prefix') or model.get('end_of_word_suffix'):
        raise ValueError('unsupported BPE semantics')
    teacher = Tokenizer.from_file(str(source))
    teacher.encode_special_tokens = True
    specials = {x['content'] for x in doc['added_tokens']}
    bases = set(byte_alphabet().values())
    if not bases <= model['vocab'].keys():
        raise ValueError('source lacks all byte bases')
    if bases & specials or set(CONTROLS) & model['vocab'].keys():
        raise ValueError('control collision')
    freq = Counter(t for text in texts for t in teacher.encode(text, add_special_tokens=False).tokens if t not in specials)
    merges = [tuple(m.split(' ', 1) if isinstance(m, str) else m) for m in model['merges']]
    # First source-ranked derivation is deterministic. Multiple source merges can
    # yield the same piece; retain all eligible ones in their original order.
    parents = {}
    for rank, (a, b) in enumerate(merges):
        if a+b in model['vocab'] and a+b not in specials:
            parents.setdefault(a+b, []).append((rank, a, b))
    selected = set(bases)
    capacity = size - len(CONTROLS)
    if capacity < len(bases):
        raise ValueError('vocabulary too small for ABI')
    # Only ASCII learned pieces; byte bases remain available for every UTF-8 byte.
    inv = {v: k for k, v in byte_alphabet().items()}
    def english(t):
        return all(c in inv and (inv[c] in (9, 10, 13) or 32 <= inv[c] <= 126) for c in t)
    def ancestry(token):
        found, active = set(), set()
        def visit(t, before_rank, strict):
            if t in bases:
                return True
            if t in active or not english(t):
                return False
            active.add(t)
            for rank, a, b in parents.get(t, ()):
                if strict and rank >= before_rank:
                    break
                before = found.copy()
                if visit(a, rank, strict) and visit(b, rank, strict):
                    found.add(t)
                    active.remove(t)
                    return True
                found.clear(); found.update(before)
            active.remove(t)
            return False
        if visit(token, len(merges), True):
            return found - selected
        found.clear(); active.clear()
        return found - selected if visit(token, len(merges), False) else None
    ranked = sorted((t for t in model['vocab'] if t not in specials and t not in bases and english(t)),
                    key=lambda t: (-freq[t], model['vocab'][t]))
    direct = set()
    for token in ranked:
        if token in selected:
            continue
        closure = ancestry(token)
        if closure is not None and len(selected) + len(closure) <= capacity:
            selected.update(closure)
            direct.add(token)
        if len(selected) == capacity:
            break
    if stats is not None:
        stats.update(direct_observed=sum(freq[t] > 0 for t in direct),
                     direct_filler=sum(freq[t] == 0 for t in direct),
                     closure=len(selected - bases - direct),
                     observed_pieces=sum(freq[t] > 0 for t in selected - bases),
                     unobserved_pieces=sum(freq[t] == 0 for t in selected - bases))
    if len(selected) != capacity:
        raise ValueError(f'cannot fill target size: {len(selected)+len(CONTROLS)}')
    vocab = {t: i for i, t in enumerate(CONTROLS)}
    for t in sorted(selected, key=lambda t: model['vocab'][t]):
        vocab[t] = len(vocab)
    model['vocab'] = vocab
    model['merges'] = [[a,b] for a,b in merges if a in selected and b in selected and a+b in selected]
    model['unk_token'] = None
    # Retain the source whole-pretoken shortcut where present.
    model['ignore_merges'] = bool(model.get('ignore_merges', False))
    doc['added_tokens'] = [dict(id=i, content=t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True) for i,t in enumerate(CONTROLS)]
    doc['post_processor'] = None
    return doc


def load_texts(path, p1):
    tok = Tokenizer.from_file(str(p1))
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            ids = [i for i in row['labels'] if i >= 0]
            yield tok.decode(ids, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--p1', type=Path, required=True)
    p.add_argument('--size', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    texts = list(load_texts(a.pairs, a.p1))
    doc = build(a.teacher, texts, a.size)
    encoded = json.dumps(doc, ensure_ascii=False)
    tok = Tokenizer.from_str(encoded)
    tok.encode_special_tokens = True
    n = 0
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) != t:
            raise ValueError('roundtrip failed')
        n += len(ids)
    a.out.write_text(encoded)
    print(json.dumps(dict(size=a.size, answers=len(texts), bytes=sum(len(t.encode()) for t in texts), tokens=n,
                          bytes_per_token=sum(len(t.encode()) for t in texts)/n, teacher_sha256=hashlib.sha256(a.teacher.read_bytes()).hexdigest())))

if __name__ == '__main__': main()
