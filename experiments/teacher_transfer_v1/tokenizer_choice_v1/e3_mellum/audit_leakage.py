"""Offline, exhaustive exact/64-source-token overlap audit; never run on active trainers.

This deliberately over-clusters on any common 64-token shingle. It is not a
semantic/paraphrase or MinHash audit; a clean result alone is not a release gate.
Outputs contain hashes, not corpus text. Supply complete SFT/template exports.
"""
import argparse
import hashlib
import json
import sqlite3
import struct
import unicodedata
from pathlib import Path


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def shingles(ids):
    if any(not isinstance(x, int) or not 0 <= x < 2**32 for x in ids):
        raise ValueError('invalid source token ID')
    for start in range(len(ids) - 63):
        yield hashlib.sha256(struct.pack('<64I', *ids[start:start+64])).digest()


class Auditor:
    def __init__(self, connection, encode, protected):
        self.db, self.encode = connection, encode
        self.db.execute('CREATE TABLE owners (kind TEXT, key BLOB, owner INTEGER, PRIMARY KEY(kind,key)) WITHOUT ROWID')
        self.docs, self.parent = [], []
        self.protected = [(label, normalize(text)) for label, text in protected]
        if any(not text for _, text in self.protected):
            raise ValueError('empty protected fragment')
        self.matches = []

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[b] = a

    def add(self, label, text):
        if not isinstance(text, str) or not text:
            raise ValueError('empty or invalid document')
        i = len(self.docs)
        self.docs.append((label, digest(text.encode('utf8'))))
        self.parent.append(i)
        norm = normalize(text)
        if not norm:
            raise ValueError('empty normalized document')
        for name, fragment in self.protected:
            if fragment in norm:
                self.matches.append({'source': label, 'sha256': self.docs[i][1], 'protected': name})
        keys = [('normalized', hashlib.sha256(norm.encode('utf8')).digest())]
        keys.extend(('shingle64', h) for h in shingles(self.encode(text)))
        for kind, key in keys:
            self.db.execute('INSERT OR IGNORE INTO owners VALUES (?, ?, ?)', (kind, key, i))
            owner = self.db.execute('SELECT owner FROM owners WHERE kind=? AND key=?', (kind, key)).fetchone()[0]
            self.union(i, owner)

    def report(self):
        groups = {}
        for i, (label, sha) in enumerate(self.docs):
            groups.setdefault(self.root(i), []).append({'source': label, 'sha256': sha})
        return {'documents': len(self.docs), 'duplicate_clusters': [v for v in groups.values() if len(v) > 1],
                'protected_fragment_matches': self.matches,
                'limitations': ['exact normalized text and exact contiguous 64-source-token overlap only',
                                'semantic paraphrases and unseen templates are not excluded']}


def rows(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--spec-sha256', required=True)
    for flag in ('spec', 'panel', 'answers', 'sft', 'templates', 'db', 'out'):
        ap.add_argument('--'+flag, type=Path, required=True)
    a = ap.parse_args()
    if a.db.exists() or a.out.exists():
        raise ValueError('refusing to overwrite audit artifacts')
    if digest(a.spec.read_bytes()) != a.spec_sha256:
        raise ValueError('spec SHA mismatch')
    spec = json.loads(a.spec.read_text(encoding='utf8'))
    if digest(a.panel.read_bytes()) != spec['files']['panel']['sha256']:
        raise ValueError('panel SHA mismatch')
    if digest(a.answers.read_bytes()) != '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1':
        raise ValueError('answer panel SHA mismatch')
    for name in ('source_tokenizer', 'fineweb', 'tinystories', 'instruct'):
        entry = spec['files'][name]
        h = hashlib.sha256()
        with open(entry['path'], 'rb') as stream:
            for block in iter(lambda: stream.read(4 << 20), b''):
                h.update(block)
        if h.hexdigest() != entry['sha256']:
            raise ValueError(f'{name} SHA mismatch')
    answers = list(rows(a.answers))
    if len(answers) != 391:
        raise ValueError('answer panel must contain 391 rows')
    protected = []
    for i, row in enumerate(answers):
        for field, text in (('prompt', row['prompt']), ('answer', row['answer']),
                            ('pair', row['prompt'] + '\n' + row['answer'])):
            protected.append((f'answer:{i}:{field}', text))
    templates = list(rows(a.templates))
    if not templates:
        raise ValueError('template export must not be empty')
    protected.extend((f'template:{i}', row['text']) for i, row in enumerate(templates))
    from tokenizers import Tokenizer
    from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import FAMILIES, documents
    source = Tokenizer.from_file(spec['files']['source_tokenizer']['path'])
    encode = lambda text: source.encode(text, add_special_tokens=False).ids
    with sqlite3.connect(a.db) as db:
        checker = Auditor(db, encode, protected)
        for row in rows(a.panel):
            if digest(row['text'].encode('utf8')) != row['sha256']:
                raise ValueError('held-out panel digest mismatch')
            checker.add('panel:' + row['family'], row['text'])
        for family in FAMILIES:
            for text in documents(Path(spec['files'][family]['path']), source):
                checker.add('train:' + family, text)
            db.commit()
        sft_count = 0
        for row in rows(a.sft):
            sft_count += 1
            messages = row['messages']
            checker.add('sft', '\n'.join(message['content'] for message in messages))
        if not sft_count:
            raise ValueError('SFT export must not be empty')
        db.commit()
        result = checker.report()
    a.out.write_text(json.dumps(result, sort_keys=True, indent=2), encoding='utf8')
    print(f"documents={result['documents']} clusters={len(result['duplicate_clusters'])} protected_matches={len(result['protected_fragment_matches'])}")


if __name__ == '__main__':
    main()
