#!/usr/bin/env python3
"""t-train.18: scan the pretrain document streams for protected eval text (streaming, no DB).

audit_leakage.py clusters every 64-token shingle of every document in sqlite, which is far too slow
for the ~700 MB streams. Eval items are short, so this tool instead hashes the protected side only:
each protected string contributes its normalised full text and every 8-word window; each corpus
document is normalised once and tested for (a) any protected full-text substring hit via 8-gram
membership then confirmed by substring, (b) the 8-gram membership itself. Output has item ids,
family and document sha256 only; no corpus or eval text.

  scan_protected.py --tokenizer TOK --family name=path ... --protected name=path:field[,field] ... --out OUT
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

N = 8


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t.lower()).split())


def h(s):
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


def windows(words, n=N):
    for i in range(len(words) - n + 1):
        yield " ".join(words[i:i + n])


def build_protected(specs):
    index, full = {}, []  # 8-gram hash -> set of item keys; (key, normalised text) for short items
    for spec in specs:
        name, rest = spec.split("=", 1)
        path, fields = rest.rsplit(":", 1)
        for i, line in enumerate(Path(path).read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            for f in fields.split(","):
                if not r.get(f):
                    continue
                text = norm(r[f])
                key = f"{name}:{i}:{f}"
                full.append((key, text))
                for w in windows(text.split()):
                    index.setdefault(h(w), set()).add(key)
    return index, full


def short_index(full):
    d = {}
    for key, t in full:
        n = len(t.split())
        if t and n < N:
            d.setdefault(n, {}).setdefault(t, set()).add(key)
    return d


def scan_document(text, index, short):
    words = norm(text).split()
    hits = set()
    for w in windows(words):
        keys = index.get(h(w))
        if keys:
            hits |= keys
    exact = set()
    for n, items in short.items():
        for w in windows(words, n):
            if w in items:
                exact |= items[w]
    return hits, exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--family", nargs="+", required=True)
    ap.add_argument("--protected", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tokenizers import Tokenizer
    from stream_documents import documents
    tok = Tokenizer.from_file(str(a.tokenizer))
    index, full = build_protected(a.protected)
    short = short_index(full)
    report = {"ngram_words": N, "protected_items": len(full), "families": {}}
    for spec in a.family:
        name, path = spec.split("=", 1)
        ndoc = 0
        ngram_docs, exact_docs, items = [], [], set()
        for text in documents(Path(path), tok):
            ndoc += 1
            hits, exact = scan_document(text, index, short)
            if hits:
                ngram_docs.append(hashlib.sha256(text.encode()).hexdigest()[:16])
                items |= hits
            if exact:
                exact_docs.append(hashlib.sha256(text.encode()).hexdigest()[:16])
                items |= exact
        report["families"][name] = {"documents": ndoc, "docs_with_8gram_hit": len(ngram_docs), "docs_with_short_exact": len(exact_docs),
                                    "doc_sha16_sample": (ngram_docs + exact_docs)[:20], "protected_items_hit": sorted(items)[:50], "protected_items_hit_count": len(items)}
        print(name, report["families"][name]["documents"], len(ngram_docs), len(exact_docs), flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
