#!/usr/bin/env python3
"""Check local Markdown link targets in docs/ and docs/research_notes/.

Checks existence of destinations, not fragment anchors or external URL health.
Ignores fenced code and inline code. Never modifies files.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

INLINE = re.compile(r'!?\[[^\]\n]*\]\(\s*(?:<([^>]+)>|([^\s)]+))', re.UNICODE)
REFERENCE = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))')
HTML = re.compile(r'\b(?:href|src)\s*=\s*["\']([^"\']+)["\']')
FENCE = re.compile(r'^\s*(`{3,}|~{3,})')

def targets(doc: Path):
    """Yield (one-based line, link destination) from non-code Markdown lines."""
    fence_char = None
    fence_len = 0
    for lineno, line in enumerate(doc.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        fm = FENCE.match(line)
        if fm:
            marker = fm.group(1)
            if fence_char is None:
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char, fence_len = None, 0
            continue
        if fence_char:
            continue
        line = re.sub(r'`+[^\`]*`+', '', line)
        for rx in (INLINE, REFERENCE, HTML):
            for hit in rx.finditer(line):
                dest = next((g for g in hit.groups() if g is not None), '')
                if dest:
                    yield lineno, dest

def missing_links(root: Path):
    root = root.resolve()
    docs = list((root / 'docs').glob('*.md')) + list((root / 'docs/research_notes').glob('*.md'))
    broken = []
    checked = 0
    for doc in sorted(docs):
        for line, dest in targets(doc):
            dest = dest.strip().replace('\\ ', ' ')
            parts = urlsplit(dest)
            if parts.scheme or parts.netloc or dest.startswith(('/', '#', '//', '$', '{')):
                continue
            path = unquote(parts.path)
            if not path:
                continue
            checked += 1
            resolved = (doc.parent / path).resolve()
            if not resolved.exists():
                broken.append({'file': str(doc.relative_to(root)), 'line': line, 'target': dest})
    return len(docs), checked, broken

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--json', action='store_true', help='machine-readable report')
    args = p.parse_args()
    docs, checked, broken = missing_links(args.root)
    if args.json:
        print(json.dumps({'documents': docs, 'relative_targets': checked,
                          'broken_count': len(broken), 'broken': broken}, indent=2))
    else:
        print(f'Checked {docs} documents, {checked} local targets; {len(broken)} missing')
        for x in broken:
            print(f"{x['file']}:{x['line']}: {x['target']}")
    return 1 if broken else 0

if __name__ == '__main__':
    raise SystemExit(main())
