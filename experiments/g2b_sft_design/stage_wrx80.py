"""Stage a pinned pending/final G2-B bundle to a local Windows volume.

Run on the target Windows host (or another host for a native-path test). The
source-map option maps frozen source-machine path prefixes to mounted source
paths. The output bundle is re-pinned to absolute paths on the machine running
this tool. Nothing is trained, admitted or launched by staging.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT, P2_CHECKER, TOKENIZER


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def mapped(path, mappings):
    text = str(path).replace('\\', '/')
    for old, new in sorted(mappings, key=lambda p: len(p[0]), reverse=True):
        prefix = old.replace('\\', '/').rstrip('/')
        if text == prefix or text.startswith(prefix + '/'):
            rest = text[len(prefix):].lstrip('/')
            return Path(new).joinpath(*rest.split('/')) if rest else Path(new)
    return Path(path)


def copy_verified(src, dst, expected):
    src, dst = Path(src), Path(dst)
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('invalid SHA-256 binding')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if digest(dst) != expected:
            raise ValueError('existing destination hash mismatch: ' + str(dst))
        return {'path': str(dst.resolve()), 'sha256': expected}
    temp = dst.with_name('.' + dst.name + '.' + uuid.uuid4().hex + '.tmp')
    h = hashlib.sha256()
    try:
        with src.open('rb') as inp, temp.open('xb') as out:
            for data in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                h.update(data)
                out.write(data)
        if h.hexdigest() != expected or digest(temp) != expected:
            raise ValueError('copied file hash mismatch: ' + str(src))
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)
    return {'path': str(dst.resolve()), 'sha256': expected}


def stage(bundle_path, expected_sha, destination, mappings=()):
    bundle_path, destination = Path(bundle_path), Path(destination).resolve()
    if digest(bundle_path) != expected_sha:
        raise ValueError('bundle SHA-256 mismatch')
    bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
    if bundle.get('schema') != 't64-g2b-production-bundle-v1' or bundle.get('status') != 'UNCLEAN':
        raise ValueError('invalid production bundle')
    dest_bundle = destination / 'bundle.json'
    if dest_bundle.exists():
        raise FileExistsError('bundle destination already exists')
    def copyref(item, relative):
        if not isinstance(item, dict) or set(item) != {'path', 'sha256'}:
            raise ValueError('invalid bundle reference')
        return copy_verified(mapped(item['path'], mappings), destination / relative, item['sha256'])
    bundle['architecture'] = copyref(bundle['architecture'], 'architecture.json')
    bundle['branch_rules'] = copyref(bundle['branch_rules'], 'branch-rules.json')
    if bundle.get('trajectory_bound') is not None:
        bundle['trajectory_bound'] = copyref(bundle['trajectory_bound'], 'trajectory-bound.json')
    if bundle.get('tokenizer', {}).get('sha256') != TOKENIZER:
        raise ValueError('tokenizer differs from pinned candidate')
    bundle['tokenizer'] = copyref(bundle['tokenizer'], 'tokenizer.json')
    p2 = bundle['p2']
    p2['store'] = copyref(p2['store'], 'p2/general.sqlite')
    p2['audit'] = copyref(p2['audit'], 'p2/store-audit.json')
    srcroot = mapped(p2['root'], mappings)
    for name, sha in [('receipt.json', P2_RECEIPT), ('checker_receipt.json', P2_CHECKER)]:
        copy_verified(srcroot / name, destination / 'p2' / name, sha)
    receipt = json.loads((destination / 'p2/receipt.json').read_text(encoding='utf-8'))
    for name in ('DEV.jsonl', 'DEV.utf8.bin'):
        copy_verified(srcroot / name, destination / 'p2' / name, receipt['output_files'][name]['sha256'])
    p2['root'] = str((destination / 'p2').resolve())
    chat = bundle['stable_chat']
    if chat == {'pending': True, 'shard': 1} or chat == 'none':
        pass
    else:
        manifest_ref = chat['manifest']
        source_manifest = mapped(manifest_ref['path'], mappings)
        source = json.loads(source_manifest.read_text(encoding='utf-8'))
        if digest(source_manifest) != manifest_ref['sha256']:
            raise ValueError('stable manifest changed')
        for entry in source['sources']:
            relative = Path(entry['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('invalid manifest source path')
            copy_verified(source_manifest.parent / relative, destination / 'chat' / relative, entry['sha256'])
        chat['manifest'] = copyref(manifest_ref, 'chat/manifest.json')
        for name, file in [('rights', 'chat/rights.json'), ('leakage', 'chat/leakage.json'), ('chat_store', 'chat/store.sqlite')]:
            chat[name] = copyref(chat[name], file)
    destination.mkdir(parents=True, exist_ok=True)
    with dest_bundle.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(bundle, f, sort_keys=True, indent=2)
        f.write('\n')
    return {'path': str(dest_bundle.resolve()), 'sha256': digest(dest_bundle), 'pending': isinstance(chat, dict) and chat.get('pending') is True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True)
    p.add_argument('--bundle-sha', required=True)
    p.add_argument('--destination', required=True)
    p.add_argument('--source-map', action='append', default=[], metavar='OLD=NEW')
    a = p.parse_args()
    pairs = []
    for item in a.source_map:
        old, sep, new = item.partition('=')
        if not sep or not old or not new:
            p.error('source-map must be OLD=NEW')
        pairs.append((old, new))
    print(json.dumps(stage(a.bundle, a.bundle_sha, a.destination, pairs), sort_keys=True))

if __name__ == '__main__':
    main()
