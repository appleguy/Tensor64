#!/usr/bin/env python3
"""Verify complete inventory and export bindings without loading model weights."""
import base64, hashlib, json, pathlib, sys

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def verify(root, inventory):
    files=inventory['files']
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if actual != set(files): raise ValueError('inventory file set mismatch')
    for name, meta in files.items():
        p=root/name
        if p.stat().st_size != meta['bytes'] or digest(p) != meta['sha256']:
            raise ValueError('inventory mismatch: '+name)
    m=json.loads((root/'export/manifest.json').read_text())
    for field, name in [('checkpoint_sha256','final.pt'),('tokenizer_sha256','tokenizer.json'),('architecture_sha256','architecture.json')]:
        if m[field] != files[name]['sha256']: raise ValueError('manifest binding mismatch: '+field)
    for name, meta in m['files'].items():
        f=files['export/'+name]
        if f['sha256'] != meta['sha256'] or f['bytes'] != meta['bytes']: raise ValueError('export mismatch: '+name)
    return len(files)

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('usage: verify_inventory.py BASE64_INVENTORY PRESERVATION_DIR')
    print('verified files:', verify(pathlib.Path(sys.argv[2]),json.loads(base64.b64decode(sys.argv[1]))))
