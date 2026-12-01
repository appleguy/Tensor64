"""CPU-only preflight for the frozen J4 Stage A paired document receipts."""
import argparse
import hashlib
import json
from pathlib import Path

PANEL = 'fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881'
EXPECTED = 499
BYTES = 2588362

def read(path, expected_hash, arm):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_hash:
        raise ValueError('receipt hash mismatch')
    obj = json.loads(blob)
    if obj.get('arm') != arm or obj.get('panel_manifest_sha256') != PANEL:
        raise ValueError('arm or panel mismatch')
    rows = obj.get('documents')
    if not isinstance(rows, list) or len(rows) != EXPECTED:
        raise ValueError('document count mismatch')
    keys = [r.get('item_key_sha256') for r in rows]
    if any(not isinstance(k, str) or len(k) != 64 for k in keys) or len(set(keys)) != EXPECTED:
        raise ValueError('invalid or duplicated document identity')
    if any(type(r.get('bytes')) is not int or r['bytes'] <= 0 for r in rows):
        raise ValueError('invalid byte count')
    if sum(r['bytes'] for r in rows) != BYTES:
        raise ValueError('byte total mismatch')
    return obj

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ce', required=True); p.add_argument('--ce-sha', required=True)
    p.add_argument('--kd', required=True); p.add_argument('--kd-sha', required=True)
    a = p.parse_args()
    ce, kd = read(a.ce, a.ce_sha, 'CE'), read(a.kd, a.kd_sha, 'KD')
    for key in ('policy', 'tokenizer_sha256'):
        if not ce.get(key) or ce.get(key) != kd.get(key):
            raise ValueError(f'{key} mismatch')
    if [(r['item_key_sha256'], r['bytes']) for r in ce['documents']] != [(r['item_key_sha256'], r['bytes']) for r in kd['documents']]:
        raise ValueError('ordered document mismatch')
    print(json.dumps({'label':'UNCLEAN','documents':EXPECTED,'bytes':BYTES,'panel_manifest_sha256':PANEL,'ce_sha256':a.ce_sha,'kd_sha256':a.kd_sha}))

if __name__ == '__main__':
    main()
