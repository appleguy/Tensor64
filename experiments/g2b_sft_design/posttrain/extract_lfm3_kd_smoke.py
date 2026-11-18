"""Bounded, read-only extract of the first 20 usable FineWeb records and their historical cache rows.

Run on archive host (stdlib only). Stdout contains corpus text and is private.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import struct


def extract(shard, records, cache):
    selected = []
    with shard.open('rb') as f:
        for _ in range(160):
            offset = f.tell()
            header = f.read(8)
            if not header:
                break
            id_len, n = struct.unpack('<II', header)
            if not (0 < id_len < 512 and 0 < n <= 2048):
                raise ValueError('invalid shard dimensions')
            rid, payload = f.read(id_len), f.read(n * 196)
            if len(rid) != id_len or len(payload) != n * 196:
                raise ValueError('truncated shard record')
            selected.append(dict(id=rid.decode(), offset=offset,
                                 blob=base64.b64encode(header + rid + payload).decode()))
    wanted = {item['id']: item for item in selected}
    with records.open(encoding='utf8') as f:
        for i, line in enumerate(f):
            if i >= 20000:
                break
            rid = json.loads(line)['record_id']
            if rid in wanted:
                if 'record' in wanted[rid]:
                    raise ValueError('duplicate record id')
                wanted[rid]['record'] = line
    selected = [r for r in selected if 'record' in r][:20]
    if len(selected) != 20:
        raise ValueError('20 matching records not found in bounded extract')
    remain = {r['id']: r for r in selected}
    with gzip.open(cache, 'rt', encoding='utf8') as f:
        for i, line in enumerate(f):
            if i >= 160:
                break
            item = remain.pop(json.loads(line)['id'], None)
            if item is not None:
                item['cache'] = line
            if not remain:
                break
    if remain:
        raise ValueError('historical cache rows missing from bounded extract')
    return selected


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('shard', 'records', 'cache'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(json.dumps(extract(a.shard, a.records, a.cache)))
