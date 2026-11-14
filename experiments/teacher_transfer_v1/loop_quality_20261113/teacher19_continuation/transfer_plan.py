#!/usr/bin/env python3
"""Read-only source-bound transfer inventory; this does not authorize or copy anything."""
import hashlib
import json
from pathlib import PurePosixPath, Path
import re
import sys

T = '/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/'
E = '/srv/wrx-windows/E/Tensor64/b-vi34-sft/'
TOK = '/srv/wrx-windows/E/Tensor64/g2b-prod-frozen/'
MANIFEST_SHA = '627c0553a3f25bcb40f54c87046617c0df243c5acf16bd6e38609cc3d3056f37'
FINALS = {
    'sqqwen': '6b68ade24dc55802f73ca12abb0371f48cf637eea6b513a3b4c1a303ee641878',
    'sqnemo': 'afa00319ecdd0330b263ae3e2406ae00b92654b29023af02152e3395b5e1476e',
}
STARTS = {
    'sqqwen': '851e808af1e534ab56a90b0465d88604686d301b968edbe9e2c0977d5411dc71',
    'sqnemo': 'c4aaf81664f09437cbbba5d42da87e5abadf2ecf22274099d2d49a0beffc6ea1',
}


# Observed source-file byte identities, not substitutes for the original strict
# receipt gate; refresh and compare to these snapshots before preservation.
OBSERVED = {
    'out-sqqwen19/execution_record.json': 'cc978c6e3e601f1b2d6e47e640861caa72adf237e9f4873a3a5a1b6272408861',
    'out-sqqwen19/execution_batches.jsonl': 'db020245a0aa4813dcb9014959d3bc1c965c637df5152e81a6aee613ed35be15',
    'out-sqqwen19/sft_log.jsonl': '5e0fb691f12a251eb434f33d996cba2cd73ae709033e7f4b775660b9d5c3ee0a',
    'out-sqnemo19/execution_record.json': '3babcccdb935fb3fea21cef9199ff2dfd7a356d4cb05f41689805eb5139f5bf6',
    'out-sqnemo19/execution_batches.jsonl': '736e9becfc3c001efc846072262927574cfde3a51160e9058faa59bda3eaa20d',
    'out-sqnemo19/sft_log.jsonl': '34039aea91330798cd20b70d96cc7c42c5a954259289213070926999e973903f',
    'seeds/quality-queue-19-v2/attempts/sqqwen19.gpu0.ztO9ZnoS/status': 'dba75b5dcc6b2ab22dab5c99250628cf23f7e2c24435009523fb5220df72aa16',
    'seeds/quality-queue-19-v2/attempts/sqnemo19.gpu1.EHZKycWr/status': 'dba75b5dcc6b2ab22dab5c99250628cf23f7e2c24435009523fb5220df72aa16',
    'seeds/quality-queue-19-v2/attempts/sqqwen19.gpu0.ztO9ZnoS/receipt.log': 'd6cdb78881632e15ed62c32c59f675ee0c00c610bf10484d45383aa5c6a73704',
    'seeds/quality-queue-19-v2/attempts/sqnemo19.gpu1.EHZKycWr/receipt.log': '581d6d95d19ff4294e8c9325e840573244ea0bb7bb841f550c54042052da4b32',
    'seeds/quality-queue-19-v2/sqqwen19.launch.log': '1f2490c9714ea22d1d1b762049d20693d7aec42f635cd0c101fcbb116248afec',
    'seeds/quality-queue-19-v2/sqnemo19.launch.log': '1f2490c9714ea22d1d1b762049d20693d7aec42f635cd0c101fcbb116248afec',
}

def map_path(source):
    for prefix, dest in ((T, 'original/t'), (E, 'original/e'), (TOK, 'original/tokenizer')):
        if source.startswith(prefix):
            rel = source[len(prefix):]
            p = PurePosixPath(rel)
            if not rel or any(c in ('', '.', '..') for c in rel.split('/')) or str(p) != rel or '\\' in rel:
                raise ValueError('unsafe source path')
            return dest + '/' + rel
    raise ValueError('unknown source root')

def inventory(data, expected=MANIFEST_SHA):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('original manifest hash mismatch')
    result, srcs, dests = [], set(), set()
    def add(source, sha, kind):
        dest = map_path(source)
        if source in srcs or dest.casefold() in dests:
            raise ValueError('source or destination collision')
        srcs.add(source); dests.add(dest.casefold())
        result.append(dict(source=source, destination=dest, sha256=sha, kind=kind))
    for line in data.decode('utf-8').splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (/[^\x00\r\n]+)', line)
        if not m:
            raise ValueError('invalid manifest entry')
        add(m[2], m[1], 'original-manifest')
    if len(result) != 82:
        raise ValueError('unexpected original manifest count')
    for arm in FINALS:
        base = T + 'out-' + arm + '19/'
        add(base + 'final.pt', FINALS[arm], 'final-checkpoint')
        add(base + 'execution_start.json', STARTS[arm], 'original-start')
    add(T + 'seeds/quality-queue-19-v2/teacher19_v2.sh', 'd1144a9f9d2ec1ca3b045d71b535dc720f3b61a7ba76e3eeb169fbc4f2a9d482', 'original-recipe')
    add(T + 'seeds/quality-queue-19-v2/teacher19_v2.manifest', MANIFEST_SHA, 'original-manifest-file')
    add(T + 'teacher19-verifier-9b332cfc/teacher19_verify_receipt.py', '9b332cfc5a0dea7113a6c1e1d24a6e831e85ddd3e50f27b9e5b7eb700bb87588', 'separate-verifier')
    for path, sha in OBSERVED.items():
        add(T + path, sha, 'observed-original-snapshot')
    return result

if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: transfer_plan.py ORIGINAL_MANIFEST')
    print(json.dumps({'admission': False, 'entries': inventory(Path(sys.argv[1]).read_bytes()),
                      'note': 'Inventory only: observed receipt/history hashes are snapshots, not strict receipt verification; no transfer or launch authorization.'}, indent=2))
