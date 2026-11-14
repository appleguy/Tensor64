#!/usr/bin/env python3
"""Fail closed when any source defining this isolated contract changes."""
import hashlib, pathlib
r=pathlib.Path(__file__).resolve().parents[3]
expected={
'benchmarks/n64/e2e_decoder_v1/e2e_core.c':'09dfb979d7cae1276e88b2c15bea09cf52cdb930',
'benchmarks/n64/heldout_x5_v6/x5v6_common.h':'f3ec31fbea3e2c2e66b7e8103bacf4dcde1b4215',
'codesign/numerics_v1/epilogue_candidate.h':'8bb2ffdf33cdc5934c0bca085067a6749c4ef4b5',
'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h':'d3bfab3ff8a80684aca22d44d61d51c8cd1177b1',
'benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h':'0c4673eb7ea67bbb0fd1daa94b874c0846e0800b',
'benchmarks/n64/kernels/norm_quant.c':'bd326e4ee58f432cf858cbcc5facae7c4cf5262a',
}
for path,want in expected.items():
    data=(r/path).read_bytes(); got=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    if got!=want: raise SystemExit('source drift: '+path)
print('SOURCE: pinned Git blobs verified')
