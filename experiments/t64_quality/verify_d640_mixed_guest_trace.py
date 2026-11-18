"""Verify D640 checksum capture content offline; never attest acquisition or timing."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from experiments.t64_quality.assemble_d640_mixed_q15 import file_sha, pinned_json

BUILD = 'T64BENCH,W7_BUILD,'
GUARD = 'T64BENCH,G3_MEMORY_GUARD,'
TOKEN = 'T64BENCH,G3_SUSTAINED_TOKEN,'
PATH = 'T64BENCH,D640_MIXED_PATH,'
DONE = 'T64BENCH,G3_SUSTAINED_DONE,'
PASS = 'STATUS,heldout_x5_v6,passed'
TOKEN_RE = re.compile(TOKEN+r'index=(\d+),input=(\d+),id=(\d+),crc=([0-9a-fA-F]{8})', re.ASCII)


def compare(text, expected, build_id, packed_calls):
    indexed = list(enumerate(text.splitlines()))
    def once(prefix, exact=None):
        rows = [(i,line) for i,line in indexed if line.startswith(prefix)]
        if len(rows)!=1 or (exact is not None and rows[0][1]!=exact):
            raise ValueError('missing, duplicate, or mismatched '+prefix)
        return rows[0]
    if any(line.startswith(('ERROR,','STATUS,heldout_x5_v6,failed')) for _,line in indexed):
        raise ValueError('capture contains failure')
    build,_ = once(BUILD,BUILD+'id='+build_id)
    guard,_ = once(GUARD,GUARD+'checks=255,heap=ok,stack=ok')
    path,_ = once(PATH,PATH+f'packed_calls={packed_calls}')
    done,record = once(DONE)
    terminal,_ = once('STATUS,heldout_x5_v6,',PASS)
    fields = re.fullmatch(DONE+r'tokens=128,prompt=128,kv_positions=255,'
                          r'rdram_highwater_bytes=(\d+),heap_peak_used_bytes=(\d+),'
                          r'transfers=5100,synthetic=0',record,re.ASCII)
    if not fields:
        raise ValueError('invalid completion accounting')
    peak,heap = map(int,fields.groups())
    if not 0<heap<=peak<=8357228:
        raise ValueError('reported high-water outside limits')

    rows = [(i,line) for i,line in indexed if line.startswith(TOKEN)]
    host = [line.split() for line in expected.splitlines()]
    if len(rows)!=128 or len(host)!=128:
        raise ValueError('expected exactly 128 tokens and reference rows')
    if not build<guard<rows[0][0]<=rows[-1][0]<path<done<terminal:
        raise ValueError('capture sequence is out of order')
    for index, ((_,line), ref) in enumerate(zip(rows,host,strict=True)):
        g = TOKEN_RE.fullmatch(line)
        if not g or len(ref)!=9:
            raise ValueError(f'malformed token {index}')
        idx, inp, token = map(int,g.groups()[:3])
        if (idx!=index or not (0<=inp<8192 and 0<=token<8192) or
                (idx,inp,token)!=tuple(map(int,ref[:3])) or g[4].lower()!=ref[3].lower()):
            raise ValueError(f'first checksum/ID divergence at token {index}')
    return dict(tokens_exact=128,packed_calls_reported=packed_calls,positions_reported=255,
                highwater_bytes_reported=peak,physical_provenance_verified=False,
                timing_verified=False)


def verify(capture, guest_path, guest_sha, native_path, native_sha):
    g,n = pinned_json(guest_path,guest_sha),pinned_json(native_path,native_sha)
    if (g['schema']!='tensor64.d640-mixed-guest-link.v1' or
            n['schema']!='tensor64.d640-native-mixed-q15-replay.v1' or
            any(g[k]!=n[k] for k in ('mixed_manifest_sha256','prompt_sha256'))):
        raise ValueError('build and native trace pins do not agree')
    rom=guest_path.parent/'e2e_decoder_v1.z64'
    host=native_path.parent/'packed.txt'
    q6=native_path.parent/'packed.q6'
    arm=n['arms']['packed']
    if (rom.stat().st_size!=g['rom_bytes'] or file_sha(rom)!=g['rom_sha256'] or
            file_sha(host)!=arm['trace_sha256'] or file_sha(q6)!=arm['q6_sha256'] or
            n['arms']['widened']['trace_sha256']!=arm['trace_sha256'] or
            n['arms']['widened']['q6_sha256']!=arm['q6_sha256'] or
            n['matched_q6_values']!=128*8192 or arm['packed_calls']<=0):
        raise ValueError('ROM/native reference identity mismatch')
    raw=capture.read_bytes()
    result=compare(raw.decode('ascii'),host.read_text(encoding='ascii'),
                   g['build_id'],arm['packed_calls'])
    return dict(result,capture_sha256=hashlib.sha256(raw).hexdigest(),guest_receipt_sha256=guest_sha,
                rom_sha256=g['rom_sha256'],native_receipt_sha256=native_sha)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('guest_receipt',type=Path)
    p.add_argument('guest_receipt_sha256')
    p.add_argument('native_receipt',type=Path)
    p.add_argument('native_receipt_sha256')
    a=p.parse_args()
    print(json.dumps(verify(a.capture,a.guest_receipt,a.guest_receipt_sha256,
                            a.native_receipt,a.native_receipt_sha256),sort_keys=True))
