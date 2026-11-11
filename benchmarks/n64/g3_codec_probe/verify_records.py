"""Roundtrip complete trained records, including every scale and gap byte."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import codec
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'docs/research_notes/2026-11-11_path_to_2toks'))
import scan_lossless as source

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--all',action='store_true',help='verify all 110 records; default is one shared and one expert')
    args=ap.parse_args()
    manifest=json.loads((source.BUILD/'manifest.json').read_text())
    rom=(source.BUILD/manifest['rom_file']).read_bytes()
    sha=hashlib.sha256(rom).hexdigest()
    assert sha==manifest['rom_sha256']==json.loads(source.COUNTER.read_text())['rom_sha256']
    count=0; tiles=0
    for g in range(5 if args.all else 1):
        asset=manifest['asset_layout'][f'x5v6_core_{g}.bin']
        blob=rom[asset['rom_offset']:asset['rom_offset']+asset['bytes']]
        assert blob[:8]==b'T64MOE01' and struct.unpack_from('>II',blob,8)==(2,10)
        for local in range(2 if args.all else 1):
            start,size,expert,expert_size=struct.unpack_from('>IIII',blob,16+16*local)
            records=[(start,size,source.SHARED)]+[(expert+i*expert_size,expert_size,source.EXPERT) for i in range(10 if args.all else 1)]
            for begin,extent,shapes in records:
                pos=begin; spans=[]
                for _,rows,cols in shapes:
                    n=rows*cols//2; spans.append((pos-begin,n))
                    pos=source.align(pos+n,64); pos=source.align(pos+(rows//8)*((cols+63)//64)*2,64)
                assert pos<=begin+extent
                raw=blob[begin:begin+extent]
                assert codec.lossless_record_decode(codec.lossless_record_pack(raw,spans),[n for _,n in spans])==raw
                count+=1; tiles+=sum(n//codec.TILE for _,n in spans)
        print(f'verified core {g}, records {count}',file=sys.stderr,flush=True)
    print(json.dumps({'rom_sha256':sha,'records':count,'tiles':tiles,'complete_record_roundtrips':count,'scope':'Host record parts; includes all original code, scales, norms and padding bytes. No hardware ABI.'},sort_keys=True))
if __name__=='__main__': main()
