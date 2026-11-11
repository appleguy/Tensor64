"""Verify every code tile in the private SHA-bound current export; emit metadata only."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
import codec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'docs/research_notes/2026-11-11_path_to_2toks'))
import scan_lossless as source

def align(n, a): return (n+a-1)//a*a

def main():
    manifest_path = source.BUILD/'manifest.json'
    m = json.loads(manifest_path.read_text())
    rom = (source.BUILD/m['rom_file']).read_bytes()
    digest = hashlib.sha256(rom).hexdigest()
    assert digest == m['rom_sha256'] == json.loads(source.COUNTER.read_text())['rom_sha256']
    records = []
    for group in range(5):
        asset = m['asset_layout'][f'x5v6_core_{group}.bin']
        blob = rom[asset['rom_offset']:asset['rom_offset']+asset['bytes']]
        assert blob[:8] == b'T64MOE01' and struct.unpack_from('>II',blob,8)==(2,10)
        for local in range(2):
            layer=group*2+local
            start,size,expert_start,expert_size=struct.unpack_from('>IIII',blob,16+16*local)
            assert size==883328 and expert_size==495360 and expert_start==start+size
            for tag,begin,extent,shapes in [(f'L{layer}.shared',start,size,source.SHARED)]+[(f'L{layer}.expert{e}',expert_start+e*expert_size,expert_size,source.EXPERT) for e in range(10)]:
                pos=begin; matrices=[]
                for name,rows,cols in shapes:
                    code_len=rows*cols//2
                    raw=blob[pos:pos+code_len]
                    assert len(raw)==code_len and code_len%codec.TILE==0
                    book=codec.codebook(raw); raw_tiles=0; encoded=0
                    for i in range(0,code_len,codec.TILE):
                        tile=raw[i:i+codec.TILE]
                        is_raw,payload=codec.lossless_pack(tile,book)
                        assert codec.lossless_decode(payload,book,is_raw)==tile
                        raw_tiles+=is_raw; encoded+=len(payload)
                        q=codec.q3_pack(tile)
                        x=np.frombuffer(tile,np.uint8)
                        expected=np.stack((x&15,(x>>4)^8),axis=1).reshape(-1).astype(np.int16)
                        expected=np.clip((expected-8)//2,-4,3)*2
                        assert np.array_equal(codec.q3_decode(q,2048),expected)
                    scale_offset=align(pos+code_len,64)
                    scale_bytes=(rows//8)*((cols+63)//64)*2
                    assert len(blob[scale_offset:scale_offset+scale_bytes])==scale_bytes
                    tiles=code_len//codec.TILE
                    index=align(4*(tiles+1),64)
                    matrices.append(dict(name=name,rows=rows,cols=cols,rom_code_offset=asset['rom_offset']+pos,
                       rom_scale_offset=asset['rom_offset']+scale_offset,scale_bytes=scale_bytes,tiles=tiles,
                       q4_bytes=code_len, q3_bytes=tiles*768, lossless_payload_bytes=encoded,
                       lossless_index_bytes=index,lossless_book_bytes=64,raw_fallback_tiles=raw_tiles))
                    pos=align(scale_offset+scale_bytes,64)
                assert pos<=begin+extent
                fixed=extent-sum(x['q4_bytes'] for x in matrices)
                records.append(dict(tag=tag, fixed_bytes=fixed, matrices=matrices,
                    q4_bytes=extent,q3_bytes=fixed+sum(x['q3_bytes'] for x in matrices),
                    lossless_bytes=fixed+sum(align(x['lossless_payload_bytes']+x['lossless_index_bytes']+64,64) for x in matrices)))
        print('verified group',group,file=sys.stderr,flush=True)
    totals={}
    for fmt in ('q4_bytes','q3_bytes','lossless_bytes'):
        shared=sum(r[fmt] for r in records if r['tag'].endswith('.shared'))
        expert=sum(max(r[fmt] for r in records if r['tag'].startswith(f'L{l}.expert')) for l in range(10))
        slot=max(r[fmt] for r in records if r['tag'].endswith('.shared'))+max(r[fmt] for r in records if '.expert' in r['tag'])
        totals[fmt]={'worst_route_bytes':shared+expert,'three_slot_bytes':3*slot,'ring_delta_from_q4_bytes':3*(1378688-slot)}
    print(json.dumps({'schema':'g3_codec_host_export_v1','rom_sha256':digest,'records':records,'totals':totals,
      'verified_tiles':sum(x['tiles'] for r in records for x in r['matrices']),
      'limitations':['Scales are identified and retained verbatim; no hardware decoder, packed ring, or RSP fit is asserted.', 'Per-matrix index and codebook ABI is property-tested; this scan checks tiles individually and accounts its size, without serializing full export records.']},indent=2,sort_keys=True))

if __name__=='__main__': main()
