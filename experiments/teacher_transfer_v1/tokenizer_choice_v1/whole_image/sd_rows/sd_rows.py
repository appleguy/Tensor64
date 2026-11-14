#!/usr/bin/env python3
"""Offline sector pack and conditional relocation; never accesses a block device."""
import argparse, hashlib, json, struct, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHOLE = HERE.parent
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom')
ROM = PRIVATE / 'build-phys/g5l2/x5v6_g5l2.z64'
OUT = Path('/Volumes/NVM/Tensor64-Private/working/t64-sd-rows')
SECTOR, ROW, COUNT = 512, 272, 16384

def sha(b): return hashlib.sha256(b).hexdigest()
def section_index(sections):
    result = {}
    for section in sections:
        name = section.get('id')
        if not isinstance(name, str) or not name or name in result:
            raise ValueError('missing or duplicate section identity')
        result[name] = section
    return result
def sector(row):
    if len(row) != ROW: raise ValueError('row size')
    body = row + bytes(SECTOR-ROW-4)
    return body + struct.pack('>I', zlib.crc32(body))
def read_row(f, index, count=COUNT):
    if not 0 <= index < count: raise IndexError(index)
    f.seek(index * SECTOR); b = f.read(SECTOR)
    if len(b) != SECTOR or zlib.crc32(b[:-4]) != int.from_bytes(b[-4:], 'big') or any(b[ROW:-4]):
        raise ValueError('truncated or corrupt sector')
    return b[:ROW]
def geometry(start, count, sd):
    # Match the reader's uint32 descriptor and reject malformed protection
    # data rather than silently accepting an empty or inverted Engram extent.
    def u32(x): return type(x) is int and 0 <= x < 2**32
    first, last = sd['card_first_lba'], sd['card_last_lba']
    if not u32(first) or not u32(last) or first > last: raise ValueError('card bounds')
    if not u32(start) or not u32(count) or not count or start < first or start+count-1 > last: raise ValueError('LBA bounds')
    extents = sd['extents']
    if not isinstance(extents, list) or not extents: raise ValueError('missing Engram extents')
    for extent in extents:
        if not isinstance(extent, (list, tuple)) or len(extent) != 2: raise ValueError('invalid Engram extent')
        lba, n = extent
        if not u32(lba) or not u32(n) or not n or lba < first or lba+n-1 > last: raise ValueError('invalid Engram extent')
        if start < lba+n and lba < start+count: raise ValueError('Engram overlap')
    return {'first_lba':start, 'sectors':count, 'last_lba':start+count-1, 'free_space_verified':False}
def generate():
    pinned=json.loads((WHOLE/'pinned_16k.json').read_text()); image=ROM.read_bytes()
    if sha(image) != pinned['rom_sha256']: raise ValueError('ROM digest')
    r=next(s for s in pinned['sections'] if s['id']=='g3_rows.bin')
    raw=image[r['offset']:r['offset']+r['size']]
    if len(raw)!=COUNT*ROW or sha(raw)!=r['sha256']: raise ValueError('row extent digest')
    OUT.mkdir(parents=True, exist_ok=True); out=OUT/'rows-16k.sectors'
    if out.exists(): raise FileExistsError(out)
    with out.open('xb') as f:
        for i in range(COUNT): f.write(sector(raw[i*ROW:(i+1)*ROW]))
    with out.open('rb') as f:
        for i in range(COUNT):
            if read_row(f,i)!=raw[i*ROW:(i+1)*ROW]: raise ValueError('roundtrip')
    return {'rows':COUNT,'row_bytes':ROW,'sector_bytes':SECTOR,'input_sha256':sha(raw),'packed_sha256':sha(out.read_bytes()),'packed_bytes':out.stat().st_size,'exhaustive_roundtrip':True}
def layouts():
    baseline=json.loads((WHOLE/'pinned_16k.json').read_text()); data=json.loads((WHOLE/'counterfactual_layouts.json').read_text()); physical=json.loads((WHOLE/'physical_16k_spaces.json').read_text())
    byid=section_index(baseline['sections'])
    result=[]
    for v in data['variants']:
        original=v['cart']; sections=original['sections']; pos=0
        variant_byid=section_index(sections)
        for s in sections:
            if s['offset']!=pos or s['size']<=0 or s['offset']%s['alignment']: raise ValueError('bad source partition')
            pos+=s['size']
        if pos!=original['size_bytes']: raise ValueError('bad source size')
        rows=[s for s in sections if s['id']=='g3_rows.bin']
        if len(rows)!=1 or rows[0]['size']!=v['vocab']*ROW: raise ValueError('row extent')
        # Validate each original retained baseline extent by identity and digest, not a sum.
        for s in sections:
            if s['id'] in byid and s['id'] not in ('g3_rows.bin','z3_head.bin'):
                b=byid[s['id']]
                if s['size']!=b['size'] or s.get('sha256')!=b['sha256']: raise ValueError('unvalidated retained extent '+s['id'])
        if not set(byid).issubset(variant_byid): raise ValueError('missing baseline extent')
        if 'sd_row_descriptor_hypothesis' in variant_byid: raise ValueError('descriptor identity collision')
        dst=[]; cursor=0
        def put(id,n,align,source=None):
            nonlocal cursor
            pad=(-cursor)%align
            if pad:
                pad_id='new_alignment_before_'+id
                if pad_id in variant_byid or pad_id=='sd_row_descriptor_hypothesis': raise ValueError('alignment identity collision')
                dst.append({'id':pad_id,'offset':cursor,'size':pad}); cursor+=pad
            entry={'id':id,'offset':cursor,'size':n,'alignment':align}
            if source is not None: entry['source_offset']=source
            dst.append(entry); cursor+=n
        for s in sections:
            if s['id']=='g3_rows.bin': continue
            put(s['id'],s['size'],s['alignment'],s['offset'])
        # Fixed-size hypothetical descriptor; all other changed code/filesystem overhead unknown.
        put('sd_row_descriptor_hypothesis',64,32)
        ram=v['rdram']['sampled_counterfactual_bytes']+512
        sd=physical['sd']; tentative=sd['extents'][0][0]+sd['extents'][0][1]
        result.append({'name':v['name'],'vocab':v['vocab'],'source_size':original['size_bytes'],'removed_row_extent':rows[0], 'cart_size':cursor,'cart_capacity':67108864,'cart_status':'conditional_shape_fit' if cursor<=67108864 else 'infeasible_reservation','sections':dst,'descriptor_bytes_hypothesis':64,'rdram_sample_plus_sector':ram,'strict_limit':7597480,'hard_limit':8357228,'rdram_status':'unknown_actual_peak','sd_geometry_hypothesis':geometry(tentative,v['vocab'],sd),'sd_status':'unknown_free_extents_and_runtime','relocations_validated_for_byte_accounting_only':True})
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['pack','layouts']); a=p.parse_args()
    print(json.dumps(generate() if a.action=='pack' else layouts(),indent=2))
if __name__=='__main__': main()
