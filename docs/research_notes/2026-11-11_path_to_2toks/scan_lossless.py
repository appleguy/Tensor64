"""HOST-only scan of exact trained ROM code spans; no ROM/model bytes are saved.

Zlib tile roundtrips are checked. Size-only 3-bit+escape and entropy estimates
are not implemented RSP codecs. Preserve scales/norms, count tile indexes and
padding, and report worst-route totals as well as a uniform-expert average.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

BUILD = Path('/Volumes/NVM/Tensor64-Private/working/t64_gate_guest_fast_profile_v1/g5l2')
COUNTER = Path('/Volumes/NVM/Tensor64-Private/working/t64_gate_guest_fast_profile_counter_final/inputs.json')
SHARED = (('q',512,512),('k',128,512),('v',128,512),('o',512,512),
          ('gate',704,512),('up',704,512),('down',512,704))
EXPERT = (('gate',640,512),('up',640,512),('down',512,640))
TILE = 1024


def align(value, boundary):
    return (value + boundary - 1) // boundary * boundary


def matrix_scan(raw):
    assert len(raw) % TILE == 0
    data = np.frombuffer(raw, dtype=np.uint8)
    low = data & 15
    high = (data >> 4) ^ 8  # undo centered paired-byte representation
    hist = np.bincount(low, minlength=16) + np.bincount(high, minlength=16)
    n = int(hist.sum())
    entropy = -sum(int(c)/n * math.log2(int(c)/n) for c in hist if c)
    top = np.argsort(-hist, kind='stable')[:7]
    lookup = np.zeros(16, dtype=np.bool_)
    lookup[top] = True
    zlib_bytes = 0
    escape_bytes = 0
    escape_count = 0
    stored_raw = 0
    tiles = len(raw) // TILE
    for k, start in enumerate(range(0, len(raw), TILE)):
        tile = raw[start:start+TILE]
        packed = zlib.compress(tile, level=6)
        assert zlib.decompress(packed) == tile
        padded = align(len(packed), 16)
        if padded >= TILE:
            zlib_bytes += TILE
            stored_raw += 1
        else:
            zlib_bytes += padded
        section = slice(start, start + TILE)
        escapes = int(np.count_nonzero(~lookup[low[section]]) + np.count_nonzero(~lookup[high[section]]))
        escape_count += escapes
        escape_bytes += min(TILE, align(math.ceil((3*TILE*2 + 4*escapes)/8),16))
    # One 32-bit offset/raw flag per tile plus terminal offset, padded to64.
    # Index is counted in streamed bytes; RSP memory/access cost remains unknown.
    index = align(4*(tiles+1),64)
    return {'raw_code_bytes':len(raw), 'tiles':tiles,
            'zlib_tile_code_plus_index_bytes':align(zlib_bytes+index,64),
            'escape3_code_plus_index_bytes':align(escape_bytes+index+64,64),
            'escape3_extra_codebook_allocated_bytes':64,
            'memoryless_nibble_entropy_bits':entropy,
            'memoryless_ideal_code_bytes':entropy*n/8,
            'escape_fraction':escape_count/n,
            'zlib_raw_fallback_tiles':stored_raw,
            'code_histogram':[int(c) for c in hist]}


def record_scan(blob, start, size, shapes, tag):
    end = start + size
    pos = start
    matrices = []
    for name, rows, cols in shapes:
        code_len = rows*cols//2
        raw = blob[pos:pos+code_len]
        assert len(raw) == code_len
        item = matrix_scan(raw)
        item.update(name=name,rows=rows,cols=cols)
        matrices.append(item)
        pos = align(pos+code_len,64)
        pos = align(pos+(rows//8)*((cols+63)//64)*2,64)
    assert pos <= end
    code_bytes = sum(m['raw_code_bytes'] for m in matrices)
    fixed = size-code_bytes
    return {'tag':tag,'original_record_bytes':size,'unchanged_noncode_bytes':fixed,
            'matrices':matrices,
            'zlib_tile_record_bytes':fixed+sum(m['zlib_tile_code_plus_index_bytes'] for m in matrices),
            'escape3_record_bytes':fixed+sum(m['escape3_code_plus_index_bytes'] for m in matrices),
            'memoryless_ideal_record_bytes':fixed+sum(m['memoryless_ideal_code_bytes'] for m in matrices)}


def tick_input(data):
    output = {'schema':'lossless_encoded_transfers_v1', 'source':'lossless_screen.json', 'codecs':{}}
    for key in ('zlib_tile_record_bytes', 'escape3_record_bytes'):
        amounts = {}
        for layer in range(10):
            shared = next(r for r in data['records'] if r['tag']==f'L{layer}.shared')
            experts = [r for r in data['records'] if r['tag'].startswith(f'L{layer}.expert')]
            assert len(experts)==10
            amounts[f'load{layer:02d}.shared'] = shared[key]
            amounts[f'load{layer:02d}.expert'] = max(e[key] for e in experts)
        shared_max = max(v for k,v in amounts.items() if k.endswith('shared'))
        expert_max = max(v for k,v in amounts.items() if k.endswith('expert'))
        output['codecs'][key] = {
            'encoded_transfers':amounts, 'total_bytes':sum(amounts.values()),
            'encoded_slot_max_bytes':shared_max+expert_max,
            'ring_freed_bytes':3*(1378688-shared_max-expert_max),
            'uniformity':'Worst expert choice separately at each layer; fixed slot max(shared)+max(expert)'}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tick-input-from', type=Path)
    args = parser.parse_args()
    if args.tick_input_from:
        print(json.dumps(tick_input(json.loads(args.tick_input_from.read_text())), indent=2, sort_keys=True))
        return
    manifest_path = BUILD/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    inputs = json.loads(COUNTER.read_text())
    rom_path = BUILD/manifest['rom_file']
    rom = rom_path.read_bytes()
    digest = hashlib.sha256(rom).hexdigest()
    assert digest == manifest['rom_sha256'] == inputs['rom_sha256']
    records = []
    layers = []
    ignored_gap_bytes = 0
    for group in range(5):
        asset = manifest['asset_layout'][f'x5v6_core_{group}.bin']
        blob = rom[asset['rom_offset']:asset['rom_offset']+asset['bytes']]
        assert blob[:8] == b'T64MOE01' and struct.unpack_from('>II',blob,8)==(2,10)
        ranges = []
        for local in range(2):
            layer = group*2+local
            start,size,expert_start,expert_size = struct.unpack_from('>IIII',blob,16+16*local)
            assert size==883328 and expert_size==495360 and expert_start==start+size
            ranges.append((start,expert_start+10*expert_size))
            shared = record_scan(blob,start,size,SHARED,f'L{layer}.shared')
            experts = [record_scan(blob,expert_start+e*expert_size,expert_size,EXPERT,f'L{layer}.expert{e}') for e in range(10)]
            records.extend([shared,*experts])
            layers.append({'layer':layer,'shared':shared,'experts':experts})
        assert ranges[0][0]>=64 and ranges[0][1]<=ranges[1][0] and ranges[1][1]<=len(blob)
        ignored_gap_bytes += len(blob)-64-sum(b-a for a,b in ranges)
        print(f'HOST scanned group {group}',file=sys.stderr,flush=True)
    sizes = {}
    for key in ('zlib_tile_record_bytes','escape3_record_bytes','memoryless_ideal_record_bytes'):
        fixed = sum(layer['shared'][key] for layer in layers)
        totals = {'best_route':fixed+sum(min(e[key] for e in layer['experts']) for layer in layers),
                  'uniform_expert_mean':fixed+sum(sum(e[key] for e in layer['experts'])/len(layer['experts']) for layer in layers),
                  'worst_route':fixed+sum(max(e[key] for e in layer['experts']) for layer in layers)}
        sizes[key] = {kind:{'chain_bytes':value,'ratio':value/13786880,'saving_pct':100*(1-value/13786880)} for kind,value in totals.items()}
    assert sum(layer['shared']['original_record_bytes']+layer['experts'][0]['original_record_bytes'] for layer in layers)==13786880
    result = {'schema':'trained_lossless_screen_v1','class':'HOST-MEASURED-BYTES',
              'rom_path':str(rom_path),'rom_sha256':digest,
              'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'selected_chain_bytes':13786880,'layers':10,'experts_per_layer':10,
              'scanned_records':len(records),'tile_bytes':TILE,
              'roundtrip_verified_tiles':sum(m['tiles'] for r in records for m in r['matrices']),
              'excluded_intra_core_gap_bytes':ignored_gap_bytes,
              'totals':sizes,'records':records,
              'limits':['No console execution, no FPGA change, no RSP decoder or throughput claim.',
                        'All scales/norms preserved; only code spans compressed.',
                        'Tile indexes,16-byte payload padding and64-byte index/codebook alignment are counted.',
                        'zlib is a host size-feasibility screen, not an RSP-suitable implementation or a universal compression bound.',
                        '3-bit escape sizes and memoryless entropy are analytic, not encoded/roundtrip-tested codecs.',
                        'Uniform-expert means are not observed route frequencies; worst_route sums per-layer maxima.',
                        'No cross-matrix dictionaries or core4 USB-gap zeros are credited.']}
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
