#!/usr/bin/env python3
"""Check independent cart, RDRAM and SD spaces of the physical G3 control."""
import hashlib
import json
import re
import sys
from pathlib import Path
from inventory import BASE, LIMIT, inventory
from rdram import capture

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'benchmarks/n64/g3_champ16k_runtime_v1'))
from configure_sol11 import validate_extents


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while data := f.read(1024*1024): h.update(data)
    return h.hexdigest()


def sd_windows(layout, bank_bytes, card_first, card_last):
    """Partition logical bank in table order, validate its physical extents."""
    rows, per, stride, sec = (layout[k] for k in ('rows_per_table', 'per_sector', 'stride', 'sector_bytes'))
    if sec != 512 or per != 15 or stride != 34 or per*stride > sec or len(rows) != 8:
        raise ValueError('unsupported bank packing')
    if any(type(n) is not int or n <= 0 for n in rows): raise ValueError('bad row counts')
    sizes = [(n+per-1)//per for n in rows]
    sectors = sum(sizes)
    if sectors != layout['sectors_needed'] or sectors*sec != bank_bytes:
        raise ValueError('bank extent or length mismatch')
    extents = validate_extents(layout['sector_extents'], sectors)
    if any(start < card_first or start+count-1 > card_last for start,count in extents):
        raise ValueError('extent outside SD card')
    if max(start+count-1 for start,count in extents) != layout['last_lba']:
        raise ValueError('last LBA mismatch')
    windows, pos = [], 0
    for i, count in enumerate(sizes):
        remaining, logical = count, pos
        spans = []
        base = 0
        for start,n in extents:
            lo, hi = max(logical, base), min(pos+count, base+n)
            if lo < hi: spans.append(dict(lba=start+lo-base, sectors=hi-lo)); remaining -= hi-lo
            base += n
        if remaining: raise ValueError('unmapped table sector')
        windows.append(dict(table=i, rows=rows[i], logical_sector=pos, sectors=count, physical_spans=spans))
        pos += count
    return windows


def validate_cart_windows(sections, windows):
    table = {s['id']: s for s in sections}
    if len(table) != len(sections): raise ValueError('duplicate cart asset')
    for w in windows:
        if w['asset'] not in table: raise ValueError('missing cart read asset')
        offset, length, count, stride = (w[k] for k in ('offset','length','count','stride'))
        if min(offset, length, count, stride) < 0 or length == 0 or count == 0:
            raise ValueError('invalid cart read window')
        if offset + (count-1)*stride + length > table[w['asset']]['size']:
            raise ValueError('cart read outside asset')


def check(build, run):
    cart = inventory(build/'x5v6_g5l2.z64', build/'manifest.json')
    ram = capture(build, run)
    manifest = json.loads((build/'manifest.json').read_text())
    bank = BASE/'exp-e1/sol11_bank.bin'
    if bank.stat().st_size != cart['external_sd_bank']['bytes'] or digest_file(bank) != cart['external_sd_bank']['sha256']:
        raise ValueError('SD bank bytes do not match trained export')
    telemetry = (run/'telemetry.txt').read_text()
    match = re.findall(r'^T64BENCH,SD_GEOMETRY,.*?first_lba=(\d+),last_lba=(\d+)', telemetry, re.M)
    if len(match) != 1: raise ValueError('SD geometry missing')
    first, last = map(int, match[0])
    inputs = json.loads((run/'inputs.json').read_text())
    extents = manifest['engram_layout']['sector_extents']
    if (inputs['bank_sha256'] != cart['external_sd_bank']['sha256'] or
        inputs['bank_bytes'] != bank.stat().st_size or inputs['extents'] != extents or
        json.loads((BASE/'bank_extents.json').read_text()) != extents):
        raise ValueError('capture SD bank/extent binding mismatch')
    windows = sd_windows(manifest['engram_layout'], bank.stat().st_size, first, last)
    timings = [int(x) for x in re.findall(r'^T64BENCH,G3_SUSTAINED_TOKEN,.*?sd_job_ticks=(\d+)', telemetry, re.M)]
    if len(timings) != 128: raise ValueError('expected 128 physical SD job timings')
    # Confirm every manifest file extent is exactly the byte sequence that the
    # builder staged, not simply a plausible interval inside the ROM.
    staged = build/'build/obj/fsroot'
    for section in cart['sections']:
        if section['id'].endswith('.bin'):
            p = staged/section['id']
            if p.stat().st_size != section['size'] or digest_file(p) != section['sha256']:
                raise ValueError('staged asset differs from ROM: '+section['id'])
    sections = {s['id']:s for s in cart['sections']}
    if sections['g3_rows.bin']['size'] != 16384*272 or sections['z3_head.bin']['size'] != 1089792:
        raise ValueError('row or head read window out of asset')
    read_windows = [dict(asset='g3_rows.bin', offset=0, length=272, count=16384, stride=272,
                         source='guest_binding.h:g3_load_input_row'),
                    dict(asset='z3_head.bin', offset=0, length=sections['z3_head.bin']['size'], count=1, stride=0,
                         source='guest_binding.h:g3_setup load_asset')]
    read_windows.extend(dict(asset=s['id'], offset=0, length=s['size'], count=1, stride=0,
                             source='manifest asset bound; not a claim of one whole-file DMA')
                        for s in cart['sections'] if s['id'].endswith('.bin'))
    validate_cart_windows(cart['sections'], read_windows)
    return dict(schema='t64-g3-three-space-v1',
        cart=dict(base_address=0x10000000, bytes=cart['rom_bytes'], capacity=LIMIT,
                  sections=cart['sections'], solver_status=cart['fixed_asset_solver_status'],
                  read_windows=read_windows),
        rdram=ram,
        sd=dict(bank_sha256=cart['external_sd_bank']['sha256'], bank_bytes=bank.stat().st_size,
                card_first_lba=first, card_last_lba=last, table_windows=windows,
                extents=manifest['engram_layout']['sector_extents'], sector_bytes=512,
                reads_per_token=manifest['engram_layout']['lookups'],
                sd_job_ticks_mean=sum(timings)/len(timings), sample_tokens=len(timings),
                sd_job_ms_mean=sum(timings)/len(timings)*1000/46875000,
                timing_note='B1 measured SD job duration, included in total token anchor; not additive'),
        cross_space_note='Physical cart image and trained SD bank occupy independent media; RAM heap is aggregate; no 512 MB SDRAM banking assumed.',
        candidates=cart['candidate_relaxed_lower_bounds'], limitations=cart['limitations'])

if __name__ == '__main__':
    print(json.dumps(check(BASE/'build-phys/g5l2', BASE/'resab-B1'), indent=2))
