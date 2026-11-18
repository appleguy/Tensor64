#!/usr/bin/env python3
"""Computed RDRAM fixed costs for the Falcon H1 console ROMs.

Reads an RDRAM-linked N64 ELF (big- or little-endian) and derives the loaded
image spans: code, rodata, data and BSS.  The stack/framebuffer/RSP reserves
are policy inputs, not ELF sections; they live beside the committed snapshot.

The snapshot JSON is used when no ELF is available (plain host checkout).
Everything here is a COMPUTED layout, not a physical measurement.
"""
import argparse
import json
import struct
from pathlib import Path

BASE = 0x80000000
RDRAM_END = 0x80800000
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT = HERE / 'falcon_fixed_costs.json'
# t64-falcon-sdpi owns build/falcon_sd; the FP32 ROM is the fallback source.
ELF_CANDIDATES = ('build/falcon_sd/*.elf',
                  'benchmarks/n64/falcon_fp32_rom/build/*.elf')

SHF_ALLOC, SHF_EXECINSTR = 0x2, 0x4
CODE_SECTIONS = ('.intvectors', '.text', '.eh_frame')


def _sections(path):
    data = Path(path).read_bytes()
    if data[:4] != b'\x7fELF' or data[4] != 1:
        raise ValueError('not a 32-bit ELF: ' + str(path))
    endian = '>' if data[5] == 2 else '<'
    shoff = struct.unpack_from(endian + 'I', data, 0x20)[0]
    shentsize = struct.unpack_from(endian + 'H', data, 0x2e)[0]
    shnum = struct.unpack_from(endian + 'H', data, 0x30)[0]
    shstrndx = struct.unpack_from(endian + 'H', data, 0x32)[0]
    if not shoff or not shnum or shentsize < 40:
        raise ValueError('ELF has no section headers: ' + str(path))
    headers = [struct.unpack_from(endian + '10I', data, shoff + i * shentsize)
               for i in range(shnum)]
    strtab = headers[shstrndx][4]

    def name(offset):
        return data[strtab + offset:data.index(b'\0', strtab + offset)].decode()

    return [{'name': name(h[0]), 'flags': h[2], 'addr': h[3], 'size': h[5]}
            for h in headers if h[2] & SHF_ALLOC and h[5]]


def read_elf(path):
    """Return contiguous image spans as byte counts plus the raw section list."""
    alloc = [s for s in _sections(path) if BASE <= s['addr'] < RDRAM_END]
    if not alloc:
        raise ValueError('no RDRAM sections in ' + str(path))
    for s in alloc:
        if s['addr'] + s['size'] > RDRAM_END:
            raise ValueError(s['name'] + ': section crosses RDRAM end')
    by_name = {s['name']: s for s in alloc}
    if '.data' not in by_name or not ({'.bss', '.sbss'} & set(by_name)):
        raise ValueError('ELF lacks data/bss sections: ' + str(path))
    code_end = max(s['addr'] + s['size'] for s in alloc
                   if s['name'] in CODE_SECTIONS or s['flags'] & SHF_EXECINSTR)
    data_start = by_name['.data']['addr']
    bss_start = min(by_name[n]['addr'] for n in ('.sbss', '.bss') if n in by_name)
    image_end = max(s['addr'] + s['size'] for s in alloc)
    if not BASE <= code_end <= data_start <= bss_start < image_end:
        raise ValueError('non-monotonic ELF spans: ' + str(path))
    # rodata includes .rodata, .MIPS.abiflags, .ctors and any alignment padding
    # between the last code byte and the first data byte.
    return {'code': code_end - BASE,
            'rodata': data_start - code_end,
            'data': bss_start - data_start,
            'bss': image_end - bss_start,
            'image_end': image_end}, alloc


def load(path=None):
    """Fixed costs from an explicit ELF/JSON, an in-tree ELF, or the snapshot."""
    policy = json.loads(SNAPSHOT.read_text())
    if path is not None:
        chosen = Path(path)
        if chosen.suffix == '.json':
            doc = json.loads(chosen.read_text())
            policy = {**policy, **doc}
            return {**policy, 'provenance': doc.get('source', str(chosen))}
    else:
        for pattern in ELF_CANDIDATES:
            found = sorted(ROOT.glob(pattern))
            if found:
                chosen = found[-1]
                break
        else:
            return {**policy, 'provenance': policy['source']}
    components, alloc = read_elf(chosen)
    merged = {**policy, 'components': components,
              'provenance': 'ELF ' + str(chosen) + ' (image ends at 0x%08x)' %
                            components['image_end']}
    return merged


def total_bytes(costs):
    return sum(costs['components'][k] for k in ('code', 'rodata', 'data', 'bss')) \
        + costs['stack_bytes'] + costs['framebuffer_bytes'] + costs['rsp_buffers_bytes']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--elf', type=Path)
    args = p.parse_args()
    costs = load(args.elf)
    print(json.dumps(costs, indent=2))
    print('fixed total bytes:', total_bytes(costs))


if __name__ == '__main__':
    main()
