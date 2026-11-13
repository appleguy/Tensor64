#!/usr/bin/env python3
"""Verify existing lane-local build/replay pins and linked memory projection."""
import hashlib
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def static_end(p):
    data=p.read_bytes()
    h=struct.unpack_from('>16sHHIIIIIHHHHHH',data)
    assert h[0][:6]==b'\x7fELF\x01\x02'
    sections=[struct.unpack_from('>IIIIIIIIII',data,h[6]+i*h[11]) for i in range(h[12])]
    return max(s[3]+s[5] for s in sections if s[2]&2 and 0x80000000<=s[3]<0x80800000)

def main():
    lock=json.loads((HERE/'BUILD_LOCK.json').read_text())
    assert lock['stager_sha256']==sha(HERE/'stage_schedule.py')
    ends={}
    for arm,item in lock['arms'].items():
        root=HERE/item['build']
        assert root.resolve().is_relative_to(HERE)
        assert sha(root/'x5v6_g5l2.z64')==item['rom_sha256'], arm
        for name,value in item['compiled_source_sha256'].items():
            assert sha(root/'source/benchmarks/n64/e2e_decoder_v1'/name)==value, name
        ends[arm]=static_end(root/'build/obj/e2e_decoder_v1.elf')
    assert sha(HERE/'off-reference.z64')==lock['arms']['A']['rom_sha256']
    replays={}
    for name in ('host-off-t75.txt','host-on-t75.txt'):
        p=HERE/name
        assert sha(p)==lock['expected_t75_sha256'], name
        rows=len(p.read_text().splitlines())
        assert rows==128
        replays[name]={'rows':rows,'sha256':sha(p)}
    memory=lock['memory']
    linked_delta=ends['B']-ends['A']
    assert linked_delta==memory['extra_linked_extent_bytes']
    expected=memory['baseline_physical_highwater_bytes']+memory['extra_ring_bytes']+linked_delta
    assert expected==memory['projected_highwater_bytes']<lock['rdram_limit_bytes']
    result={'default_off_byte_identical':True,'host_replays':replays,
            'ring_delta_bytes':memory['extra_ring_bytes'],'linked_extent_delta_bytes':linked_delta,
            'projected_highwater_bytes':expected,'projected_hard_margin_bytes':lock['rdram_limit_bytes']-expected,
            'physical_console':'NOT RUN','memory_projection_is_measurement':False}
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
