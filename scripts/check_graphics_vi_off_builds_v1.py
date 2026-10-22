#!/usr/bin/env python3
"""Compare frozen SOL10 expected outputs with an opt-in CDB3 VI-off build.

HOST-only. Never invokes the N64, SC64, network, or model generator.
ROM binary comparisons are reported without claiming equality. Same
expected bytes and same source assets are necessary but do not prove ROM
instruction bytes identical to the historical build.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

def sha(p:Path):return hashlib.sha256(p.read_bytes()).hexdigest()

def check(legacy:Path, off_standin:Path, off_real:Path, on_real:Path)->dict:
    configs=[('g3l2',legacy/'builds_standin_v2/g3l2',off_standin/'g3l2'),
             ('g4l2',legacy/'builds_standin_v2/g4l2',off_standin/'g4l2'),
             ('g5l2',legacy/'builds_real_g5l2_v1/g5l2',off_real/'g5l2')]
    out=[]
    for n,original,new in configs:
        exp=original/'expected.json'; exp_new=new/'expected.json'
        if exp.read_bytes()!=exp_new.read_bytes():raise ValueError(n+' expected.json changed')
        src0=original/'build/obj/fsroot';src1=new/'build/obj/fsroot'
        assets=list(src0.glob('*'))
        assets_match=all((src1/a.name).is_file() and (src1/a.name).read_bytes()==a.read_bytes() for a in assets if a.is_file())
        if not assets_match:raise ValueError(n+' original staged model asset bytes changed')
        rom_a=original/f'x5v6_{n}.z64';rom_b=new/f'x5v6_{n}.z64'
        out.append({'shape':n,'expected_sha256':sha(exp_new),'legacy_rom_sha256':sha(rom_a),
                    'rebuilt_default_off_rom_sha256':sha(rom_b),
                    'rom_exactly_equal':rom_a.read_bytes()==rom_b.read_bytes(),
                    'asset_bytes_exactly_equal':True,'expected_bytes_exactly_equal':True})
    a=off_real/'g5l2';b=on_real/'g5l2'
    if (a/'expected.json').read_bytes()!=(b/'expected.json').read_bytes():
        raise ValueError('g5l2 opt-in expected.json changed')
    manifest=json.loads((b/'manifest.json').read_text())
    p=manifest.get('vi_off')
    if not p or p['frozen_sim_sha256']!='a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545':
        raise ValueError('VI off build missing freeze pointer')
    return {'schema':'t64_vi_off_build_host_v1','status':'passed',
            'evidence':'HOST-build, NOT MEASURED-PHYS','legacy_compares':out,
            'on_rom_sha256':sha(b/'x5v6_g5l2.z64'),
            'on_expected_sha256':sha(b/'expected.json'),
            'off_rom_sha256':sha(a/'x5v6_g5l2.z64'),
            'optin':p,
            'warning':'Legacy ROM binaries differ beyond build-ID offsets despite identical staged assets and expected.json; do not assert ROM byte identity.'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--legacy',type=Path,required=True)
    ap.add_argument('--off-standin',type=Path,required=True)
    ap.add_argument('--off-real',type=Path,required=True)
    ap.add_argument('--on-real',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    doc=check(a.legacy,a.off_standin,a.off_real,a.on_real)
    with a.out.open('x') as f:json.dump(doc,f,indent=2,sort_keys=True);f.write('\n')
    print('PASS: 3/3 default-off expected.json and model assets exact, 1/1 ON-vs-OFF expected exact')
    for x in doc['legacy_compares']:print(x)
    print('ON ROM SHA',doc['on_rom_sha256'])
    print(doc['warning'])
if __name__=='__main__':main()
