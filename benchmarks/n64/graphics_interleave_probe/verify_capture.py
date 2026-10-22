#!/usr/bin/env python3
"""Strict physical T64GFX capture verifier with exact per-case pixel + PI oracles.

Never confuses synthetic unit tests with actual physical console measurements.
No raw log overwrites: --json destination must not already exist.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import re
import sys
import zlib

HERE=pathlib.Path(__file__).resolve().parent
SIM_DIR=(HERE/'../../../codesign/graphics_interleave_v1').resolve()
sys.path.insert(0,str(SIM_DIR))
from verify_graphics_interleave_capture import verify as structural_verify


def verify(text:str,expected:dict,predictions:dict) -> dict:
    if expected['frozen_sim_sha256']!='a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545':
        raise ValueError('unexpected frozen prediction SHA')
    if len(expected['cases'])!=18:
        raise ValueError('expected case matrix drift')
    # Original Phase-1 verifier intentionally rejects *all* unknown T64GFX
    # types. In Phase-2, MAP and PI_SOURCE are additional audited metadata.
    structural=''.join(line for line in text.splitlines(keepends=True)
                       if line.startswith(('T64GFX,START,','T64GFX,CASE,',
                                           'T64GFX,DONE,','T64GFX,ERROR,')))
    base=structural_verify(structural,predictions,reps=expected['reps'])
    records={}
    start=None
    pi_meta=None
    memory_map=None
    vi_meta=None
    for line in text.splitlines():
        if not line.startswith('T64GFX,'):continue
        typ=line.split(',',2)[1]
        props={}
        for f in line.split(',')[2:]:
            if '=' not in f:raise ValueError('bad field '+typ)
            k,v=f.split('=',1)
            if k in props:raise ValueError('duplicate field '+k)
            props[k]=v
        if typ=='START':
            if start is not None:raise ValueError('duplicate START')
            start=props
        elif typ=='MAP':
            if memory_map is not None:raise ValueError('duplicate MAP')
            memory_map=props
        elif typ=='VI':
            if vi_meta is not None:raise ValueError('duplicate VI snapshot')
            vi_meta=props
        elif typ=='PI_SOURCE':
            if pi_meta is not None:raise ValueError('duplicate PI_SOURCE')
            pi_meta=props
        elif typ=='CASE':
            i=int(props['id']);rep=int(props['rep']);e=expected['cases'][i]
            if props['write_crc32'].lower()!=e['write_crc32'] or props['fb_crc32'].lower()!=e['fb_crc32']:
                raise ValueError(f'case {i}/{rep} framebuffer/write pixels mismatch')
            if props.get('pi_crc32','').lower()!=e['pi_crc32']:
                raise ValueError(f'case {i}/{rep} PI DMA bytes mismatch')
            if i!=e['id'] or e['variant']!=props['variant'] or e['placement']!=props['placement']:
                raise ValueError('frozen case mismatch')
            records[(i,rep)]=props
    if vi_meta is None:raise ValueError('missing complete VI timing snapshot')
    if set(vi_meta)!=set(expected['vi_ntsc_240p_expected'])|{'v_current'}:
        raise ValueError('incomplete/unexpected VI register set')
    for k,v in expected['vi_ntsc_240p_expected'].items():
        if vi_meta.get(k,'').lower()!=v:
            raise ValueError('VI %s differs from installed-libdragon CDB3 preset: got %r wanted %r'%(k,vi_meta.get(k),v))
    current=vi_meta['v_current']
    if not re.fullmatch('[0-9a-fA-F]{8}',current) or int(current,16)>0x20d:
        raise ValueError('VI V_CURRENT outside NTSC progressive half-line range')
    if start is None or start.get('freeze')!='a90e5385':
        raise ValueError('START freeze ID missing/wrong')
    if pi_meta is None or pi_meta.get('expected_crc32','').lower()!=expected['pi_crc32']:
        raise ValueError('PI source CRC contract not confirmed')
    if int(pi_meta.get('bytes','-1'))!=expected['pi_bytes']:
        raise ValueError('PI source length drift')
    if memory_map is None:
        raise ValueError('memory layout manifest missing')
    heap=int(memory_map['heap'],16);stack=int(memory_map['stack'],16)
    if not(heap<0x80000 and stack>=0x7e0000):
        raise ValueError('unsafe RDRAM memory map')
    if len(records)!=90:raise ValueError('incomplete exact records')
    base['vi_registers']='PASS (13 fixed + dynamic v_current)'
    base['pixel_oracle']='PASS'
    base['pi_oracle']='PASS'
    base['expected_source']='generated expected_data.json; immutable frozen a90e5385'
    return base


def main():
    a=argparse.ArgumentParser()
    a.add_argument('capture',type=pathlib.Path)
    a.add_argument('--json',type=pathlib.Path)
    args=a.parse_args()
    try:
        data=json.loads((HERE/'expected_data.json').read_text())
        pred=json.loads((SIM_DIR/'predictions_frozen_v1.json').read_text())
        result=verify(args.capture.read_text(),data,pred)
        if args.json:
            with args.json.open('x') as f:f.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    except (ValueError,OSError,KeyError,IndexError) as e:
        print('STRICT FAIL:',e,file=sys.stderr)
        return 1
    print('STRICT PASS:',result['records'],'records, full-FB and PI exact CRC')
    return 0


if __name__=='__main__':raise SystemExit(main())
