#!/usr/bin/env python3
"""Seeded mutation gate with independently replayable counterexamples.

Each arithmetic/memory rewrite must fail actual execution/reference comparison.
Dependency mutations must exhibit the violated resource edge. No success is
counted solely because the input was labelled a mutant or a rewrite.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from machine import base, decode, execute
from target import incumbent, image, reg
from graph import static_check
from engines import Ares, References
from rsp_equiv import verify, difference
from tiles import tiles


def mutants(t,seed=2205,minimum=240):
    rng = random.Random(seed)
    categories = {k:[] for k in ('dropped_clamp','acc_slice','dmem_offset','element_selector','dependent_reorder','flag_clobber')}
    for j,w in enumerate(t.words):
        i = decode(w)
        if i.op=='vsar':
            for e in (8,9,10):
                if e!=i.e:
                    ws=t.words[:]; ws[j]=(w & ~(15<<21)) | e<<21
                    categories['acc_slice'].append((j,ws))
        if i.op in {'lqv','sqv','lhu'}:
            for delta in ((-6,-4,-2,2,4,6) if i.op=='lhu' else (-3,-2,-1,1,2,3)):
                mask = 65535 if i.op=='lhu' else 127
                ws=t.words[:]; ws[j]=(w & ~mask) | (((w & mask)+delta)&mask)
                categories['dmem_offset'].append((j,ws))
        if i.op=='addiu' and i.rt in {reg('t8'),reg('t5'),reg('t9')}:
            # Literal off-by-one-byte address mutations (VMEM immediates
            # themselves are encoded in units of sixteen bytes).
            for delta in (-1,1):
                ws=t.words[:]; ws[j]=(w & ~65535) | ((i.imm+delta)&65535)
                categories['dmem_offset'].append((j,ws))
        # Broadcast selectors on uniform constant vectors are equivalent.
        # Mutate only the 64 activation products, whose eight lanes vary.
        if i.op in {'vmudh','vmadh'} and 16<=i.rt<=23:
            for e in range(8,16):
                if e!=i.e:
                    ws=t.words[:]; ws[j]=(w & ~(15<<21)) | e<<21
                    categories['element_selector'].append((j,ws))
        if i.op in {'vadd','vsub'}:
            # Delete the complete saturating operation, retaining instruction
            # slots/branch target. This is a dropped clamp+arithmetic operation,
            # not a claim that wrapping and clamping differ for every ABI input.
            ws=t.words[:]; ws[j]=0
            categories['dropped_clamp'].append((j,ws))
        if i.op in {'vaddc','vsubc'}:
            for rt in (0,10,11,12,13,14,15,24,25):
                ws=t.words[:]; ws.insert(j+1,base.cop('ctc2',rt,0))
                # Keep the backward branch aimed at node zero after insertion.
                b=len(ws)-2; ws[b]=(ws[b]&~65535) | ((-b-1)&65535)
                categories['flag_clobber'].append((j,ws))
    for j in range(len(t.words)-3):
        ws=t.words[:]; ws[j],ws[j+1]=ws[j+1],ws[j]
        st=static_check(t,ws)
        if not st['pass'] and st['kind']=='permutation':
            resources=st.get('edge',{}).get('resources',[])
            consumes = any(r.startswith(('RAW:v','WAR:v','RAW:VCO')) for r in resources)
            consumes |= decode(t.words[j+1]).op=='vsar' and any(r.startswith('RAW:ACC') for r in resources)
            if consumes: categories['dependent_reorder'].append((j,ws))
    for values in categories.values(): rng.shuffle(values)
    # Finite categories (e.g. VSAR) need not each have forty members. Round
    # robin then consume remaining pools; all candidate encodings are distinct.
    seen=set(); selected=[]
    while len(selected)<minimum:
        progress=False
        for kind,pool in categories.items():
            while pool:
                site,ws=pool.pop()
                key=tuple(ws)
                if key in seen: continue
                seen.add(key); selected.append((kind,site,ws)); progress=True; break
            if len(selected)>=minimum: break
        if not progress: raise RuntimeError('insufficient distinct mutations')
    return selected


def gate(ares,refs,seed=2205,count=240):
    t=incumbent()
    rows=[]; totals={}; failed=0
    for index,(kind,site,ws) in enumerate(mutants(t,seed,count)):
        verdict=verify(t,ws,ares,refs,seed=1996,count=8)
        # A rewrite that passes dynamics has not demonstrated a wrong variant.
        reason=verdict['reason']
        valid = (kind=='dependent_reorder' and reason=='dependency order violated') or (
            kind!='dependent_reorder' and reason in {'reference DMEM mismatch','live-out mismatch','ACC/flag live-out mismatch','execution/reference failure'})
        # Both engines must execute the exact witness (also for invalid static
        # schedules) to exclude an interpreter-only explanation.
        witness=next((tile for tile in tiles(1996,8) if tile.label==verdict.get('tile')),None)
        if witness is None and kind=='dependent_reorder':
            for tile in tiles(1996,8):
                initial=tile.initial('batch')
                try:
                    py,emu=execute(image(t,ws),initial),ares.execute(image(t,ws),initial)
                except ValueError: continue
                if difference(py,emu): valid=False; reason='engine disagreement'; break
                if py.dmem!=tile.expected('batch'):
                    witness=tile; break
            if witness is None: valid=False; reason='no behavioral counterexample in witness corpus'
        if witness is not None:
            try:
                py,emu=execute(image(t,ws),witness.initial('batch')),ares.execute(image(t,ws),witness.initial('batch'))
                if difference(py,emu): valid=False; reason='engine disagreement'
            except ValueError:
                # Malformed addresses/control are rejected explicitly. Most
                # generated memory variants remain aligned and get byte proofs.
                valid=False; reason='witness not executable on both engines'
        rows.append({'id':f'M{index+1:03}','category':kind,'site':site,'words':ws,
                     'rejected':not verdict['pass'],'valid_wrong_variant':valid,
                     'reason':reason,'tile':witness.label if witness else verdict.get('tile'),
                     'detail':{k:v for k,v in verdict.items() if k in {'byte_offset','actual','expected','resource','static','detail'} }})
        totals[kind]=totals.get(kind,0)+1
        if not valid: failed+=1
    return {'schema':'rsp-equiv-mutations/v1','seed':seed,'generated':len(rows),
            'valid_rejections':len(rows)-failed,'misses_or_invalid_variants':failed,
            'pass':failed==0 and len(rows)>=200,'categories':totals,'mutations':rows}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--ares',required=True); ap.add_argument('--references',required=True)
    ap.add_argument('--seed',type=int,default=2205); ap.add_argument('--count',type=int,default=240)
    ap.add_argument('--out',required=True); args=ap.parse_args()
    report=gate(Ares(args.ares),References(args.references),args.seed,args.count)
    Path(args.out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='mutations'}))
    raise SystemExit(0 if report['pass'] else 1)
