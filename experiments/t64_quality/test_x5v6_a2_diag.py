"""Host-only acceptance for the opt-in A2 diagnostic instrument builder."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from scripts import build_x5v6_a2_diag as diag
from scripts import build_heldout_x5_v6 as prod
from scripts.compare_x5v6_a2_diag import analyze

def test_staged_main_diag_is_a_separate_opt_in():
    assert 'scripts/build_x5v6_a2_diag.py' not in prod.SCRIPT_FILES
    assert 'ring_steady' not in prod.CASES
    source=diag.main_diag(vi_off=False,a2=True).decode()
    assert source.index('{"ring_steady"') < source.index('{"p5_steady"')
    assert 'X5_A2_STAGE' in source and 'X5_A2_SLOT' in source
    assert 'x5v6_a2_diag_expected.h' in source
    assert source.split('int main(void)',1)[1].lstrip().startswith('{\n    t64_crash_recovery_install();')
    assert prod.staged_main_bytes(vi_off=False,a2=True).decode().find('ring_steady')==-1

def test_comparator_detects_first_layer_stage_and_bank_corruption():
    host='\n'.join(f'HOST,X5_A2_STAGE,pos={p},layer={l},loop={r},stage={s},xcrc=abcd0000'
                   for p in (124,125) for l in range(10) for r in range(2) for s in range(4))
    guest='\n'.join(line.replace('HOST','T64BENCH',1).replace('xcrc=abcd0000','xcrc=abcd0001')
                    if 'pos=125,layer=3,loop=0,stage=1,' in line else line.replace('HOST','T64BENCH',1)
                    for line in host.splitlines())
    guest+='\n'+'\n'.join(f'T64BENCH,X5_A2_SLOT,case=p5_steady,pos={p},layer={l},seen=1,route=0,shared=12345678,expected_shared=12345678,expert=87654321,expected_expert=87654321'
                             for p in (124,125) for l in range(10))
    result=analyze(guest,host,'p5_steady')
    assert result['first_stage_mismatch']['key']==(125,3,0,1)
    assert result['stage_mismatch_count']==1
    assert result['slot_count']==20
    assert result['status']=='DIAGNOSTIC_MISMATCH_OR_INCOMPLETE'
    fixed=guest.replace('pos=125,layer=3,loop=0,stage=1,xcrc=abcd0001',
                        'pos=125,layer=3,loop=0,stage=1,xcrc=abcd0000')
    result=analyze(fixed,host,'p5_steady')
    assert result['status']=='PASS'
    corrupt=fixed.replace('pos=125,layer=7,seen=1,route=0,shared=12345678',
                           'pos=125,layer=7,seen=1,route=0,shared=12345679')
    assert [(r['pos'],r['layer']) for r in analyze(corrupt,host,'p5_steady')['slot_mismatches']]==[(125,7)]
