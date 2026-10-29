"""HOST synthetic protocol tests; never guest execution or PHYS timing."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import uuid
import zlib
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gen_probe import build_spec, canonical, order, roles
from verify_capture import verify
from freeze_predictions import encode_instruction


@pytest.fixture
def fixture():
    spec=build_spec()
    audit=dict(kernels={name:dict(address=0x80010400+i*4096) for i,name in enumerate(spec['kernels'])},data_address=0x80300000)
    build=dict(build_id='synthetic-only',case_sha256=hashlib.sha256(canonical(spec)).hexdigest(),audit=audit,
               rom_sha256='a'*64,rom_size=8192,prereg_sha256='b'*64,prereg_commit='c'*40,prereg_commit_time_unix=1)
    start=f'T64CPU,START,schema={spec["schema"]},build=synthetic-only,case_sha={build["case_sha256"]},seed={spec["seed"]},reps=7,cases={len(spec["cases"])},prid=00000022,memory=8388608,vi_off=1,pi=64:18:7:3,pi_end=64:18:7:3\n'
    lines=[start]
    seq=0
    for rep in range(spec['reps']):
        for ci in order(rep,len(spec['cases'])):
            c=spec['cases'][ci]
            for role in roles(rep,ci):
                # Exercise modular Count wrap on every row.
                begin=0xfffffff0; ticks=100+(role=='case')*10; end=(begin+ticks)&0xffffffff
                pc=audit['kernels'][c[role]]['address']; data=audit['data_address']
                if c['code']=='uncached': pc=(pc&0x1fffffff)|0xa0000000
                if c['data']=='uncached': data=(data&0x1fffffff)|0xa0000000
                lines.append(f'T64CPU,SAMPLE,seq={seq},rep={rep},case={ci},role={role},start={begin},end={end},ticks={ticks},value={spec["kernels"][c[role]]["expected"]},status=1,pc={pc:08x},data={data:08x}\n')
                seq+=1
    crc=zlib.crc32(''.join(lines).encode())
    lines.append(f'T64CPU,DONE,samples={seq},errors=0,crc32={crc:08x}\n')
    return ''.join(lines).encode(),spec,build


def test_valid_wrap_and_paired_reduction(fixture):
    raw,spec,build=fixture
    result=verify(raw,spec,build)
    assert result['samples']==1848 and result['evidence'].startswith('HOST')
    assert all(r['median_delta_count_ticks']==10 for r in result['cases'])


@pytest.mark.parametrize('old,new',[(b'status=1',b'status=0'),(b'ticks=100',b'ticks=101'),
    (b'rep=0',b'rep=1'),(b'case=0,',b'case=999,'),(b'role=null',b'role=case'),
    (b'vi_off=1',b'vi_off=0'),(b'pi_end=64',b'pi_end=65'),(b'errors=0',b'errors=1'),
    (b'start=4294967280',b'start=4294967296'),(b'value=7,',b'value=8,'),
    (b'case_sha=',b'case_sha=broken'),(b'build=synthetic-only',b'build=other')])
def test_bad_capture_rejected(fixture,old,new):
    raw,spec,build=fixture
    assert old in raw
    with pytest.raises(ValueError): verify(raw.replace(old,new,1),spec,build)


def test_duplicate_missing_and_interleaved(fixture):
    raw,spec,build=fixture
    lines=raw.splitlines(keepends=True)
    for changed in (lines[:2]+lines[1:], lines[:2]+lines[3:], lines[:2]+[b'[Debug]: noise\n']+lines[2:]):
        with pytest.raises(ValueError): verify(b''.join(changed),spec,build)


def test_crc_and_truncation(fixture):
    raw,spec,build=fixture
    with pytest.raises(ValueError): verify(raw[:-1],spec,build)
    with pytest.raises(ValueError): verify(raw.replace(b'prid=00000022',b'prid=00000010'),spec,build)


def test_manifest_mutation(fixture):
    raw,spec,build=fixture
    changed=copy.deepcopy(spec); changed['seed']+=1
    with pytest.raises(ValueError): verify(raw,changed,build)


def run_receipt(raw,build,session):
    return dict(schema='t64_cpu_pipeline_ident_run_v1',status='complete',started_utc='2026-10-29T16:00:00Z',
        finished_utc='2026-10-29T16:01:00Z',runner_session_id=str(session),capture_sha256=hashlib.sha256(raw).hexdigest(),
        capture_size_bytes=len(raw),rom_sha256=build['rom_sha256'],rom_size=build['rom_size'],readback_sha256=build['rom_sha256'],
        byte_for_byte_match=True,passive_listener=True,shared_lock_path='/tmp/tensor64-sc64-supervisor.lock',
        console_identity='synthetic NTSC',cart_identity='synthetic SC64',boot_state='synthetic only',helpers_sha256={'runner':'d'*64},
        build_receipt_sha256=hashlib.sha256(canonical(build)).hexdigest(),prereg_sha256=build['prereg_sha256'],prereg_commit=build['prereg_commit'])


def test_runner_binding_is_required_for_phys(fixture):
    raw,spec,build=fixture; session=uuid.uuid4()
    bound=f'T64RUNNER,SESSION,id={session}\n'.encode()+raw
    run=run_receipt(bound,build,session)
    assert verify(bound,spec,build,run)['evidence'].startswith('PHYS')  # synthetic receipt, not an actual run
    for key,value in [('byte_for_byte_match',False),('passive_listener',False),('capture_sha256','e'*64),
                      ('readback_sha256','e'*64),('runner_session_id',str(uuid.uuid4())),('prereg_commit','e'*40),
                      ('shared_lock_path','different'),('started_utc','1970-01-01T00:00:00Z')]:
        invalid=dict(run); invalid[key]=value
        with pytest.raises(ValueError): verify(bound,spec,build,invalid)


def test_independent_encoding_known_words():
    assert encode_instruction('lw $t0,0($a1)',0,[])==0x8ca80000
    assert encode_instruction('dmult $t0,$t1',0,[])==0x0109001c
    assert encode_instruction('ddiv $zero,$t0,$t1',0,[])==0x0109001e
    assert encode_instruction('mflo $v0',0,[])==0x00001012
    assert encode_instruction('bne $a2,$zero,1f',0,['bne $a2,$zero,1f','nop','nop','1: nop'])==0x14c00002


def test_seed_order_and_nulls():
    spec=build_spec()
    assert spec['seed']==0x19043064 and spec['reps']==7 and len(spec['cases'])==132
    assert len(set(tuple(order(r,132)) for r in range(7)))==7
    for r in range(7):
        assert sorted(order(r,132))==list(range(132))
        assert {roles(r,i) for i in range(132)}=={('case','null'),('null','case')}


def test_no_cp0_writes_or_timing_mmio_in_guest():
    # Security/property check across authored guest source: Count/PRId reads
    # only; fixed PI readback/VI control are the only direct MMIO accesses.
    probe=Path(__file__).resolve().parent
    measure=(probe/'measure.S').read_text().lower()
    main=(probe/'main.c').read_text().lower()
    assert 'mtc0' not in measure+main
    assert '0xa470' not in main and '0xa3f' not in main
    assert 't64_crash_recovery_install();' in main
