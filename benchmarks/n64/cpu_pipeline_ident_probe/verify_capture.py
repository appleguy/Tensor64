"""HOST strict offline verifier; never opens a console or starts a listener.

Without a runner receipt the result remains UNBOUND, including synthetic tests.
A future Lead-owned runner supplies the receipt contract documented in README.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import uuid
import zlib

from gen_probe import SCHEMA, canonical, order, roles


def sha(data): return hashlib.sha256(data).hexdigest()


def parse(line, kind, names):
    prefix=f'T64CPU,{kind},'
    if not line.startswith(prefix): raise ValueError('unexpected record kind/order')
    pairs=[s.split('=',1) for s in line[len(prefix):].strip('\n').split(',')]
    if any(len(p)!=2 for p in pairs): raise ValueError('malformed fields')
    result=dict(pairs)
    if len(result)!=len(pairs) or set(result)!=set(names.split()): raise ValueError('missing/extra/duplicate fields')
    return result


def u32(value,base=10):
    if not re.fullmatch('[0-9]+' if base==10 else '[0-9a-f]{8}',value): raise ValueError('invalid unsigned value')
    n=int(value,base)
    if not 0<=n<=0xffffffff: raise ValueError('unsigned overflow')
    return n


def verify(raw,spec,build,run=None):
    if spec['schema']!=SCHEMA or sha(canonical(spec))!=build['case_sha256']: raise ValueError('case-list binding')
    text=raw.decode('utf-8',errors='strict')
    lines=text.splitlines(keepends=True)
    selected=[line for line in lines if line.startswith('T64CPU,')]
    if not selected or any(not s.endswith('\n') or '\r' in s for s in selected): raise ValueError('truncated/noncanonical records')
    # No interleaved logging or duplicate trailers within the checked transcript.
    first,last=lines.index(selected[0]),lines.index(selected[-1])
    if lines[first:last+1]!=selected: raise ValueError('interleaved transcript')
    start=parse(selected[0],'START','schema build case_sha seed reps cases prid memory vi_off pi pi_end')
    if (start['schema']!=SCHEMA or start['build']!=build['build_id'] or start['case_sha']!=build['case_sha256']
            or u32(start['seed'])!=spec['seed'] or u32(start['reps'])!=spec['reps']
            or u32(start['cases'])!=len(spec['cases']) or u32(start['memory'])!=8388608
            or start['vi_off']!='1' or start['pi']!=start['pi_end']):
        raise ValueError('START/build/environment mismatch')
    u32(start['prid'],16)
    if not re.fullmatch(r'\d+:\d+:\d+:\d+',start['pi']): raise ValueError('bad PI readback')
    pi=list(map(int,start['pi'].split(':')))
    if any(x>limit for x,limit in zip(pi,[255,255,15,3])): raise ValueError('PI field range')
    expected=[(rep,ci,role) for rep in range(spec['reps']) for ci in order(rep,len(spec['cases'])) for role in roles(rep,ci)]
    if len(selected)!=len(expected)+2: raise ValueError('sample count/trailer mismatch')
    values={}; samples=[]
    for seq,(rep,ci,role) in enumerate(expected):
        r=parse(selected[seq+1],'SAMPLE','seq rep case role start end ticks value status pc data')
        c=spec['cases'][ci]
        if (u32(r['seq']),u32(r['rep']),u32(r['case']),r['role'])!=(seq,rep,ci,role): raise ValueError('missing/duplicate/reordered sample')
        begin,end,ticks=map(u32,(r['start'],r['end'],r['ticks']))
        if ticks!=(end-begin)&0xffffffff or not 0<ticks<0x40000000: raise ValueError('Count wrap/delta mismatch')
        kernel=spec['kernels'][c[role]]
        expected_pc=build['audit']['kernels'][c[role]]['address']
        data=build['audit']['data_address']
        if c['code']=='uncached': expected_pc=(expected_pc&0x1fffffff)|0xa0000000
        if c['data']=='uncached': data=(data&0x1fffffff)|0xa0000000
        if (u32(r['value'])!=kernel['expected'] or r['status']!='1'
                or u32(r['pc'],16)!=expected_pc or u32(r['data'],16)!=data):
            raise ValueError('oracle/status/address mismatch')
        values[rep,ci,role]=ticks
        samples.append(r)
    done=parse(selected[-1],'DONE','samples errors crc32')
    if u32(done['samples'])!=len(expected) or done['errors']!='0': raise ValueError('guest failure')
    transcript=''.join(selected[:-1]).encode()
    if u32(done['crc32'],16)!=zlib.crc32(transcript): raise ValueError('transcript CRC mismatch')
    if run is not None:
        required={'schema','status','started_utc','finished_utc','runner_session_id','capture_sha256','capture_size_bytes',
                  'rom_sha256','rom_size','readback_sha256','byte_for_byte_match','passive_listener','shared_lock_path',
                  'console_identity','cart_identity','boot_state','helpers_sha256','build_receipt_sha256',
                  'prereg_sha256','prereg_commit'}
        if not required<=set(run): raise ValueError('missing runner receipt fields')
        session=uuid.UUID(run['runner_session_id'])
        if session.version!=4 or lines[0]!=f'T64RUNNER,SESSION,id={session}\n': raise ValueError('session marker mismatch')
        if (run['schema']!='t64_cpu_pipeline_ident_run_v1' or run['status']!='complete'
                or run['capture_sha256']!=sha(raw) or run['capture_size_bytes']!=len(raw)
                or run['rom_sha256']!=build['rom_sha256'] or run['readback_sha256']!=build['rom_sha256']
                or run['rom_size']!=build['rom_size'] or run['byte_for_byte_match'] is not True
                or run['passive_listener'] is not True or run['shared_lock_path']!='/tmp/tensor64-sc64-supervisor.lock'
                or run['prereg_sha256']!=build['prereg_sha256'] or run['prereg_commit']!=build['prereg_commit']
                or run['build_receipt_sha256']!=sha(canonical(build))): raise ValueError('runner binding mismatch')
        for key in ('console_identity','cart_identity','boot_state'):
            if not isinstance(run[key],str) or not run[key].strip(): raise ValueError('missing apparatus record')
        if not run['helpers_sha256'] or any(not re.fullmatch('[0-9a-f]{64}',h) for h in run['helpers_sha256'].values()):
            raise ValueError('missing pinned helper hashes')
        begin=datetime.fromisoformat(run['started_utc'].replace('Z','+00:00'))
        finish=datetime.fromisoformat(run['finished_utc'].replace('Z','+00:00'))
        if begin.utcoffset()!=timezone.utc.utcoffset(begin) or finish.utcoffset()!=timezone.utc.utcoffset(finish) or finish<begin:
            raise ValueError('invalid UTC run times')
        if begin.timestamp()<=build['prereg_commit_time_unix']: raise ValueError('preregistration not before run')
    summaries=[]
    for c in spec['cases']:
        deltas=[values[r,c['id'],'case']-values[r,c['id'],'null'] for r in range(spec['reps'])]
        summaries.append(dict(case=c['name'],paired_delta_count_ticks=deltas,median_delta_count_ticks=statistics.median(deltas)))
    return dict(evidence='PHYS diagnostic / UNCLEAN' if run is not None else 'HOST parsed capture / UNBOUND / UNCLEAN',
                samples=len(expected),errors=0,independent_review=False,capture_sha256=sha(raw),cases=summaries,
                residuals=['No independent clock calibration or cross-console generalization.',
                           'Capture integrity and output oracle do not validate model timing or unsupported mechanisms.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True); p.add_argument('--case-list',type=Path,required=True)
    p.add_argument('--build-receipt',type=Path,required=True); p.add_argument('--rom',type=Path,required=True)
    p.add_argument('--runner-receipt',type=Path); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('refusing to overwrite derived verification')
    build=json.loads(a.build_receipt.read_bytes())
    if sha(a.rom.read_bytes())!=build['rom_sha256']: raise ValueError('ROM bytes mismatch')
    # The committed preregistration is checked BEFORE opening the capture.
    root=Path(__file__).resolve().parents[3]
    frozen=subprocess.check_output(['git','show',build['prereg_commit']+':'+build['prereg_path']],cwd=root)
    if sha(frozen)!=build['prereg_sha256']: raise ValueError('preregistration hash mismatch')
    result=verify(a.capture.read_bytes(),json.loads(a.case_list.read_bytes()),build,
                  json.loads(a.runner_receipt.read_bytes()) if a.runner_receipt else None)
    with a.output.open('x') as out: out.write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ('evidence','samples','errors')}))


if __name__=='__main__': main()
