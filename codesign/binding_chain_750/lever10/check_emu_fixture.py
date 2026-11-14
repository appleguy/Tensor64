#!/usr/bin/env python3
"""Check bounded fixture data consumption and on/off state/shadow records."""
import hashlib,json,re,sys
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def records(text,prefix):
    out=[]
    for line in text.splitlines():
        if line.startswith('GUEST '+prefix+','):
            fields=line.split(',')[1:]
            if any('=' not in x for x in fields): raise ValueError('malformed record')
            d=dict(x.split('=',1) for x in fields)
            if len(d)!=len(fields): raise ValueError('duplicate field')
            out.append(d)
    return out

def check(root,off_log,on_log):
    receipt=json.loads((root/'receipt.json').read_text())
    current=receipt.get('current_probe_sha256')
    if receipt['positions']!=2 or not (receipt['queue_size_repair'] or current): raise ValueError('wrong fixture')
    if current:
        probe=root/'on/source/benchmarks/n64/e2e_decoder_v1/guest_probe.c'
        if sha(probe)!=current or receipt['arms']['on']['probe_sha256']!=current: raise ValueError('current probe digest mismatch')
    steps=[]
    for arm,path in [('off',off_log),('on',on_log)]:
        if sha(root/arm/'build/e2e_decoder_v1.z64') != receipt['arms'][arm]['rom_sha256']: raise ValueError('ROM digest mismatch')
        text=path.read_text(errors='replace')
        for required in ('GPU_GUARD_PASS enable=0 implementation=null','ARES_STATUS Vulkan disabled: using software RDP','FIXTURE_OBSERVED_DONE=1'):
            if text.count(required)!=1: raise ValueError(f'{arm} missing or repeated {required}')
        if 'RSP CRASH' in text or 'T64BENCH,CRASH,' in text: raise ValueError(f'{arm} crashed')
        reads=records(text,'L10_FIXTURE_READ'); expected=receipt['lookups']
        if len(reads)!=16: raise ValueError(f'{arm} expected 16 reads')
        for actual,want in zip(reads,expected,strict=True):
            if actual!={'pos':str(want['position']),'j':str(want['j']),'lba':str(want['lba']),'entry':str(want['entry']),'rc':'0'}: raise ValueError(f'{arm} lookup mismatch')
        row=records(text,'L10_FIXTURE_STEP')
        if len(row)!=2 or [x.get('pos') for x in row]!=['0','1'] or any(x.get('sd_jobs')!='1' or not re.fullmatch('[0-9a-f]{8}',x.get('state_x_crc','')) for x in row): raise ValueError(f'{arm} step record invalid')
        steps.append(row)
        shadow=records(text,'L10_GUEST')
        if arm=='off' and shadow: raise ValueError('off unexpectedly reports shadow')
        if arm=='on':
            if len(shadow)!=2 or [int(x['quant_calls']) for x in shadow]!=[40,80] or [int(x['control_calls']) for x in shadow]!=[40,80] or any(int(x['mismatch_groups']) for x in shadow): raise ValueError('shadow count/mismatch failure')
    if steps[0]!=steps[1]: raise ValueError('paired step state/input differs')
    return {'status':'PASS','scope':'Ares software RDP fixture, two prompt prefill positions only','state_records':steps[0], 'shadow_calls':80,'mismatch_groups':0,'read_records':16,'bank_sha256':receipt['bank_sha256'],'rom_sha256':{a:receipt['arms'][a]['rom_sha256'] for a in ('off','on')},'log_sha256':{'off':sha(off_log),'on':sha(on_log)}}

if __name__=='__main__':
    if len(sys.argv)!=4: raise SystemExit('usage: check_emu_fixture.py BUILD_ROOT OFF_LOG ON_LOG')
    print(json.dumps(check(*(Path(x) for x in sys.argv[1:])),indent=2,sort_keys=True))
