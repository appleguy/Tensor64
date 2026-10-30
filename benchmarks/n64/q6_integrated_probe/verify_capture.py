#!/usr/bin/env python3
"""Strict offline verifier. HOST synthetic fixtures never become PHYS evidence."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import struct
from state_comparator import EVIDENCE_COMMITS, EXCLUDED_WORDS, MASKED_WORDS, POLICY_ID, StateComparisonError, compare_state_words

HERE=Path(__file__).resolve().parent
MAGIC=0x51364931
REPS=8
CASE_WORDS=216
HEADER_WORDS=130
CAPTURE_BYTES=(HEADER_WORDS+672*CASE_WORDS)*4
CONDITIONS=('N','serial','PI-only','SP/RSP-only','concurrent')
CASE_FIELDS=('seq','phase','rep','fixture','m','q','command','condition','role','launch',
             'start','end','prep_start','prep_end','validate_start','validate_end',
             'pi_requests','pi_bytes','sp_reads','sp_writes','sp_bytes','commands','errors','checksum')
BLOCK_FIELDS=('pi_issue','pi_submitted','pi_done','rsp_issue','rsp_submitted','rsp_done',
              'output_hash','weight_hash','errors','pi_polls','pi_status','guards_ok')
STATE_NAMES=[f'chip{d}.{name}' for d in (0,2,4,6) for name in ('delay','mode','ref_interval','ref_row','ras_interval','addr_select','manuf')]+[
    'ri.mode','ri.config','ri.current_load','ri.select','ri.refresh','ri.latency','ri.rerror',
    'pi.lat','pi.pwd','pi.pgs','pi.rls','vi.control','ai.control','ai.status','si.status','dp.status','pi.status']
def sha(raw): return hashlib.sha256(raw).hexdigest()
def fnv(raw):
    h=2166136261
    for x in raw: h=((h^x)*16777619)&0xffffffff
    return h
def delta(a,b): return (b-a)&0xffffffff
def require(ok,why):
    if not ok: raise ValueError(why)
def checked_json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result: raise ValueError('duplicate JSON key: '+k)
            result[k]=v
        return result
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
def preregistered_state_comparator():
    return {
        'policy_id': POLICY_ID,
        'masks': {name: f'0x{mask:08x}' for name, mask in MASKED_WORDS.items()},
        'excluded_words': list(EXCLUDED_WORDS),
        'evidence_commits': list(EVIDENCE_COMMITS),
        'comparator_path': 'state_comparator.py',
        'comparator_sha256': sha((HERE/'state_comparator.py').read_bytes()),
    }
def cell_order(rep):
    s=(0x51683219^(0x9E3779B9*(rep+1)))&0xffffffff
    result=list(range(80))
    for i in range(79,0,-1):
        s^=(s<<13)&0xffffffff;s^=s>>17;s^=(s<<5)&0xffffffff;s&=0xffffffff
        j=s%(i+1);result[i],result[j]=result[j],result[i]
    return result
def expected_cases():
    result=[]
    for f in range(4):
        for m in (1,2,4,8):
            for cmd in (0,1): result.append((0,0,f,m,1,cmd,3))
    for rep in range(REPS):
        for cell in cell_order(rep):
            cond=cell%5;cell//=5;cmd=cell%2;cell//=2;q=16 if cell%2 else 1;cell//=2;m=1<<cell
            result.append((1,rep,0,m,q,cmd,cond))
    return result
def parse(raw,oracle,*,schedule='A_S'):
    require(schedule in ('A_S','A_R'),'unknown Q6 schedule contract')
    require(len(raw)==CAPTURE_BYTES,'capture length/truncation/trailing bytes')
    h=struct.unpack_from('>130I',raw)
    require(h[:4]==(MAGIC,1,CAPTURE_BYTES,672),'schema/header/case count')
    require(h[4]==1 and h[14]==0 and h[15]==0,'incomplete/failure/reserved')
    require(h[8:12]==(0x51683219,8,864,45),'schedule/wire widths')
    require((h[5]<<32|h[6])>0,'zero run token')
    check=bytearray(raw);check[28:32]=bytes(4)
    require(fnv(check)==h[7],'capture checksum')
    try:
        state_comparison=compare_state_words(h[16:61],h[61:106])
    except StateComparisonError as exc:
        raise ValueError(str(exc)) from exc
    require(h[51:55]==(64,18,7,3),'boot PI tuple')
    require(h[55]==0,'VI scanout enabled')
    # DP status 0xA8 (gclk, pipe, cbuf ready) is the normal idle boot value on this console
    # (2026-10-18 flash-probe note; first Q6 capture), so only command-busy (0x40) and DMA-busy (0x100) count.
    require(h[57]&0x40000000==0 and h[58]&3==0 and h[59]&0x140==0 and h[60]&7==0,'background engine busy/error')
    addresses=h[106:114]
    require(all(0<a<0x180000 for a in addresses[:7]),'buffer address outside frozen low RDRAM layout')
    require(addresses[0]%2048==0 and addresses[1]%2048==0,'PI target alignment')
    require(addresses[7]==0x180000,'heap limit')
    build=raw[456:520].decode('ascii')
    require(re.fullmatch('[0-9a-f]{64}',build) is not None,'build id')
    banks={(x['fixture'],x['bank']):x for x in oracle['banks']}
    zero={m:fnv(bytes(128*m)) for m in (1,2,4,8)}
    rows=[]
    for index,key in enumerate(expected_cases()):
        offset=520+index*864;record=raw[offset:offset+864]
        words=struct.unpack('>216I',record)
        row=dict(zip(CASE_FIELDS,words[:24])); check=bytearray(record);check[92:96]=bytes(4)
        require(fnv(check)==row['checksum'],f'case {index} checksum')
        require(row['seq']==index and tuple(row[k] for k in ('phase','rep','fixture','m','q','command','condition'))==key,f'case {index} identity/order/duplicate')
        phase,rep,f,m,q,cmd,cond=key
        require((row['role'],row['launch'])==((rep>>1)&1,rep&1),f'case {index} balance')
        require(row['errors']==0,f'case {index} numerical/timeout/guard error')
        elapsed=delta(row['start'],row['end']);require(0<elapsed<0x80000000,f'case {index} count interval')
        for field in ('prep_end','start','end','validate_start','validate_end'):
            require(delta(row['prep_start'],row[field])<0x80000000,'case wrap/ordering')
        points=[delta(row['prep_start'],row[k]) for k in ('prep_start','prep_end','start','end','validate_start','validate_end')]
        require(points==sorted(points),'case prepare/timer/validation ordering')
        pi=q if cond in (1,2,4) else 0;compute=cond in (1,3,4)
        serial_reload = cmd == 1 and schedule == 'A_S'
        work=(pi,pi*8192,q*(16*m+1 if serial_reload else 17) if compute else 0,2*q if compute else 0,
              q*(64+9376*m if serial_reload else 8256+1184*m) if compute else 0,8*q if compute else 0)
        require(tuple(row[k] for k in ('pi_requests','pi_bytes','sp_reads','sp_writes','sp_bytes','commands'))==work,'work ledger differs')
        blocks=[]
        for b in range(16):
            block=dict(zip(BLOCK_FIELDS,words[24+b*12:36+b*12]));blocks.append(block)
            if b>=q:
                require(not any(block.values()),'nonzero unused block')
                continue
            require(block['errors']==0 and block['guards_ok']==1,'block validation/guards')
            expected=int(banks[f,b]['outputs'][(1,2,4,8).index(m)],16) if compute else zero[m]
            require(block['output_hash']==expected,'output oracle hash')
            if pi:
                require(block['pi_polls']>0 and block['pi_status']&7==0,'PI completion')
                stamps=[delta(row['start'],block[k]) for k in ('pi_issue','pi_submitted','pi_done')]
                require(stamps==sorted(stamps) and stamps[-1]<=elapsed,'PI event order')
                if b>=max(0,q-2): require(block['weight_hash']==int(banks[f,b]['weights'],16),'PI target hash')
                else: require(block['weight_hash']==0,'unobserved intermediate weight hash')
            else: require(not any(block[k] for k in ('pi_issue','pi_submitted','pi_done','pi_polls','pi_status','weight_hash')),'unexpected PI in control')
            if compute or cond==0:
                stamps=[delta(row['start'],block[k]) for k in ('rsp_issue','rsp_submitted','rsp_done')]
                require(stamps==sorted(stamps) and stamps[-1]<=elapsed,'RSP event order')
            else: require(not any(block[k] for k in ('rsp_issue','rsp_submitted','rsp_done')),'unexpected compute in PI control')
            if cond in (1,4): require(delta(row['start'],block['pi_done'])<=delta(row['start'],block['rsp_issue']),'consumer before PI completion')
            if b and cond in (1,4):
                prev=blocks[b-1]
                require(delta(row['start'],prev['rsp_done'])<=delta(row['start'],block['rsp_issue']),'consumer overlap/reorder')
                if cond==1:require(delta(row['start'],prev['rsp_done'])<=delta(row['start'],block['pi_issue']),'serial contains overlapped PI')
                if cond==4:
                    require(delta(row['start'],block['pi_issue'])<delta(row['start'],prev['rsp_done']),'concurrent has no in-flight opportunity')
                    if row['launch']:
                        require(delta(row['start'],prev['rsp_submitted'])<=delta(row['start'],block['pi_issue']),'consumer-first launch order')
                    else:
                        require(delta(row['start'],block['pi_submitted'])<=delta(row['start'],prev['rsp_issue']),'PI-first launch order')
                    if b>1:require(delta(row['start'],blocks[b-2]['rsp_done'])<=delta(row['start'],block['pi_issue']),'reuse of active SP source')
        row['blocks']=blocks;row['ticks']=elapsed;rows.append(row)
    return {'build_id':build,'run_token':f'{h[5]:08x}{h[6]:08x}','checksum':h[7],'schedule':schedule,
            'boot':dict(zip(STATE_NAMES,h[16:61])),'end':dict(zip(STATE_NAMES,h[61:106])),
            'state_comparison':state_comparison,'addresses':list(addresses),'rows':rows}

def summarize(parsed):
    cells=defaultdict(dict)
    for r in parsed['rows']:
        if r['phase']==1:cells[r['rep'],r['m'],r['q'],r['command']][r['condition']]=r['ticks']
    adjusted=[]
    for (rep,m,q,cmd),c in cells.items():
        require(set(c)==set(range(5)),'missing paired control')
        for cond in range(1,5):
            value=c[cond]-c[0];require(value>=0,'negative null-subtracted interval')
            command_name = ('R' if parsed.get('schedule') == 'A_R' else 'S') if cmd else 'A'
            adjusted.append({'rep':rep,'M':m,'q':q,'command':command_name,'condition':CONDITIONS[cond],
                             'raw_ticks':c[cond],'null_ticks':c[0],'adjusted_ticks':value})
    medians=defaultdict(list)
    for r in adjusted:medians[r['M'],r['q'],r['command'],r['condition']].append(r['raw_ticks'])
    return {'domain':'HOST','data_status':'UNCLEAN','physical_acceptance':False,
            'scope':'Offline verification only; no performance or quality claim. Pilot, no confirmation.',
            'paired_null_subtraction':adjusted,'medians':[{'M':k[0],'q':k[1],'command':k[2],'condition':k[3],'raw_ticks':statistics.median(v)} for k,v in medians.items()]}

def verify_files(capture_path,run_path,receipt_path):
    run=checked_json(run_path.read_text());receipt=checked_json(receipt_path.read_text())
    raw=capture_path.read_bytes();oracle=checked_json((HERE/'oracle.json').read_text())
    require(receipt.get('schema')=='tensor64.q6-integrated-build.v1','build receipt schema')
    from build import SOURCES, DEPENDENCIES
    require(set(receipt['source_sha256'])==set(SOURCES+DEPENDENCIES),'missing/extra build source identities')
    for name,digest in receipt['source_sha256'].items():require(sha((HERE/name).read_bytes())==digest,'source hash: '+name)
    identity=sha(json.dumps(receipt['source_sha256'],sort_keys=True,separators=(',',':')).encode())
    require(receipt.get('build_id')==identity,'build id does not bind source identities')
    rom=(HERE/'q6_integrated.z64').read_bytes()
    rom_sha=receipt['artifacts']['q6_integrated.z64']['sha256'];require(sha(rom)==rom_sha,'ROM hash')
    require(run.get('schema')=='tensor64.q6-integrated-run.v1','run receipt schema')
    require(run.get('domain')=='PHYS' and run.get('data_status')=='UNCLEAN','run domain/UNCLEAN')
    require(run.get('capture_path')==capture_path.name and run.get('raw_sha256')==sha(raw) and
            run.get('capture_sha256')==sha(raw) and run.get('raw_bytes')==len(raw),
            'raw capture receipt binding')
    require(run.get('rom_sha256')==rom_sha,'ROM input digest')
    readback=(run_path.parent/run['rom_readback_path']).read_bytes()
    require(sha(readback)==run.get('rom_readback_raw_sha256'),'unedited ROM readback digest')
    require(len(readback)==len(rom),'full ROM readback length')
    lo,hi=0x200000,0x200000+CAPTURE_BYTES
    require(readback[lo:hi]==raw,'capture differs from cartridge readback')
    normalized=bytearray(readback)
    normalized[lo:hi]=rom[lo:hi]
    require(bytes(normalized)==rom,'ROM readback outside declared capture payload')
    normalized_path=run_path.parent/run['rom_readback_normalized_path']
    normalized_saved=normalized_path.read_bytes()
    require(sha(normalized_saved)==run.get('rom_readback_sha256')==rom_sha,
            'normalized ROM readback digest')
    require(normalized_saved==bytes(normalized)==rom,
            'normalized readback is not the reserved-interval-only reconstruction')
    require(run.get('build_receipt_sha256')==sha(receipt_path.read_bytes()),'receipt binding')
    prereg_path=HERE/'preregistration.json'
    prereg=prereg_path.read_bytes()
    require(run.get('preregistration_sha256')==sha(prereg)==receipt['preregistration_sha256'],'preregistration hash')
    prereg_doc=checked_json(prereg)
    comparator=preregistered_state_comparator()
    require(prereg_doc.get('state_comparator')==comparator,'state comparator preregistration/hash')
    helpers=prereg_doc.get('host_helpers_sha256')
    require(run.get('helpers_sha256')==helpers and isinstance(helpers,dict),'host helper receipt binding')
    repo_root=HERE.parents[2]
    for rel,digest in helpers.items():
        require(re.fullmatch(r'[0-9a-f]{64}',str(digest)) is not None and
                sha((repo_root/rel).read_bytes())==digest,'host helper hash: '+rel)
    external=prereg_doc.get('external_helpers')
    require(run.get('external_helpers')==external and isinstance(external,dict),
            'external helper receipt binding')
    for name,row in external.items():
        path=Path(row['path']).expanduser()
        require(path.is_file() and sha(path.read_bytes())==row['sha256'],'external helper hash: '+name)
    prereg_sum=(HERE/'preregistration.sha256').read_text().split()[0]
    require(prereg_sum==sha(prereg),'preregistration .sha256')
    require(run.get('state_comparator_sha256')==comparator['comparator_sha256'],'run comparator hash')
    started=datetime.fromisoformat(run['started_at_utc'].replace('Z','+00:00'))
    registered=datetime.fromisoformat(prereg_doc['registered_at_utc'].replace('Z','+00:00'))
    require(started.utcoffset()==timezone.utc.utcoffset(started) and registered<started,'registration does not precede run')
    require(started<datetime(2026,10,29,18,tzinfo=timezone.utc),'outside authorized initiation window')
    for k in ('lock_receipt_ref','operator_session_ref','console_id','cart_id','expansion_pak_id','quiet_window_ref','park_restore_ref'):
        require(isinstance(run.get(k),str) and bool(run[k].strip()),'missing provenance '+k)
    usb=(run_path.parent/run['usb_path']).read_bytes()
    session=run.get('runner_session_id','')
    require(re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}',session) is not None,'runner UUID')
    marker=b'T64RUNNER,SESSION,id='+session.encode()
    require(usb.splitlines()[0]==marker and usb.count(b'T64RUNNER,SESSION,id=')==1,'marker-bound USB capture')
    require(sha(usb)==run.get('usb_sha256'),'USB hash')
    parsed=parse(raw,oracle)
    require(parsed['addresses']==receipt.get('buffers_physical24'),'physical addresses differ from linked build map')
    require(parsed['build_id']==receipt['build_id'] and parsed['run_token']==run.get('run_token'),'build/token binding')
    expected=f"T64QI,DONE,build={parsed['build_id']},token={parsed['run_token']},ok=1,cases=672,bytes={CAPTURE_BYTES},saved=1".encode()
    require(usb.splitlines().count(expected)==1,'missing/duplicate DONE')
    start=f"T64QI,START,build={parsed['build_id']},token={parsed['run_token']}".encode()
    require(usb.splitlines().count(start)==1 and usb.splitlines().index(start)<usb.splitlines().index(expected),'missing/duplicate/reordered START')
    sram=(run_path.parent/run['mailbox_path']).read_bytes()
    require(len(sram)==32,'mailbox size')
    require(sha(sram)==run.get('mailbox_sha256'),'mailbox readback hash')
    save=(run_path.parent/run['mailbox_source_path']).read_bytes()
    require(len(save)==run.get('mailbox_source_bytes') and sha(save)==run.get('mailbox_source_sha256'),
            'save readback hash/size')
    require(save[:32]==sram,'mailbox differs from the SRAM save readback')
    park=(run_path.parent/run['park_rom_readback_path']).read_bytes()
    require(sha(park)==run.get('park_rom_readback_sha256')==run.get('park_rom_sha256')==
            external['park_rom']['sha256'],'park ROM readback digest')
    words=struct.unpack('>8I',sram)
    require(words==(MAGIC,int(parsed['run_token'][:8],16),int(parsed['run_token'][8:],16),1,
                    parsed['checksum'],CAPTURE_BYTES,fnv(sram[:24]),(~MAGIC)&0xffffffff),'mailbox generation binding')
    result=summarize(parsed);result.update({'capture_sha256':sha(raw),'rom_sha256':rom_sha,'run_token':parsed['run_token'],
        'strict_capture_verified':True,'physical_acceptance':False,
        'state_comparator':{'policy_id':comparator['policy_id'],'comparator_sha256':comparator['comparator_sha256'],
                            'evidence_commits':comparator['evidence_commits'],'masks':comparator['masks'],
                            'excluded_words':comparator['excluded_words'],
                            'masked_activity':parsed['state_comparison']['masked_activity'],
                            'excluded_activity':parsed['state_comparison']['excluded_activity']}})
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--build',type=Path,default=HERE/'build_receipt.json');p.add_argument('--output',type=Path)
    a=p.parse_args()
    try: result=verify_files(a.capture,a.run,a.build)
    except (ValueError,KeyError,IndexError,OSError,UnicodeError,struct.error) as exc:p.exit(2,'REJECTED: '+str(exc)+'\n')
    text=json.dumps(result,indent=2)+'\n'
    if a.output:a.output.write_text(text)
    else:print(text,end='')
if __name__=='__main__':main()
