#!/usr/bin/env python3
"""Strict offline synthetic-token verification. No device access."""
from pathlib import Path
import argparse,hashlib,json,math,re,statistics,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/n64/q6_integrated_probe'))
from state_comparator import compare_state_words

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def validate_build(build):
    manifest=json.loads((build/'manifest.json').read_text())
    require(manifest.get('schema')=='tensor64-synthetic-token-resource-envelope-v1','manifest schema')
    require(manifest['models_are_untrained'] is True and manifest['physical_measurement_performed'] is False,'build evidence labels')
    require(sha(build/'synthetic_token.z64')==manifest['rom_sha256'] and (build/'synthetic_token.z64').stat().st_size==4194304,'ROM hash/size')
    for name,digest in manifest['sources'].items():
        rel=Path(name);require(not rel.is_absolute() and '..' not in rel.parts,'source path')
        require(sha(build/'source'/rel)==digest,'source snapshot: '+name)
        stored=subprocess.run(['git','-C',str(ROOT),'show',manifest['source_commit']+':'+name],capture_output=True,check=False)
        require(stored.returncode==0 and hashlib.sha256(stored.stdout).hexdigest()==digest,'committed source: '+name)
        require(sha(ROOT/rel)==digest,'executed source changed: '+name)
    for p in manifest['plans']:require(sha(Path(p['source_path']))==p['source_sha256'],'candidate manifest changed')
    return manifest

def parse_text(text,manifest):
    records=[]
    for line in text.splitlines():
        if not line.startswith('T64STP,'):continue
        parts=line.split(',');row={}
        for item in parts[2:]:
            require('=' in item,'bad field');k,v=item.split('=',1);require(k not in row,'duplicate field');row[k]=v
        records.append((parts[1],row))
    starts=[r for k,r in records if k=='START'];dones=[r for k,r in records if k=='DONE']
    require(len(starts)==len(dones)==1,'completion/START count')
    start,done=starts[0],dones[0]
    require(start['build']==done['build']==manifest['build_id'],'build identity')
    require(start['token']==done['token'] and re.fullmatch('[0-9a-f]{16}',start['token']) is not None,'generation token')
    require(start.get('context')=='256' and start.get('dim')=='384','hot context / shape')
    require(done.get('ok')=='1' and done.get('errors')=='0' and done.get('restore')=='1' and done.get('saved')=='1' and done.get('cases')=='24','guest completion/restoration')
    states={r['phase']:[int(x,16) for x in r['words'].split(':')] for k,r in records if k=='STATE'}
    require(set(states)=={'boot','end'} and all(len(x)==45 for x in states.values()),'state snapshots')
    comparison=compare_state_words(states['boot'],states['end'])
    require(states['boot'][35:39]==[64,18,7,3] and states['end'][35:39]==[64,18,7,3],'PI stock restored')
    rows=[r for k,r in records if k=='ROW'];require(len(rows)==24,'row count')
    expected={(e['family'],e['rep']):e for e in manifest['expected']};seen=set();out=[]
    for row in rows:
        f,rep,mode=(int(row[k]) for k in ('family','rep','mode'));key=(f,rep,mode)
        require(f in (0,1) and rep in range(3) and mode in range(4) and key not in seen,'case domain/duplicate');seen.add(key)
        require(row['ok']=='1' and row['result']==expected[f,rep]['result'] and row['route_hash']==expected[f,rep]['route_hash'],'exact host token-state/route oracle')
        ticks=int(row['start_end_ticks']);require(0<ticks<2**31 and (int(row['end'])-int(row['start']))%(2**32)==ticks,'Count span')
        plan=manifest['plans'][f];pt=int(row['pi_tiles']);rt=int(row['rsp_tiles'])
        require(pt==(plan['pi_tiles'] if mode else 0),'PI ledger')
        require(rt==(plan['rsp_tiles'] if mode in (1,2) else 0),'RSP ledger')
        require(int(row['pi_bytes'])==pt*8192,'PI bytes ledger')
        for k in ('route_ticks','state_ticks','pi_wait_ticks','rsp_span_ticks'):require(0<=int(row[k])<=ticks,'component interval')
        out.append({**{k:int(row[k]) for k in ('family','rep','mode','start','end','start_end_ticks','route_ticks','state_ticks','pi_wait_ticks','rsp_span_ticks','pi_tiles','rsp_tiles','pi_bytes')},'result':row['result'],'route_hash':row['route_hash']})
    require(seen=={(f,r,m) for f in (0,1) for r in range(3) for m in range(4)},'missing cell')
    summaries=[]
    for f in (0,1):
        for mode in range(4):
            cells=[r for r in out if r['family']==f and r['mode']==mode];values=[r['start_end_ticks'] for r in cells];median=statistics.median(values)
            summaries.append({'family':manifest['plans'][f]['family'],'mode':('cpu_only','serial','overlap','pi_plus_cpu')[mode],'median_count_ticks':median,'min_count_ticks':min(values),'max_count_ticks':max(values),'nominal_seconds':median/46875000,'nominal_synthetic_passes_per_second':46875000/median,'median_components':{k:statistics.median(r[k] for r in cells) for k in ('route_ticks','state_ticks','pi_wait_ticks','rsp_span_ticks')}})
    return {'schema':'tensor64-synthetic-token-summary-v1','class':'PHYS_SYNTHETIC_RESOURCE_ENVELOPE_UNCLEAN','strict_payload_passed':True,'coherent_lm_generation':False,'rows':out,'summaries':summaries,'state_comparison':comparison,'generation_token':start['token'],'limitations':manifest['limitations']+['Nominal Count frequency 46.875MHz, not independent external clock calibration.','Observer intervals overlap; do not add PI wait and SP/RSP span to end-to-end Count.']}

def verify(build,capture_dir):
    manifest=validate_build(build);run=json.loads((capture_dir/'run.json').read_text());raw=(capture_dir/'usb_raw.bin').read_bytes()
    require(raw.startswith(('T64RUNNER,SESSION,id='+run['runner_session_id']+'\n').encode()),'UUID marker')
    require(sha(capture_dir/'usb_raw.bin')==run['capture_sha256'],'raw receipt digest')
    require(run['rom_sha256']==manifest['rom_sha256'] and run['manifest_sha256']==sha(build/'manifest.json'),'launch receipt')
    readback=(capture_dir/'rom_readback.bin').read_bytes();rom=(build/'synthetic_token.z64').read_bytes();lo,hi=manifest['capture_mutable_interval']
    require(len(readback)==len(rom) and readback[:lo]==rom[:lo] and readback[hi:]==rom[hi:],'exact ROM readback outside mailbox interval')
    require(sha(capture_dir/'park_rom_readback.z64')==run['park_sha256'],'exact park ROM restored')
    result=parse_text(raw.decode('utf8'),manifest);result.update({'capture_sha256':sha(capture_dir/'usb_raw.bin'),'rom_sha256':manifest['rom_sha256'],'rom_readback_sha256':sha(capture_dir/'rom_readback.bin'),'park_readback_sha256':sha(capture_dir/'park_rom_readback.z64'),'strict_capture_verified':True})
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--build',type=Path,required=True);a.add_argument('--capture',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    if args.output.exists():raise SystemExit('refusing overwrite')
    r=verify(args.build,args.capture);args.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['summaries'],indent=2))
