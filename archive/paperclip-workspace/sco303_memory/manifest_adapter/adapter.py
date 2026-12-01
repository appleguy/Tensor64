#!/usr/bin/env python3
"""Read existing manifest JSON, never a checkpoint. Fail closed on missing deployment evidence."""
import argparse, hashlib, json, re
from pathlib import Path
ARCH='e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
STRICT=7_597_480; ROM_CAP=66_977_792; RAM_BASE=0x80000000
RAM={'code','data','bss','stack','heap','framebuffer','tokenizer','activations','core_stream','expert_bank','kv_committed','engram_work','pi_input','head_stream','sd_stage','journal_stage','journal_undo','journal_metadata','other_state'}
ASSETS={'embedding','head_a','head_b','core','experts','engram_projection','tokenizer_asset'}
PHASES={'fetch','compute','engram','head','commit','abort'}
HEX=re.compile(r'^[0-9a-f]{64}$')

def digest(path):
    p=Path(path)
    if p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors','.bin','.gguf','.z64','.n64','.v64'} or p.stat().st_size > 16_777_216:
        raise ValueError('refusing model/binary or oversized evidence input')
    return hashlib.sha256(p.read_bytes()).hexdigest()
def isint(x): return type(x) is int and x>=0

def inspect(m, synthetic):
    errors=[]; checks=[]
    def require(v,e):
        if not v: errors.append(e)
        return bool(v)
    out={'manifest_schema':m.get('schema'),'synthetic_reference':{'context':128,'head':'streamed_rank128','expert_banks':1,'architecture_sha256':ARCH},'actual_payload_entries':[], 'errors':errors,'evidence_status':'incomplete','deployment_fit':False}
    if m.get('schema') in ('tensor64-e2e-decoder-weights-v1','tensor64-e2e-decoder-weights-v2'):
        for name,v in sorted(m.get('entries',{}).items()):
            if isinstance(v,dict): out['actual_payload_entries'].append({'name':name,'offset':v.get('offset'),'bytes':v.get('bytes'),'sha256':v.get('sha256'),'coordinate':'exported blob; ROM mapping unknown'})
        errors.extend(['wrong or unpinned champion architecture','no champion ROM placement/ABI and linker coverage','missing runtime state/lifetime evidence'])
        return out
    if m.get('schema')!='tensor64-deployment-layout-v1':
        errors.append('unsupported manifest schema; no real deployment layout'); return out
    require(m.get('architecture_sha256')==ARCH,'wrong architecture SHA')
    require(m.get('configuration')=={'context':128,'head':'streamed_rank128','expert_banks':1},'wrong runtime configuration')
    require(synthetic.get('architecture',{}).get('sha256')==ARCH and synthetic.get('architecture',{}).get('context_override')==128 and synthetic.get('architecture',{}).get('expert_banks')==1 and synthetic.get('architecture',{}).get('head')=='streamed rank128','synthetic reference identity mismatch')
    ev=m.get('evidence',{})
    for kind in ('exporter_source','abi_contract','linker_map','lifetime_trace'):
        x=ev.get(kind,{}); path=x.get('path'); h=x.get('sha256','')
        if not require(isinstance(path,str) and bool(path) and isinstance(h,str) and bool(HEX.fullmatch(h)),'missing '+kind+' evidence'): continue
        try: require(digest(path)==h,kind+' hash mismatch')
        except (OSError, ValueError): errors.append(kind+' unreadable')
    require(isinstance(m.get('abi'),str) and bool(m['abi'].strip()),'missing ABI')
    sections=m.get('sections',[])
    if not isinstance(sections,list): sections=[]; errors.append('invalid sections')
    names=[s.get('name') for s in sections if isinstance(s,dict)]
    require(len(names)==len(sections) and len(names)==len(set(names)),'invalid or duplicate sections')
    require(RAM <= set(names),'missing required RAM sections: '+','.join(sorted(RAM-set(names))))
    require(ASSETS <= set(names),'missing required input asset sections: '+','.join(sorted(ASSETS-set(names))))
    spans={'ram':[],'rom':[],'sd':[]}
    for s in sections:
        if not isinstance(s,dict): continue
        n=s.get('name'); space=s.get('space'); start=s.get('offset'); size=s.get('bytes'); life=s.get('phases')
        if not require(space in spans and isint(start) and type(size) is int and size>0,'missing actual offset/size/space: '+str(n)): continue
        if n in RAM: require(space=='ram' and isinstance(life,list) and bool(life) and set(life)<=PHASES,'missing RAM lifetime: '+str(n))
        if n in ASSETS: require(space=='rom','asset not in ROM: '+str(n))
        if space in ('rom','sd'):
            h=s.get('sha256',''); require(isinstance(h,str) and bool(HEX.fullmatch(h)),'missing asset hash: '+str(n))
            out['actual_payload_entries'].append({'name':n,'offset':start,'bytes':size,'sha256':h,'coordinate':space+' relative offset; asset hash unverified'})
        spans[space].append((start,start+size,n))
    for space,ss in spans.items():
        ss.sort()
        for a,b in zip(ss,ss[1:]): require(a[1]<=b[0],'overlap/unproven alias: '+str(a[2])+' / '+str(b[2]))
    syn_events=synthetic.get('events',{})
    for depth in ('0','8'):
        events=syn_events.get(depth,[])
        require(isinstance(events,list) and len(events)==6 and {e.get('phase') for e in events if isinstance(e,dict)}==PHASES,'missing synthetic reference phases '+depth)
        for e in events:
            if not isinstance(e,dict): continue
            phase=e.get('phase'); used=e.get('used')
            if not require(phase in PHASES and isinstance(used,list) and set(used)<=RAM,'invalid synthetic phase use'): continue
            for n in used:
                require(any(s.get('name')==n and isinstance(s.get('phases'),list) and phase in s['phases'] for s in sections if isinstance(s,dict)),'missing lifetime '+str(n)+' / '+str(phase))
    out['comparison']=[]
    for s in sections:
        if isinstance(s,dict) and s.get('name') in RAM:
            ref=synthetic.get('sections',{}).get('.mem_'+s['name'],{})
            actual=s.get('bytes'); baseline=ref.get('size')
            out['comparison'].append({'name':s['name'],'actual_bytes':actual,'synthetic_bytes':baseline,'delta_bytes':actual-baseline if isint(actual) and isint(baseline) else None})
    require(all(any(s.get('name')==n and {'commit','abort'}<=set(s.get('phases',[])) for s in sections if isinstance(s,dict) and isinstance(s.get('phases'),list)) for n in ('journal_stage','journal_undo','journal_metadata')),'journal lifetime missing')
    rings=m.get('rings'); expected={(i,k) for i in range(10) for k in ('K','V')}
    require(isinstance(rings,list) and len(rings)==20 and all(isinstance(x,dict) and isint(x.get('row_bytes')) and x['row_bytes']>0 and x.get('capacity')==128 and x.get('max_staged')==8 for x in rings) and {(x.get('layer'),x.get('kind')) for x in rings}==expected,'missing or invalid ring inventory')
    if isinstance(rings,list) and len(rings)==20 and all(isinstance(x,dict) and isint(x.get('row_bytes')) for x in rings):
        row=sum(x['row_bytes'] for x in rings)
        sizes={s.get('name'):s.get('bytes') for s in sections if isinstance(s,dict)}
        for n,need in [('kv_committed',128*row),('journal_stage',8*row),('journal_undo',8*row)]: require(isint(sizes.get(n)) and sizes[n]>=need,'insufficient '+n)
    if spans['ram']:
        require(all(a>=RAM_BASE and b<=RAM_BASE+STRICT for a,b,_ in spans['ram']),'strict RAM limit exceeded')
        out['ram_extent_bytes']=max(b for _,b,_ in spans['ram'])-RAM_BASE
    else: errors.append('no RAM allocations')
    image=m.get('rom_image_bytes'); save=m.get('save_reserved_bytes')
    require(isint(image) and isint(save) and image+save<=ROM_CAP,'ROM/save limit missing or exceeded')
    if isint(image): require(all(b<=image for _,b,_ in spans['rom']),'asset exceeds ROM image')
    usb=m.get('usb_reserved_range')
    if require(isinstance(usb,list) and len(usb)==2 and all(isint(x) for x in usb) and usb[0]<usb[1],'missing USB window'):
        require(all(b<=usb[0] or a>=usb[1] for a,b,_ in spans['rom']),'asset overlaps USB window')
    sd=m.get('sd_image_bytes'); require(isint(sd) and sd<=536870912 and all(b<=sd for _,b,_ in spans['sd']),'SD limit missing or exceeded')
    out['errors']=errors; out['evidence_status']='structural checks passed; evidence content and payload hashes not independently verified' if not errors else 'incomplete or invalid'
    # No manifest assertions can by themselves prove runtime high-water or physical deployment.
    out['deployment_fit']=False
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('manifest',type=Path); p.add_argument('--synthetic',type=Path,default=Path(__file__).resolve().parents[1]/'layout_prototype/receipt.json'); p.add_argument('--output',type=Path); a=p.parse_args()
    try:
        m=json.loads(a.manifest.read_text()); synthetic=json.loads(a.synthetic.read_text()); result=inspect(m,synthetic); result['manifest_sha256']=digest(a.manifest)
    except (OSError,ValueError,TypeError,KeyError) as e: result={'deployment_fit':False,'evidence_status':'invalid','errors':[str(e)]}
    data=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if a.output: a.output.write_text(data)
    else: print(data,end='')
    return 1 if result.get('errors') else 0
if __name__=='__main__': raise SystemExit(main())
