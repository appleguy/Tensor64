"""Strict offline verifier for the SOL5 synthetic streamed-knowledge architecture probe."""
from __future__ import annotations
import hashlib,json,statistics
from pathlib import Path
from scripts.verify_grouped_stream_physical import attributes,read_crc_checked_payload

def sha(b):return hashlib.sha256(b).hexdigest()
def verify(sram:Path,rom:Path,manifest:Path,elf:Path,expected:Path)->dict:
    m=json.loads(manifest.read_text());exp=json.loads(expected.read_text());r=rom.read_bytes();e=elf.read_bytes();save=sram.read_bytes()
    if m['schema']!='tensor64-sol5-stream-ffn-build-v1':raise ValueError('build schema')
    if m.get('physical_upload_performed') is not False or m.get('physical_measurement_taken') is not False:raise ValueError('build-only scope')
    if sha(r)!=m['rom_sha256'] or sha(e)!=m['elf_sha256'] or len(r)!=m['rom_bytes']:raise ValueError('ROM/ELF identity')
    if r[:4]!=bytes.fromhex('801f0705') or r[0x3b:0x3e]!=b'NZL':raise ValueError('ROM header')
    if m.get('expected_sha256')!=sha(expected.read_bytes()) or m['source_sha256'].get('expected.json')!=sha(expected.read_bytes()):raise ValueError('CPU oracle digest/ROM binding')
    fp=sha(json.dumps(m['source_sha256'],sort_keys=True).encode());bid='t64rom1:sol5kn'+fp[:20]
    if fp!=m['source_fingerprint'] or m['rom_build_id']!=bid or bid.encode() not in r:raise ValueError('source fingerprint')
    cases=exp['cases']
    if [x['case'] for x in cases]!=list(range(4)):raise ValueError('CPU reference cases')
    bc=[int(m['assets'][f'bank{i}.bin']['crc'],16) for i in range(3)]
    generated=('static const unsigned sol5_case_crc[4]={'+','.join('0x'+c['crc']+'u' for c in cases)+'};\n'+
        'static const unsigned sol5_bank_crc[3]={'+','.join(hex(v)+'u' for v in bc)+'};\n').encode()
    if sha(generated)!=m['source_sha256']['benchmarks/n64/e2e_decoder_v1/stream_expected.h']:raise ValueError('CPU oracle binding')
    text,env=read_crc_checked_payload(save);lines=text.splitlines()
    def rows(tag):return [attributes(x,tag) for x in lines if x.startswith(tag)]
    def one(tag):
        a=rows(tag)
        if len(a)!=1:raise ValueError('missing/duplicate '+tag)
        return a[0]
    if any(x.startswith('ERROR,') or 'TRUNCATED' in x for x in lines):raise ValueError('guest error/truncation')
    if any(x.endswith(',failed') for x in lines):raise ValueError('guest reported failure; inspect retained SRAM diagnostic rows')
    if lines.count('META,schema=sol5_stream_ffn_v1')!=1 or lines.count('META,rom_build_id='+bid)!=1:raise ValueError('SRAM identity')
    start=one('T64BENCH,START,')
    video=None
    if m.get('video_heartbeat_hz')==1:
        video=one('T64BENCH,SOL5_VIDEO,')
        if any(video.get(k)!=v for k,v in {'hz':'1','width':'256','height':'240','framebuffer_bytes':'122880'}.items()) or int(video.get('beats','0'))<1 or int(video.get('irq_ticks','0'))<=0:raise ValueError('video heartbeat evidence')
    if int(start['rdram_bytes'])!=8388608 or int(start['ticks_per_sec'])!=46875000:raise ValueError('hardware clock/RDRAM')
    contract=one('T64BENCH,SOL5_STREAM_CONTRACT,')
    if contract!={'context':'128','passes':'12','head':'omitted','embedding_rows':'8','kv':'synthetic_full128','insert_passes':'6_12','gamma':'unit','scale_q':'15','repetitions':'3'}:raise ValueError('architecture contract')
    if one('T64BENCH,SOL5_PI,')!={k:str(v) for k,v in {'lat':5,'pwd':5,'pgs':15,'rls':1}.items()}:raise ValueError('PI timing')
    core=one('T64BENCH,SOL5_CORE,')
    if int(core['bytes'])!=m['assets']['core.bin']['bytes'] or core['crc']!=m['assets']['core.bin']['crc']:raise ValueError('resident pack CRC')
    banks=rows('T64BENCH,SOL5_BANK,')
    if len(banks)!=3 or [int(b['b']) for b in banks]!=list(range(3)):raise ValueError('bank inventory')
    for i,b in enumerate(banks):
        a=m['assets'][f'bank{i}.bin']
        if int(b['bytes'])!=[1585152,3170304,3170304][i] or int(b['bytes'])!=a['bytes'] or b['crc']!=a['crc'] or b['expected']!=a['crc']:raise ValueError('bank CRC/bytes')
    if one('T64BENCH,SOL5_WIDE_CANARY,')!={'bad':'0','guards':'1','tail_guard':'1'}:raise ValueError('wide GEMV canary')
    if one('T64BENCH,SOL5_STREAM_END,')!={'guards':'1','aux':'1'}:raise ValueError('guards/AUX')
    if lines.count('STATUS,sol5_stream_ffn,passed')!=1 or any(x.endswith(',failed') for x in lines):raise ValueError('completion')
    heap=one('T64BENCH,SOL5_STREAM_HEAP,');highwater=int(heap['rdram_accounted_highwater_bytes'])
    if not 0<highwater<=8388608 or int(heap['heap_peak_used_bytes'])>int(heap['heap_total_bytes']):raise ValueError('heap bounds')
    samples=rows('T64BENCH,SOL5_STREAM_CASE,');stages=rows('T64BENCH,E2E_STAGES,');want={(rep,c,mode) for rep in range(3) for c in range(4) for mode in (['serial','overlap'] if c else ['serial'])}
    seen={};bytecounts=[0,1585152,3170304,6340608]
    for row in samples:
        key=(int(row['rep']),int(row['case']),row['mode'])
        if key not in want or key in seen:raise ValueError('sample set')
        rep,c,mode=key;seen[key]=row
        if row['crc']!=cases[c]['crc'] or int(row['bytes'])!=bytecounts[c]:raise ValueError('output parity/budget')
        total=int(row['total_ticks']);wait=int(row['wait_ticks']);kn=int(row['knowledge_ticks'])
        if total<=0 or ((int(row['end'])-int(row['start']))&0xffffffff)!=total:raise ValueError('tick arithmetic')
        counts=[int(row[n]) for n in ['wait_ticks','knowledge_ticks','prefetch_window_ticks','resident_stage_ticks','kn_norm_ticks','kn_quant_ticks','kn_gemv_ticks','kn_epilogue_ticks','kn_act_ticks']]
        if min(counts)<0 or int(row['resident_stage_ticks'])+wait+kn>total:raise ValueError('overlapping stage accounting')
        if sum(int(row[n]) for n in ['kn_norm_ticks','kn_quant_ticks','kn_gemv_ticks','kn_epilogue_ticks','kn_act_ticks'])>kn:raise ValueError('knowledge accounting')
        p=rep*7+(2*c-1+(mode=='overlap') if c else 0)
        matching=[st for st in stages if int(st['p'])==p]
        keys='embed norm quant gemv epilogue rope kvstore aquant akey asoft aval afin act head argmax engram'.split()
        if len(matching)!=1 or matching[0]['scope']!='decode' or matching[0]['tokens']!='1' or set(matching[0])!=set(keys+['p','scope','tokens']):raise ValueError('v1 stage row missing/shape')
        st=matching[0];nums=[int(st[k]) for k in keys]
        if min(nums)<0 or sum(nums)!=int(row['resident_stage_ticks'])+sum(int(row[n]) for n in ['kn_norm_ticks','kn_quant_ticks','kn_gemv_ticks','kn_epilogue_ticks','kn_act_ticks']):raise ValueError('v1 composed-stage accounting')
        if (c==0 and (wait or kn)) or (c and (wait<=0 or kn<=0)):raise ValueError('missing work')
    if len(stages)!=len(want):raise ValueError('v1 stage count')
    if set(seen)!=want:raise ValueError('incomplete sample set')
    factor=1000/46875000;results=[]
    for c in range(1,4):
        serial=[int(seen[rep,c,'serial']['total_ticks']) for rep in range(3)]
        over=[int(seen[rep,c,'overlap']['total_ticks']) for rep in range(3)]
        controls=[int(seen[rep,0,'serial']['total_ticks']) for rep in range(3)]
        dma=[int(seen[rep,c,'serial']['wait_ticks']) for rep in range(3)]
        results.append({'case':c,'bytes_per_token':bytecounts[c],
            'serial_ms':statistics.mean(serial)*factor,'overlap_ms':statistics.mean(over)*factor,
            'added_ms_per_token':statistics.mean(o-b for o,b in zip(over,controls))*factor,
            'realized_overlap_percent':100*sum(a-b for a,b in zip(serial,over))/sum(dma),
            'residual_wait_ms':statistics.mean(int(seen[rep,c,'overlap']['wait_ticks']) for rep in range(3))*factor,
            'serial_dma_wait_ms':statistics.mean(dma)*factor,
            'serial_samples_ms':[v*factor for v in serial],'overlap_samples_ms':[v*factor for v in over]})
    return {'schema':'t64-sol5-stream-ffn-physical-sram-v1','status':'accepted_bit_exact',
        'rom_sha256':sha(r),'sram_sha256':sha(save),'rdram_accounted_highwater_bytes':highwater,
        'resident_control_ms':statistics.mean(int(seen[rep,0,'serial']['total_ticks']) for rep in range(3))*factor,
        'cases':results,'contract':contract,'samples':samples,'envelope':env,'video':video,
        'overlap_definition':'(serial total - overlapped total) / serial DMA wait; includes contention; negative values retained',
        'limitation':'Synthetic full128 KV, trained resident core, synthetic unshared FFN banks, tiny embedding, head omitted; no head PI contention measurement.'}
