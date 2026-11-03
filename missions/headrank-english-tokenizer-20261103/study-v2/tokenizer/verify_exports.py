#!/usr/bin/env python3
"""Independent binary BPE reference; HOST correctness only, no N64 cycle claim."""
import argparse, hashlib, heapq, json, statistics, struct, time
from pathlib import Path
import study
from tokenizers import Tokenizer

def load_assets(root):
    root=Path(root)
    b=(root/'decoder_offsets.u32be').read_bytes()
    offsets=struct.unpack('>'+str(len(b)//4)+'I',b)
    pool=(root/'decoder_pool.bin').read_bytes()
    assert offsets[0]==0 and offsets[-1]==len(pool)
    assert all(a<=b for a,b in zip(offsets,offsets[1:]))
    pieces=[pool[a:b] for a,b in zip(offsets,offsets[1:])]
    assert all(pieces[i]==b'' for i in range(9))
    assert all(p and all(x in study.ALLOWED for x in p) for p in pieces[9:])
    base=struct.unpack('>128H',(root/'ascii_base_ids.u16be').read_bytes())
    assert len(set(base[x] for x in study.ALLOWED))==98
    for b in range(128):
        assert base[b]==65535 if b not in study.ALLOWED else pieces[base[b]]==bytes([b])
    merges=list(struct.iter_unpack('>HHH',(root/'merge_order.u16be').read_bytes()))
    assert len(merges)==len(pieces)-107
    pairs={}
    available={base[b] for b in study.ALLOWED}
    for rank,(a,b,c) in enumerate(merges):
        assert a in available and b in available and c not in available
        assert pieces[c]==pieces[a]+pieces[b]
        assert (a,b) not in pairs
        pairs[a,b]=(rank,c);available.add(c)
    assert len(available)==len(pieces)-9
    table_blob=(root/'merge_lookup.u32be').read_bytes()
    table=struct.unpack('>'+str(len(table_blob)//4)+'I',table_blob)
    assert len(table)&(len(table)-1)==0
    assert sorted(x for x in table if x)==list(range(1,len(merges)+1))
    probes=[]
    for ordinal,(a,b,_) in enumerate(merges):
        slot=((((a<<16)|b)*2654435761)&0xffffffff)&(len(table)-1);n=1
        while table[slot]!=ordinal+1:
            assert table[slot]!=0
            slot=(slot+1)&(len(table)-1);n+=1
            assert n<=len(table)
        probes.append(n)
    return pieces,base,pairs,{'lookup_mean_probes':statistics.mean(probes),'lookup_max_probes':max(probes)}

def encode_binary(data,base,pairs):
    text=data.decode('ascii');study.validate_text(text)
    ids=[base[b] for b in data];n=len(ids)
    previous=[i-1 for i in range(n)];following=[i+1 for i in range(n)]
    if n:following[-1]=-1
    live=[True]*n;queue=[];max_heap=0;pushes=0
    def enqueue(i):
        nonlocal max_heap,pushes
        if i<0:return
        j=following[i]
        if j<0:return
        entry=pairs.get((ids[i],ids[j]))
        if entry is not None:
            heapq.heappush(queue,(entry[0],i,j,ids[i],ids[j],entry[1]))
            pushes+=1;max_heap=max(max_heap,len(queue))
    for i in range(n):enqueue(i)
    while queue:
        rank,i,j,a,b,c=heapq.heappop(queue)
        if not live[i] or not live[j] or following[i]!=j or ids[i]!=a or ids[j]!=b:continue
        ids[i]=c;live[j]=False;following[i]=following[j]
        if following[j]>=0:previous[following[j]]=i
        enqueue(previous[i]);enqueue(i)
    return [ids[i] for i in range(n) if live[i]],{'input_bytes':n,'maximum_heap_entries':max_heap,'total_heap_pushes':pushes}

def main(args):
    root=Path(args.run);output=Path(args.output)
    if output.exists():raise ValueError('write-once output exists')
    source=study.read_pin(args.source,study.SOURCE_SHA)
    tr,dev,users,_=study.corpus(source)
    # Same finite deterministic fixtures for every candidate; raw text remains private.
    fixtures=[bytes(sorted(study.ALLOWED)),b'',b'a '*1024,b'\r\n\t    ']
    fixtures += [r['text'].encode('ascii') for r in study.probe_rows()]
    fixtures += [r['text'].encode('ascii')[:2048] for r in dev[:64]+users[:64]]
    common=b''.join(fixtures)
    reports=[]
    for result in json.loads((root/'results.json').read_text()):
        if not result['name'].startswith('english_ascii_'):continue
        name=result['name'];artifact=root/(name+'_assets')
        pieces,base,pairs,index_metrics=load_assets(artifact)
        tok=Tokenizer.from_file(str(root/(name+'.tokenizer.json')))
        mismatches=[];metrics=[];enc_ns=[];dec_ns=[]
        for ix,data in enumerate(fixtures):
            start=time.perf_counter_ns();ids,metric=encode_binary(data,base,pairs);enc_ns.append(time.perf_counter_ns()-start)
            expected=tok.encode(data.decode('ascii'),add_special_tokens=False).ids
            if ids!=expected:mismatches.append(ix)
            start=time.perf_counter_ns();decoded=b''.join(pieces[i] for i in ids);dec_ns.append(time.perf_counter_ns()-start)
            assert decoded==data;metrics.append(metric)
        assert not mismatches, name+': binary reference differs from Rust BPE'
        rejects=0
        for data in (b'\x00',b'\x7f',b'\x80',b'\xff',b'caf\xc3\xa9',*[x.encode() for x in study.CONTROLS]):
            try:encode_binary(data,base,pairs)
            except (UnicodeDecodeError,ValueError):rejects+=1
            else:raise AssertionError('forbidden input accepted')
        reports.append({'name':name,'evidence':'HOST','fixtures':len(fixtures),'common_fixture_bytes':len(common),
                        'length_prefixed_fixture_sha256':study.sha(b''.join(struct.pack('>I',len(x))+x for x in fixtures)),
                        'ids_match_Rust_tokenizers':True,'byte_roundtrip_failures':0,'unsupported_or_reserved_rejections':rejects,
                        'reference_encode_total_ms':sum(enc_ns)/1e6,'reference_decode_total_ms':sum(dec_ns)/1e6,
                        'reference_encode_MB_per_s':len(common)/(sum(enc_ns)/1e9)/1e6,
                        'reference_decode_MB_per_s':len(common)/(sum(dec_ns)/1e9)/1e6,
                        'maximum_input_bytes':max(x['input_bytes'] for x in metrics),
                        'maximum_heap_entries':max(x['maximum_heap_entries'] for x in metrics),
                        'max_total_heap_pushes':max(x['total_heap_pushes'] for x in metrics),**index_metrics})
    study.dump(output,{'schema':'t64-ascii-bpe-export-check-v1','script_sha256':study.sha(Path(__file__).read_bytes()),
                       'report_kind':'Independent binary artifact validation; Python HOST reference, not N64 firmware',
                       'results':reports})
    print(json.dumps({'verified_candidates':len(reports),'all_ids_match_Rust':True,'output':str(output)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    main(p.parse_args())
