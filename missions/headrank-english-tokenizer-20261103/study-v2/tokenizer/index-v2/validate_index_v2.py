#!/usr/bin/env python3
"""Write-once optional index v2; pinned v1 assets/data unchanged. HOST only."""
import argparse,collections,ctypes,hashlib,json,math,pathlib,platform,struct,subprocess,sys
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import study,verify_exports,tokenizers
from tokenizers import Tokenizer
MASK=0xffffffff
PINNED_SCRIPTS={'study.py':'0332f0960f8fcc5ab79f049c214dad4a0830cc77127c7853d913912de127c839','verify_exports.py':'2add5406156596dc514b70c8a150fc764c86bf2361e3ef34175a8d61dd810d82'}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def pin(p):
    p=pathlib.Path(p);return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
def dump(p,x):pathlib.Path(p).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def mix2(left,right):
    h=(left<<16)|right
    h^=h>>16;h=(h*0x7feb352d)&MASK
    h^=h>>15;h=(h*0x846ca68b)&MASK
    return h^(h>>16)
def mix1(left,right):return (((left<<16)|right)*2654435761)&MASK

def summary(hist):
    n=sum(hist.values());target=math.ceil(.95*n);seen=0;p95=None
    for value,count in sorted(hist.items()):
        seen+=count
        if p95 is None and seen>=target:p95=value
    return {'queries':n,'mean':sum(k*v for k,v in hist.items())/n if n else None,'p95':p95,'max':max(hist,default=None),'histogram':dict(sorted(hist.items()))}

class PythonBinary:
    """Direct binary reads; no pair dictionary on lookup path."""
    def __init__(self,blob,merge_blob,mix):
        self.blob=blob;self.merges=merge_blob;self.capacity=len(blob)//4;self.mix=mix
    def lookup(self,left,right):
        slot=self.mix(left,right)&(self.capacity-1)
        for n in range(1,self.capacity+1):
            entry=struct.unpack_from('>I',self.blob,slot*4)[0]
            if entry==0:return None,n
            assert 1<=entry<=len(self.merges)//6
            a,b,c=struct.unpack_from('>HHH',self.merges,6*(entry-1))
            if (a,b)==(left,right):return (entry-1,c),n
            slot=(slot+1)&(self.capacity-1)
        raise AssertionError('malformed index without empty slot')

class CBinary:
    """Compiled C binary lookup used by independent heap BPE encoder."""
    def __init__(self,lib,blob,merge_blob):
        self.lib=lib;self.slots=ctypes.create_string_buffer(blob);self.merges=ctypes.create_string_buffer(merge_blob)
        self.capacity=len(blob)//4;self.count=len(merge_blob)//6
        self.rank=ctypes.c_uint32();self.result=ctypes.c_uint16();self.probes=ctypes.c_uint32();self.reset()
    def reset(self):self.hits=collections.Counter();self.misses=collections.Counter()
    def lookup(self,left,right):
        found=self.lib.t64_merge_lookup_v2(self.slots,self.capacity,self.merges,self.count,left,right,ctypes.byref(self.rank),ctypes.byref(self.result),ctypes.byref(self.probes))
        if found<0:raise AssertionError('C lookup reports invalid/corrupt index')
        return ((self.rank.value,self.result.value) if found else None),self.probes.value
    def get(self,pair):
        result,n=self.lookup(*pair)
        (self.hits if result is not None else self.misses)[n]+=1
        return result
    def metrics(self):return {'hits':summary(self.hits),'misses':summary(self.misses),'combined':summary(self.hits+self.misses)}

def build_index(merges,capacity):
    table=[0]*capacity
    for ordinal,(a,b,_) in enumerate(merges):
        slot=mix2(a,b)&(capacity-1)
        while table[slot]:slot=(slot+1)&(capacity-1)
        table[slot]=ordinal+1
    return struct.pack('>'+str(capacity)+'I',*table)

def absent_pairs(vocab,truth,count=16384):
    pairs=[];seen=set();state=0x13579bdf
    while len(pairs)<count:
        state=(state+0x9e3779b9)&MASK;h=mix2(state>>16,state&65535)
        pair=(9+((h>>16)%(vocab-9)),9+((h&65535)%(vocab-9)))
        if pair not in truth and pair not in seen:seen.add(pair);pairs.append(pair)
    return pairs

def encode_set(cindex,pieces,base,tok,inputs):
    cindex.reset();nbytes=ntokens=0;digest=hashlib.sha256();maxheap=0;maxpush=0
    for data in inputs:
        ids,metric=verify_exports.encode_binary(data,base,cindex)
        expected=tok.encode(data.decode('ascii'),add_special_tokens=False).ids
        assert ids==expected,'C binary lookup BPE differs from Rust IDs'
        assert b''.join(pieces[i] for i in ids)==data,'shared-byte decode failure'
        digest.update(struct.pack('>I',len(data)));digest.update(data)
        nbytes+=len(data);ntokens+=len(ids)
        maxheap=max(maxheap,metric['maximum_heap_entries']);maxpush=max(maxpush,metric['total_heap_pushes'])
    return {'messages':len(inputs),'original_bytes':nbytes,'tokens':ntokens,'length_prefixed_text_sha256':digest.hexdigest(),'token_ids_match_Rust':True,'roundtrip_failures':0,'maximum_heap_entries_observed':maxheap,'max_heap_pushes_observed':maxpush,'C_binary_lookup_probes':cindex.metrics()}

def run(args):
    root=pathlib.Path(args.run).resolve();out=pathlib.Path(args.output).resolve();reportdir=pathlib.Path(args.report_dir).resolve()
    if out.exists():raise ValueError('write-once private output already exists')
    for leaf in ['REPORT.md','results.json','contract.json']:
        if (reportdir/leaf).exists():raise ValueError('write-once report exists: '+leaf)
    for name,expected in PINNED_SCRIPTS.items():assert sha(HERE.parent/name)==expected
    manifest=json.loads((root/'SHA256_MANIFEST.json').read_text())
    for rel,rec in manifest.items():
        p=root/rel;assert p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'],str(p)
    before={str(p):sha(p) for p in root.rglob('*') if p.is_file()}
    tracked_before={str(p):sha(p) for p in HERE.parent.iterdir() if p.is_file()}
    source=study.read_pin(args.source,study.SOURCE_SHA);_,dev,users,_=study.corpus(source)
    assert study.corpus_manifest(dev)['length_prefixed_records_sha256']=='b7ebd42010d2b7ba9b3184e1dd9e95151ab500a102ea0451a8e28ef9550e68c1'
    assert study.corpus_manifest(users)['length_prefixed_records_sha256']=='cab161ef0b601a94b140feb2d8af36d5976912e25ba8e4de80fe11af4a1e1e16'
    fixtures=[bytes(sorted(study.ALLOWED)),b'',b'a '*1024,b'\r\n\t    ']
    fixtures += [r['text'].encode('ascii') for r in study.probe_rows()]
    fixtures += [r['text'].encode('ascii')[:2048] for r in dev[:64]+users[:64]]
    assert hashlib.sha256(b''.join(struct.pack('>I',len(x))+x for x in fixtures)).hexdigest()=='8d1a0186a4241d70f3c5f1cc0d1c99836d98db3633d2e3388480759153185942'
    out.mkdir(parents=True);reportdir.mkdir(parents=True,exist_ok=True)
    csource=HERE/'hash_lookup_v2.c';binary=out/'hash_lookup_v2.dylib'
    command=['/usr/bin/cc','-std=c99','-O2','-Wall','-Wextra','-Werror','-dynamiclib',str(csource),'-o',str(binary)]
    compiled=subprocess.run(command,text=True,capture_output=True,check=True)
    lib=ctypes.CDLL(str(binary))
    lib.t64_pair_hash_v2.argtypes=[ctypes.c_uint16,ctypes.c_uint16];lib.t64_pair_hash_v2.restype=ctypes.c_uint32
    lib.t64_merge_lookup_v2.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint16,ctypes.c_uint16,ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint16),ctypes.POINTER(ctypes.c_uint32)]
    lib.t64_merge_lookup_v2.restype=ctypes.c_int
    vectors=[{'left':a,'right':b,'hash_uint32':mix2(a,b)} for a,b in [(0,0),(0,65535),(65535,0),(65535,65535),(1,0),(0,1),(0x1234,0xabcd)]]
    for v in vectors:assert lib.t64_pair_hash_v2(v['left'],v['right'])==v['hash_uint32']
    candidates=[]
    for old in json.loads((root/'results.json').read_text()):
        if not old['name'].startswith('english_ascii_'):continue
        name=old['name'];assets=root/(name+'_assets');tokenizer=root/(name+'.tokenizer.json')
        assert sha(tokenizer)==old['tokenizer_sha256']
        pieces,base,truth,_=verify_exports.load_assets(assets)
        merge_blob=(assets/'merge_order.u16be').read_bytes();merges=list(struct.iter_unpack('>HHH',merge_blob))
        v1blob=(assets/'merge_lookup.u32be').read_bytes();capacity=len(v1blob)//4
        blob=build_index(merges,capacity);assert blob==build_index(merges,capacity)
        target=out/name;target.mkdir();indexpath=target/'merge_lookup_v2.u32be';indexpath.write_bytes(blob)
        py1=PythonBinary(v1blob,merge_blob,mix1);py2=PythonBinary(indexpath.read_bytes(),merge_blob,mix2);c2=CBinary(lib,indexpath.read_bytes(),merge_blob)
        hist={k:collections.Counter() for k in ['v1_hits','v2_hits','v1_misses','v2_misses']}
        for rank,(a,b,c) in enumerate(merges):
            assert lib.t64_pair_hash_v2(a,b)==mix2(a,b)
            r1,n1=py1.lookup(a,b);r2,n2=py2.lookup(a,b);rc,nc=c2.lookup(a,b)
            assert r1==r2==rc==(rank,c) and n2==nc
            hist['v1_hits'][n1]+=1;hist['v2_hits'][n2]+=1
        misses=absent_pairs(old['vocab'],truth)
        for a,b in misses:
            assert lib.t64_pair_hash_v2(a,b)==mix2(a,b)
            r1,n1=py1.lookup(a,b);r2,n2=py2.lookup(a,b);rc,nc=c2.lookup(a,b)
            assert r1 is None and r2 is None and rc is None and n2==nc
            hist['v1_misses'][n1]+=1;hist['v2_misses'][n2]+=1
        tok=Tokenizer.from_file(str(tokenizer))
        encoded={label:encode_set(c2,pieces,base,tok,texts) for label,texts in [
            ('original_fixtures',fixtures),('dev_assistant',[r['text'].encode('ascii') for r in dev]),('dev_user',[r['text'].encode('ascii') for r in users])]}
        assert encoded['dev_assistant']['tokens']==old['dev_assistant']['tokens']
        assert encoded['dev_user']['tokens']==old['dev_user']['tokens']
        rejects=0
        for data in (b'\x00',b'\x7f',b'\x80',b'\xff',b'caf\xc3\xa9',*[x.encode() for x in study.CONTROLS]):
            try:verify_exports.encode_binary(data,base,c2)
            except (UnicodeDecodeError,ValueError):rejects+=1
            else:raise AssertionError('forbidden input accepted')
        assert rejects==14
        rec={'name':name,'vocab':old['vocab'],'tokenizer':pin(tokenizer),'source_v1_assets':{p.name:pin(p) for p in sorted(assets.iterdir()) if p.is_file()},
             'merge_count':len(merges),'capacity_slots':capacity,'occupied_slots':len(merges),'occupancy':len(merges)/capacity,'index_bytes':len(blob),'v2_index':pin(indexpath),
             'deployed_binary_assets_bytes':old['assets']['all_assets_bytes'],'binary_assets_delta_bytes':0,
             'uniform_merge_hit_probes':{'v1':summary(hist['v1_hits']),'v2':summary(hist['v2_hits'])},
             'deterministic_absent_pair_probes':{'v1':summary(hist['v1_misses']),'v2':summary(hist['v2_misses']),'pair_count':len(misses),'pair_u16be_sha256':hashlib.sha256(b''.join(struct.pack('>HH',*p) for p in misses)).hexdigest(),'description':'16384 distinct absent ordinary-token pairs; deterministic modulo-mapped hash sample, not exhaustive/adversarial or corpus-distributed'},
             'C_and_independent_Python_binary_lookup_equal':True,'index_rebuilt_byte_identical':True,'encoding_validation':encoded,'unsupported_or_reserved_rejections':rejects}
        dump(target/'manifest.json',rec);candidates.append(rec)
        print(json.dumps({'done':name,'v1_hit_mean':summary(hist['v1_hits'])['mean'],'v2_hit_mean':summary(hist['v2_hits'])['mean'],'v2_hit_p95':summary(hist['v2_hits'])['p95'],'v2_hit_max':summary(hist['v2_hits'])['max'],'C_lookup_Rust_ID_match':True}),flush=True)
    assert len(candidates)==6
    assert before=={str(p):sha(p) for p in root.rglob('*') if p.is_file()},'v1 run changed'
    for p,digest in tracked_before.items():assert sha(p)==digest,'v1 tracked file changed'
    contract={'schema':'t64-ascii-bpe-optional-merge-index-v2','status':'proposed research export; active ABI unchanged','version':2,'hash_name':'packed-u16-pair-xorshift-multiply32-v2','key':'((uint32)left << 16) | right','hash_steps':['h ^= h >> 16','h *= 0x7feb352d (mod 2^32)','h ^= h >> 15','h *= 0x846ca68b (mod 2^32)','h ^= h >> 16'],'initial_slot':'hash & (capacity - 1)','collision':'linear probe, wrap by mask; zero empty; no deletion/tombstones','slots':'capacity BE uint32 values, ordinal+1; zero=empty','capacity':'same v1 power-of-two capacity >= 2*merge_count','insertion_order':'ascending source merge ordinal','merge_records':'unchanged source BE uint16(left,right,result) triples, six bytes per rank','decode_and_token_semantics':'unchanged v1 tokenizer, pieces, offsets, base map, merge order, controls and text byte ABI','version_pairing':'v2 index requires v2 hash; verify version and all source hashes; never pair with v1 lookup','runtime_assets':'replace optional v1 index with v2, never sum both for one deployed configuration','metadata':'manifest/config version is host/export metadata until runtime packaging assigns actual bytes','no_teacher_translation_weights':True,'C_preconditions':'validated backing lengths/hashes/merge semantics and accessible arrays; no PI/cache driver implied','C_return':'1 found; 0 absent; -1 invalid/corrupt; probes includes terminating empty slot','hash_test_vectors':vectors,'N64_timing':'NOT MEASURED; HOST compiler only; target assembly, multiply latency, PI/cache and allocator lifetimes unqualified'}
    result={'schema':'t64-ascii-bpe-index-v2-HOST-results','evidence':'HOST','source':pin(args.source),'v1_manifest':pin(root/'SHA256_MANIFEST.json'),'v1_results':pin(root/'results.json'),'v1_files_unchanged':True,'preserved_v1_run_files':len(before),'preserved_v1_tracked_files':len(tracked_before),'source_code':[pin(HERE/'validate_index_v2.py'),pin(csource),pin(HERE.parent/'verify_exports.py'),pin(HERE.parent/'study.py')],'compile_command':command,'compiler_version':subprocess.run(['/usr/bin/cc','--version'],text=True,capture_output=True,check=True).stdout,'compiler_warnings':compiled.stderr,'HOST_library':pin(binary),'platform':platform.platform(),'python':sys.version,'tokenizers':tokenizers.__version__,'p95_definition':'nearest rank: smallest probe count covering at least ceil(.95*N) observations','new_tokenizer_fit':False,'GPU':False,'PHYS':'NOT RUN','candidates':candidates,'contract':contract}
    dump(out/'results.json',result);dump(out/'contract.json',contract);dump(reportdir/'results.json',result);dump(reportdir/'contract.json',contract)
    table=['| Candidate | Occupancy | V1 hit mean / p95 / max | V2 hit mean / p95 / max | V1 miss mean / p95 / max | V2 miss mean / p95 / max | Index bytes | Deployed assets |','|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda s:f"{s['mean']:.3f} / {s['p95']} / {s['max']}"
    for c in candidates:
        h=c['uniform_merge_hit_probes'];m=c['deterministic_absent_pair_probes']
        table.append(f"| {c['name']} | {100*c['occupancy']:.3f}% | {fmt(h['v1'])} | {fmt(h['v2'])} | {fmt(m['v1'])} | {fmt(m['v2'])} | {c['index_bytes']:,} | {c['deployed_binary_assets_bytes']:,} |")
    text='''# Optional merge-index v2: bounded HOST correction

V1 multiplied the packed left/right token pair and then masked its low bits. At the tested capacities this left inadequate mixing from the left ID and produced long probe chains. V2 applies three xor-right-shifts and two wrapping uint32 multiplications before masking. Only the optional index layout and corresponding lookup hash change. Training, token IDs, merge ranks, byte pieces, controls, decoder, base map and text ABI are unchanged.

The version contract is `contract.json`; `hash_lookup_v2.c` is a proposed C lookup. Its arithmetic has no division or 64-bit operations. Target compilation, VR4300 multiply latency and PI/cache behavior have not been measured. The routine assumes accessible validated arrays; it does not implement cartridge transfers, caching, framing or allocator policy. There is no N64 speed or residency claim.

## Probe distributions and export sizes

Every source merge pair was queried once for the hit distribution. Misses use 16,384 deterministic distinct absent ordinary-ID pairs per candidate. This sample is not exhaustive, adversarial or representative of generated text. p95 uses nearest rank. A probe is a slot read, including the terminating empty slot for a miss. Merge-record reads and PI costs are separate and unmeasured.

'''+ '\n'.join(table)+'''

Capacities, 32-bit slots and asset totals are identical to v1. A deployment uses one optional index version; preserved evidence does not require loading both. Version metadata must be charged if embedded in a runtime package. Decoder pieces and workspace estimates are unchanged. Fewer probes cannot be converted directly into N64 time: the hash adds arithmetic, and cache/PI costs are unknown.

## Independent actual-binary validation

Serialized v2 indices were reread and searched through both an independent Python binary lookup and the compiled C routine. Both matched every expected merge rank/result and every sampled miss, with identical probe counts. C hash values matched on all query pairs and seven boundary vectors. Every index rebuilt byte-identically.

The independent heap BPE encoder now calls the actual compiled C binary index for every adjacent-pair lookup instead of a pair dictionary. Each of six candidates matched Rust token IDs on the original 158 fixtures / 35,904 bytes, all 444 assistant development messages / 153,850 bytes and all 439 eligible user development messages / 101,662 bytes. Shared-byte decoder output was exact. All 14 unsupported/reserved rejection checks passed. Results include separate hit/miss and combined probe distributions for these actual encoding workloads.

The same corpus and all v1 coverage/quality limitations apply. No fitting, GPU work, corpus generation, quality evaluation or physical test occurred. This repairs an export implementation issue; it does not justify replacing rank-128/16K. Preserve the v1 report and cite this append-only correction for v2 index behavior.

## Reproduction and preservation

Run the existing tokenizers Python environment on `validate_index_v2.py --run <private-run01> --source <original-candidate-jsonl> --output <new-private-directory> --report-dir <new-report-directory>`. Outputs are write-once. The script checks every member of the v1 manifest, reuses all six native candidates, then requires identical hashes for every original run file and every preexisting top-level tokenizer file. Source SHA256 remains `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94`.

`results.json` pins source scripts, compiler/library, manifests, six original tokenizers, all source assets and new indices. Private outputs contain learned index arrays; tracked code/results contain no raw corpus, learned pieces or merge records. C is HOST compiled with strict warnings, not target compiled or timed.

## V2 index identities

| Candidate | SHA256 |
|---|---|
'''
    for c in candidates:text+=f"| {c['name']} | {c['v2_index']['sha256']} |\n"
    (reportdir/'REPORT.md').write_text(text)
    dump(out/'SHA256_MANIFEST.json',{str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps({'complete':True,'candidates':len(candidates),'report_dir':str(reportdir),'private_output':str(out),'all_v1_files_preserved':True}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--report-dir',required=True)
    run(p.parse_args())
