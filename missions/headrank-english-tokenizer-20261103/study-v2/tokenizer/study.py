#!/usr/bin/env python3
"""CPU-only, write-once HOST comparison. Raw text and fitted artifacts stay private."""
import argparse, collections, hashlib, heapq, json, math, os, platform, re, statistics, struct, sys, time
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, AddedToken
SOURCE_SHA = "33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94"
BASE_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
TRAIN_SOURCES = ("smol-magpie-ultra-short", "smol-contraints")
DEV_SOURCES = ("openhermes-50k", "everyday-conversations", "explore-instruct-rewrite")
ALLOWED = set(range(32, 127)) | {9, 10, 13}
CONTROL_NAMES = ("bos", "eos", "eot", "pad", "system", "user", "assistant", "think_start", "think_end")
CONTROLS = tuple("<|t64_" + name + "|>" for name in CONTROL_NAMES)
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
PROBES = {
    "prose": [
        "The small library opened at nine. Rain tapped against the windows as a reader turned the page.",
        "A useful explanation should state its assumptions, give an example, and distinguish evidence from uncertainty.",
        "Although the recipe looked complicated, the vegetables needed only a little oil, salt, and time."
    ],
    "dialogue": [
        "Could you help me plan tomorrow? I have twenty minutes before lunch.\nCertainly. What needs to be finished first?",
        "I'm not sure I understand. Does 'later' mean this afternoon or next week?\nThis afternoon, after three.",
        "Thanks! One more question: why does the result change when the input is empty?"
    ],
    "factual_prompts": [
        "What is the capital of France? Explain why water freezes at a different temperature when salt is added.",
        "Who wrote Pride and Prejudice, and in which century did Jane Austen live?",
        "Describe how a Nintendo 64 cartridge transfers a block of data into main memory."
    ],
    "names": [
        "Zoe McAllister, Adebayo Okonkwo, Srinivasa Ramanujan, Ng Chee Meng, Wroclaw, Siobhan O'Connor.",
        "MacDonald and McDonald are different spellings. So are Annabelle, Anabel, Annabel, and Anna-Belle.",
        "Tensor64, SummerCart64, Scotts-Mac-Pro.local, RDRAM, RSP, GEMV, ASCII, UTF-8."
    ],
    "numbers": [
        "0 1 7 10 99 100 127 128 192 256 1024 8192 12288 16384 24576 32768",
        "The invoice total is $1,234.56. The ratio is 0.000125; the change is -3.75%.",
        "2026-11-03 18:45:09; ID 8046912357; telephone +1-202-555-0148; 6.022e23; 3/7."
    ],
    "punctuation": [
        "Yes... really? 'Single quotes,' \"double quotes,\" (parentheses), [brackets], and {braces}.",
        "alpha/beta | a+b=c | x*y-z | 50% | @user #topic & more; one: two!",
        "Line one.\nLine two.\r\n\tIndented line.  Two spaces."
    ],
    "markdown": [
        "# Heading\n\n- First item\n- Second item\n\n**Bold** and *italic*, with `inline code`.\n",
        "| Name | Value |\n|---|---:|\n| rank | 192 |\n\n[link](https://example.org/a?b=1)\n",
        "~~~python\nfor n in range(3):\n    print(n + 1)\n~~~\n\n> A short quotation.\n"
    ],
    "long_tail": [
        "antidisestablishmentarianism counterrevolutionaries electroencephalographically pseudopseudohypoparathyroidism",
        "unhappiness reinterpretable mischaracterization decentralization retraining disambiguation",
        "qzvax McXylopherson 00000000000000000001 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    ],
    "literal_teacher_markers": [
        "<|im_start|>user\nThis spelling is literal text in the new ABI.<|im_end|>",
        "[INST] Explain this literal tag. [/INST] <think>not a native control token</think>"
    ]
}
def sha(data): return hashlib.sha256(data).hexdigest()
def read_pin(path, expected):
    data = Path(path).read_bytes()
    if sha(data) != expected: raise ValueError("Source hash mismatch: " + str(path))
    return data
def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def byte_alphabet():
    initial = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    values, extra = list(initial), 0
    for b in range(256):
        if b not in initial:
            initial.append(b); values.append(256 + extra); extra += 1
    forward = dict(zip(initial, map(chr, values)))
    return forward, {v:k for k,v in forward.items()}
BYTE_GLYPH, GLYPH_BYTE = byte_alphabet()
def validate_text(text):
    if any(ord(c) not in ALLOWED for c in text): raise ValueError("unsupported byte")
    if any(c in text for c in CONTROLS): raise ValueError("reserved native control spelling")
def encode_text(tok, text, native):
    if native: validate_text(text)
    return tok.encode(text, add_special_tokens=False).ids
def q(values, p):
    if not values: return None
    v = sorted(values); pos = (len(v)-1)*p
    a,b = math.floor(pos), math.ceil(pos)
    return v[a] + (v[b]-v[a])*(pos-a)
def lengths(values):
    return {"min":min(values,default=None),"p50":q(values,.5),"p90":q(values,.9),
            "p95":q(values,.95),"p99":q(values,.99),"max":max(values,default=None)}
def corpus_manifest(rows):
    h=hashlib.sha256()
    for r in rows:
        for s in (str(r["id"]),r["source"],r["role"],r["text"]):
            b=s.encode("utf-8"); h.update(len(b).to_bytes(8,"big")); h.update(b)
    return {"messages":len(rows),"original_bytes":sum(len(x["text"].encode("utf-8")) for x in rows),
            "length_prefixed_records_sha256":h.hexdigest(),
            "by_source":dict(collections.Counter(r["source"] for r in rows))}
def corpus(source):
    records=[json.loads(line) for line in source.decode("utf-8").splitlines()]
    tr, dev, users, rejected = [], [], [], collections.Counter()
    for d in records:
        if d["source"] not in TRAIN_SOURCES + DEV_SOURCES: raise ValueError("unexpected source")
        for ix,m in enumerate(d["messages"]):
            role=m.get("role"); text=m.get("content","")
            if not isinstance(text,str) or not text: rejected["empty_or_nonstring"]+=1; continue
            try: validate_text(text)
            except ValueError: rejected[role+"_unsupported_or_reserved"]+=1; continue
            item={"id":str(d["id"])+":"+str(ix),"source":d["source"],"role":role,"text":text}
            if role=="assistant":
                (tr if d["source"] in TRAIN_SOURCES else dev).append(item)
            elif role=="user" and d["source"] in DEV_SOURCES: users.append(item)
    dev_hashes={sha(r["text"].encode()) for r in dev+users}
    removed=[r for r in tr if sha(r["text"].encode()) in dev_hashes]
    tr=[r for r in tr if sha(r["text"].encode()) not in dev_hashes]
    return tr,dev,users,{"source_dialogues":len(records),"rejected":dict(rejected),
                       "train_exact_messages_removed_against_dev_user_and_assistant":len(removed),
                       "semantic_near_duplicate_audit":"NOT PERFORMED"}
def native_tokenizer(texts, vocab, max_length=None):
    tok=Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    tok.decoder=decoders.ByteLevel()
    kwargs={"vocab_size":vocab,"min_frequency":2,"show_progress":False,
            "special_tokens":[AddedToken(c,special=True,normalized=False) for c in CONTROLS],
            "initial_alphabet":[BYTE_GLYPH[b] for b in sorted(ALLOWED)]}
    if max_length is not None: kwargs["max_token_length"]=max_length
    tok.train_from_iterator(texts,trainers.BpeTrainer(**kwargs))
    for i,c in enumerate(CONTROLS): assert tok.token_to_id(c)==i
    if tok.get_vocab_size()!=vocab: raise ValueError("requested vocabulary not reached")
    return tok
def piece_bytes(obj, native):
    special={x["id"] for x in obj["added_tokens"] if x.get("special")}
    result=[None]*len(obj["model"]["vocab"])
    for glyph,i in obj["model"]["vocab"].items():
        result[i]=b"" if i in special else bytes(GLYPH_BYTE[c] for c in glyph)
    if native:
        assert all(all(b in ALLOWED for b in raw) for raw in result)
        assert len(special)==9
    return result
def export_native(tok, directory):
    obj=json.loads(tok.to_str()); vocab=obj["model"]["vocab"]; pieces=piece_bytes(obj,True)
    offsets=[0]; pool=bytearray()
    for raw in pieces: pool.extend(raw); offsets.append(len(pool))
    merges=[]
    for m in obj["model"]["merges"]:
        a,b=m if isinstance(m,list) else m.split(" ")
        merges.append((vocab[a],vocab[b],vocab[a+b]))
    directory.mkdir()
    (directory/"decoder_offsets.u32be").write_bytes(struct.pack(">"+str(len(offsets))+"I",*offsets))
    (directory/"decoder_pool.bin").write_bytes(pool)
    (directory/"merge_order.u16be").write_bytes(b"".join(struct.pack(">HHH",*m) for m in merges))
    base=[vocab[BYTE_GLYPH[b]] if b in ALLOWED else 65535 for b in range(128)]
    (directory/"ascii_base_ids.u16be").write_bytes(struct.pack(">128H",*base))
    # A deterministic optional pair hash index: slot stores merge ordinal+1, zero=empty.
    capacity=1
    while capacity<2*len(merges): capacity*=2
    table=[0]*capacity
    for ordinal,(left,right,_) in enumerate(merges):
        key=(left<<16)|right; slot=((key*2654435761)&0xffffffff)&(capacity-1)
        while table[slot]: slot=(slot+1)&(capacity-1)
        table[slot]=ordinal+1
    (directory/"merge_lookup.u32be").write_bytes(struct.pack(">"+str(capacity)+"I",*table))
    manifests={p.name:{"bytes":p.stat().st_size,"sha256":sha(p.read_bytes())} for p in sorted(directory.iterdir())}
    return {"files":manifests,"decoder_bytes":len(pool)+4*len(offsets),
            "encoder_merge_bytes":len(merges)*6,"encoder_base_bytes":256,
            "encoder_optional_hash_index_bytes":capacity*4,
            "all_assets_bytes":sum(x["bytes"] for x in manifests.values()),
            "noncontrol_piece_length_bytes":lengths([len(x) for x in pieces if x]),
            "native_control_count":9,"ascii_base_count":98,"merges":len(merges)}
def host_timing(tok, rows, native):
    # A common deterministic <=128 KiB original-byte prefix, with complete messages.
    subset=[]; nb=0
    for r in rows:
        if nb>=131072: break
        subset.append(r["text"]); nb+=len(r["text"].encode())
    encoded=[encode_text(tok,x,native) for x in subset]
    expected=[x for x in subset]
    for ids,text in zip(encoded,expected):
        assert tok.decode(ids,skip_special_tokens=False)==text
    encode_ns=[]; decode_ns=[]; guard_ns=[]
    for _ in range(6):
        t=time.perf_counter_ns()
        if native:
            for s in subset: validate_text(s)
        guard_ns.append(time.perf_counter_ns()-t)
        t=time.perf_counter_ns()
        ids=[tok.encode(x,add_special_tokens=False).ids for x in subset]
        encode_ns.append(time.perf_counter_ns()-t)
        t=time.perf_counter_ns()
        decoded=[tok.decode(x,skip_special_tokens=False) for x in ids]
        decode_ns.append(time.perf_counter_ns()-t)
        assert decoded==expected
    e=statistics.median(encode_ns[1:]); d=statistics.median(decode_ns[1:]); g=statistics.median(guard_ns[1:])
    return {"evidence":"HOST","messages":len(subset),"original_bytes":nb,
            "timing_repetitions":5,"warmup_repetitions":1,
            "encode_median_ms":e/1e6,"decode_median_ms":d/1e6,
            "encode_MB_per_s":nb/(e/1e9)/1e6,"decode_MB_per_s":nb/(d/1e9)/1e6,
            "strict_native_guard_median_ms":g/1e6 if native else None,
            "encode_including_python_guard_MB_per_s":nb/((e+g)/1e9)/1e6 if native else None,
            "host":"Scotts-Mac-Pro.local","runtime":"Rust tokenizers via Python; guard in Python",
            "N64_cycles":"NOT MEASURED"}
def measure(tok, rows, native, train_counts=None):
    sizes=[]; totals=collections.Counter(); sources={}
    one_byte_tokens=0; rare=0; unseen=0; mismatch=0
    obj=json.loads(tok.to_str()); pieces=piece_bytes(obj,native)
    for r in rows:
        text=r["text"]; ids=encode_text(tok,text,native); sizes.append(len(ids))
        if tok.decode(ids,skip_special_tokens=False)!=text: mismatch+=1
        nb=len(text.encode("utf-8")); totals["bytes"]+=nb; totals["tokens"]+=len(ids)
        counter=sources.setdefault(r["source"],collections.Counter())
        counter["bytes"]+=nb; counter["tokens"]+=len(ids); counter["messages"]+=1
        for i in ids:
            one_byte_tokens+=len(pieces[i])==1
            if train_counts is not None:
                rare+=train_counts[i]<=5; unseen+=train_counts[i]==0
    n=totals["tokens"]
    return {"messages":len(rows),"original_bytes":totals["bytes"],"tokens":n,
            "bytes_per_token":totals["bytes"]/n if n else None,"sequence_tokens":lengths(sizes),
            "single_byte_piece_token_fraction":one_byte_tokens/n if n else None,
            "train_frequency_le5_token_fraction":rare/n if train_counts is not None and n else None,
            "unseen_in_train_token_fraction":unseen/n if train_counts is not None and n else None,
            "exact_roundtrip_failures":mismatch,"by_source":{
                s:dict(c,bytes_per_token=c["bytes"]/c["tokens"]) for s,c in sources.items()}}
def word_tail(tok, tr, dev, native):
    counts=collections.Counter(w.lower() for r in tr for w in WORD.findall(r["text"]))
    buckets={"unseen":[], "train_count_1_to_5":[], "train_count_gt5":[]}
    for r in dev:
        for word in WORD.findall(r["text"]):
            freq=counts[word.lower()]; key="unseen" if freq==0 else "train_count_1_to_5" if freq<=5 else "train_count_gt5"
            buckets[key].append(len(encode_text(tok,word,native)))
    return {k:{"word_occurrences":len(v),"isolated_tokens_per_word":lengths(v),
               "mean_isolated_tokens_per_word":statistics.mean(v) if v else None} for k,v in buckets.items()}
def probe_rows():
    return [{"id":str(i),"source":category,"role":"probe","text":t}
            for category,texts in PROBES.items() for i,t in enumerate(texts)]
def boundary_tests(tok):
    failures=[]; count=0
    fixtures=[bytes(sorted(ALLOWED)).decode("ascii"),"","a "*1024,"\r\n\t    "] + [x["text"] for x in probe_rows()]
    for text in fixtures:
        count+=1
        try:
            ids=encode_text(tok,text,True)
            assert tok.decode(ids,skip_special_tokens=False)==text
            assert b"".join(piece_bytes(json.loads(tok.to_str()),True)[i] for i in ids)==text.encode("ascii")
        except Exception as e: failures.append(str(e))
    for text in ("café","🙂","\x00","\x0b","\x7f",*CONTROLS):
        count+=1
        try: encode_text(tok,text,True); failures.append("accepted forbidden fixture")
        except ValueError: pass
    for i,s in enumerate(CONTROLS):
        count+=1
        if tok.token_to_id(s)!=i: failures.append("bad native control id")
    return {"cases":count,"failures":failures}
def run(args):
    out=Path(args.output)
    if out.exists(): raise ValueError("write-once output already exists")
    out.mkdir(parents=True)
    source=read_pin(args.source,SOURCE_SHA); baseline=read_pin(args.baseline,BASE_SHA)
    tr,dev,users,boundary=corpus(source)
    native_texts=[r["text"] for r in tr]
    dump(out/"input_manifest.json",{
        "evidence":"HOST","source_path":args.source,"source_sha256":SOURCE_SHA,
        "source_bytes":len(source),"baseline_path":args.baseline,"baseline_sha256":BASE_SHA,
        "declared_parent_revision":"f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
        "declared_parent_train_sha256":"af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e",
        "parent_train_hash_recomputed":False,
        "data_admission":"CANDIDATE_ONLY; source-family-disjoint research development; no semantic dedup or rights clearance asserted",
        "train_sources":TRAIN_SOURCES,"dev_sources":DEV_SOURCES,
        "corpus_boundaries":boundary,"train_assistant":corpus_manifest(tr),
        "dev_assistant":corpus_manifest(dev),"dev_user":corpus_manifest(users),
        "synthetic_probes":corpus_manifest(probe_rows()),
        "python":sys.version,"platform":platform.platform(),"tokenizers":tokenizers.__version__,
        "script_sha256":sha(Path(__file__).read_bytes())})
    arms=[("teacher_subset_16384",None,None)] + [
        ("english_ascii_"+str(v)+"_uncapped",v,None) for v in (8192,12288,16384,24576,32768)] + [
        ("english_ascii_16384_cap48",16384,48)]
    all_results=[]
    for name,size,cap in arms:
        print("START "+name,flush=True); t=time.perf_counter()
        native=size is not None
        tok=native_tokenizer(native_texts,size,cap) if native else Tokenizer.from_str(baseline.decode())
        train_s=time.perf_counter()-t
        path=out/(name+".tokenizer.json")
        if native: tok.save(str(path))
        else: path.write_bytes(baseline)
        obj=json.loads(path.read_text())
        counts=collections.Counter(i for text in native_texts for i in encode_text(tok,text,native))
        data={"name":name,"evidence":"HOST","vocab":tok.get_vocab_size(),"max_token_length_profile":cap,
              "fit_seconds":train_s if native else None,"tokenizer_sha256":sha(path.read_bytes()),
              "tokenizer_json_bytes":path.stat().st_size,
              "train_token_count":sum(counts.values()),
              "unused_training_token_count":tok.get_vocab_size()-len(counts),
              "dev_assistant":measure(tok,dev,native,counts),"dev_user":measure(tok,users,native,counts),
              "synthetic_probes":measure(tok,probe_rows(),native,counts),
              "word_tail":word_tail(tok,tr,dev,native),
              "host_timing":host_timing(tok,dev,native),
              "assets":export_native(tok,out/(name+"_assets")) if native else {
                  "decoder_bytes":sum(map(len,piece_bytes(obj,False)))+4*(tok.get_vocab_size()+1),
                  "noncontrol_piece_length_bytes":lengths([len(x) for x in piece_bytes(obj,False) if x])},
              "boundary_tests":boundary_tests(tok) if native else None,
              "N64_encoder_decoder":"UNMEASURED","trained_student_quality":"UNMEASURED"}
        dump(out/(name+".result.json"),data); all_results.append(data)
        print(json.dumps({"done":name,"assistant_bpt":data["dev_assistant"]["bytes_per_token"],
                          "tokens":data["dev_assistant"]["tokens"],"fit_seconds":train_s,
                          "roundtrip_failures":data["dev_assistant"]["exact_roundtrip_failures"]}),flush=True)
        dump(out/"results.json",all_results)
    # Train one replay to verify exact artifact stability in this installed library.
    tok=native_tokenizer(native_texts,16384,None)
    path=out/"english_ascii_16384_uncapped.replay.tokenizer.json"; tok.save(str(path))
    original=next(x for x in all_results if x["name"]=="english_ascii_16384_uncapped")
    dump(out/"determinism.json",{"replay_sha256":sha(path.read_bytes()),"original_sha256":original["tokenizer_sha256"],
                                 "byte_identical":sha(path.read_bytes())==original["tokenizer_sha256"]})
    manifest={p.relative_to(out).as_posix():{"bytes":p.stat().st_size,"sha256":sha(p.read_bytes())}
              for p in sorted(out.rglob("*")) if p.is_file()}
    dump(out/"SHA256_MANIFEST.json",manifest)
    print("COMPLETE "+str(out),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True); parser.add_argument("--baseline",required=True)
    parser.add_argument("--output",required=True)
    run(parser.parse_args())
