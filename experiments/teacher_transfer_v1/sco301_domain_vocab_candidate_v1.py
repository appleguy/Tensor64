#!/usr/bin/env python3
"""CPU-only experimental domain-augmented 16K tokenizer. NOT a healed model.
Promote original high-value word pieces by evicting train-unused non-special
pieces, retaining 124 native AddedTokens, byte coverage and merge closure.
All artifacts create-only. Do NOT change a running student/teacher checkpoint.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,collections
from pathlib import Path
from tokenizers import Tokenizer

SOURCE_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
TARGET_SHA="893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
SPLIT_SHA="467aac36a082f244c425a86a9ede0255109c7bbf990affbb55c96dff4dd9d0bb"
MANIFEST_SHA="4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011"
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(cond,why):
    if not cond:raise ValueError(why)

def measure(tok,documents):
    total=0;bad=0;uses=collections.Counter()
    for text in documents:
        ids=tok.encode(text,add_special_tokens=False).ids
        total+=len(ids);uses.update(ids)
        if tok.decode(ids,skip_special_tokens=False)!=text:bad+=1
    return {"total_tokens":total,"roundtrip_failures":bad,"unique_token_ids_used":len(uses)},uses

def make_candidate(src,tgt,critical,documents,swaps):
    require(8<=swaps<=64,"only bounded 8..64 piece trial")
    vocab_old=src.get_vocab(with_added_tokens=True)
    vocab_now=tgt.get_vocab(with_added_tokens=True)
    source_data=json.loads(src.to_str()); target_data=json.loads(tgt.to_str())
    specials={row["content"] for row in target_data["added_tokens"]}
    require(len(specials)==124 and specials=={x["content"] for x in source_data["added_tokens"]},"special token mismatch")
    before,uses=measure(tgt,documents)
    require(before["roundtrip_failures"]==0,"baseline roundtrip failed")
    # Ranking: count within intentionally small domain probes, then prioritize
    # wordlike pieces with direct old-token use rather than artificial syntax.
    gain=collections.Counter()
    priority=collections.Counter()
    for row in critical["terms"]:
        if row["category"] not in ("n64","persona","science","grammar"):continue
        # NEVER promote fragments of a fake foreign control-token spelling.
        # Native added tokens are separately preserved by ID.
        if ("<|" in row["text"] or "|>" in row["text"]) and row["text"] not in specials:continue
        if row["target_tokens"]<=row["source_tokens"]:continue
        for piece in row["missing_original_pieces"]:
            if piece not in vocab_now and piece in vocab_old and piece not in specials:
                priority[piece]+=1
                gain[piece]+=max(1,row["target_tokens"]-row["source_tokens"])
    chosen=sorted(priority,key=lambda p:(-priority[p],-gain[p],-len(p),p))[:swaps]
    require(len(chosen)==swaps,"not enough missing source pieces for selected swap size")
    raw_vocab=dict(target_data["model"]["vocab"])
    alphabet={piece for piece in raw_vocab if len(piece)==1}
    require(len(alphabet)==256,"original target no longer has all 256 byte symbols")
    # Evictions must avoid byte-symbol IDs, all native AddedTokens and every
    # token directly used by the authored domain probe corpus.
    domain_strings=[r["text"] for r in critical["terms"]]
    protected_ids={k for text in domain_strings for k in tgt.encode(text,add_special_tokens=False).ids}
    by_id={v:k for k,v in raw_vocab.items()}
    eligible=[]
    for row_id,piece in by_id.items():
        if piece in specials or len(piece)==1 or row_id in protected_ids:continue
        eligible.append((uses[row_id],row_id,piece))
    eligible.sort(key=lambda x:(x[0],-x[1]))
    require(len(eligible)>=swaps,"not enough safe rows")
    # Preserve those tokens receiving ANY real train exposures when possible.
    unused=[x for x in eligible if x[0]==0]
    require(len(unused)>=swaps,"insufficient train-unseen rows: change study size, do not silently evict used rows")
    evicted=unused[:swaps]
    changes=[]
    for piece,(_count,tid,oldpiece) in zip(chosen,evicted):
        require(oldpiece in raw_vocab and piece not in raw_vocab,"collision")
        del raw_vocab[oldpiece];raw_vocab[piece]=tid
        changes.append({"target_id":tid,"evicted_piece":oldpiece,
            "evicted_train_occurrences":0,"promoted_piece":piece,
            "original_source_id":vocab_old[piece],
            "domain_probe_frequency":priority[piece]})
    candidate=copy.deepcopy(target_data)
    candidate["model"]["vocab"]=raw_vocab
    merges=candidate["model"]["merges"]
    # Work with actual merge format (pairs stored as [left,right]).
    def valid(pair):
        if isinstance(pair,list):left,right=pair
        else:left,right=pair.split(" ",1)
        return left in raw_vocab and right in raw_vocab and left+right in raw_vocab
    candidate["model"]["merges"]=[x for x in merges if valid(x)]
    final=Tokenizer.from_str(json.dumps(candidate,ensure_ascii=False))
    require(final.get_vocab_size(with_added_tokens=True)==16384,"new candidate changed vocab count")
    require(all(final.token_to_id(x)==tgt.token_to_id(x) for x in specials),"special ID changed")
    require(all(final.id_to_token(i) is not None for i in range(16384)),"non-contiguous token IDs")
    after,_=measure(final,documents)
    probes_before,_=measure(tgt,domain_strings)
    probes_after,_=measure(final,domain_strings)
    require(after["roundtrip_failures"]==0 and probes_after["roundtrip_failures"]==0,"candidate lost byte roundtrip")
    return candidate,{"schema":"sco301-domain-vocab-experimental-v1","evidence":"HOST_CPU_UNCLEAN_NOT_INFERENCE",
        "swap_count":swaps,"changes":changes,"merge_count_old":len(merges),
        "merge_count_new":len(candidate["model"]["merges"]),
        "train_before":before,"train_after":after,
        "domain_before":probes_before,"domain_after":probes_after,
        "specials_preserved":len(specials),"byte_rows_preserved":256,
        "source_vocab_sha256":SOURCE_SHA,"previous_vocab_sha256":TARGET_SHA,
        "limitations":["This tokenizer has NO trained weights, model or Engram table",
        "Changed IDs require a new source-row transplant and retraining, not hot swapping",
        "Train-only gain and authored-probe gain do not establish source-independent merit",
        "Kept original tokenizer and all previous caches unchanged",
        "A no-merge or BPE closure change may alter other contexts; evaluate disjoint material before promotion"]}

def main():
    p=argparse.ArgumentParser()
    for name in ("source","target","critical","manifest","root","split","out_dir"):
        p.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    p.add_argument("--swaps",type=int,default=32)
    a=p.parse_args()
    require(not a.out_dir.exists(),"create-only output")
    for file,digest_expected in [(a.source,SOURCE_SHA),(a.target,TARGET_SHA),(a.manifest,MANIFEST_SHA),(a.split,SPLIT_SHA)]:
        require(digest(file)==digest_expected,"input source SHA changed: "+str(file))
    manifest=json.loads(a.manifest.read_text(encoding="utf-8"))
    split=json.loads(a.split.read_text(encoding="utf-8"))
    require(manifest["data_role"]=="train" and split["parent_train_manifest_sha256"]==MANIFEST_SHA,"role mismatch")
    optimization={x["item_key_sha256"] for x in split["optimization"]}
    documents=[]
    for row in manifest["selected_documents"]:
        if row["item_key_sha256"] not in optimization:continue
        f=a.root/row["normalized_path"]
        require(not f.is_symlink() and f.is_file() and a.root.resolve() in f.resolve().parents,
                "unsafe data path")
        raw=f.read_bytes();require(hashlib.sha256(raw).hexdigest()==row["normalized_sha256"],"source bytes differ")
        documents.append(raw.decode("utf-8"))
    require(len(documents)==200,"unexpected train partition")
    critical=json.loads(a.critical.read_text(encoding="utf-8"))
    src=Tokenizer.from_file(str(a.source));tgt=Tokenizer.from_file(str(a.target))
    new,receipt=make_candidate(src,tgt,critical,documents,a.swaps)
    a.out_dir.mkdir(parents=True)
    tok=a.out_dir/"candidate_tokenizer.json";receipt_file=a.out_dir/"receipt.json"
    with tok.open("x",encoding="utf-8") as f:json.dump(new,f,ensure_ascii=False)
    receipt["candidate_sha256"]=digest(tok)
    with receipt_file.open("x",encoding="utf-8") as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    print(json.dumps({"tokenizer":str(tok),"sha256":digest(tok),
        "train_tokens_before":receipt["train_before"]["total_tokens"],
        "train_tokens_after":receipt["train_after"]["total_tokens"],
        "domain_tokens_before":receipt["domain_before"]["total_tokens"],
        "domain_tokens_after":receipt["domain_after"]["total_tokens"],
        "merge_rules_removed":receipt["merge_count_old"]-receipt["merge_count_new"],
        "swaps":a.swaps,"scoring_or_inference_executed":False}))
if __name__=="__main__":main()
