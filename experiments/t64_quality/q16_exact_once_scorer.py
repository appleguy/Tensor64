#!/usr/bin/env python3
"""Q16 BPB v1: source-grounded 256-token chunk reset plan and exact-once score verifier.
CPU-only plan never persists source text, tokens or probabilities; model adapter
uses iter_source_docs() and windows() to generate x/y for forward scoring.
No model is executed here. Windows are exact target positions, no overlaps.
"""
import argparse, hashlib, json, math, os, struct
from pathlib import Path

POLICY="Q16_BPB_256_CHUNK_RESET_EOS0_BOS_NO_EOS_TARGET_v1"
ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018")
T8=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1/tokenizer.json")
T16=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json")

def need(x,msg):
    if not x: raise ValueError(msg)
def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()
def tok_digest(ids):
    need(all(type(i)==int and 0<=i<16384 for i in ids),"token ID invalid")
    return sha_bytes(struct.pack("<"+str(len(ids))+"H",*ids))
def windows(docsha, ids, byte_count=None):
    """Scorer must feed logits at each x index to the corresponding y target.
    Engram state, KV, attention and positions begin new at each window.
    """
    need(isinstance(docsha,str) and len(docsha)==64,"doc SHA")
    need(len(ids)>0 and all(type(x)==int and 2<=x<16384 for x in ids),
         "text tokens must exclude EOS0/PAD1")
    for w,start in enumerate(range(0,len(ids),256)):
        y=ids[start:start+256]
        x=[0]+y[:-1] # EOS0 is the BOS pseudo-input, never target.
        need(len(x)==len(y) and 1<=len(y)<=256,"window size")
        yield {"doc_sha256":docsha,"window":w,"start":start,"end":start+len(y),
               "target_count":len(y),"input_sha256":tok_digest(x),
               "target_sha256":tok_digest(y),"engram_reset":True,
               "attention_reset":True,"position_base":0}, x, y

def iter_source_docs(candidate_path, root=ROOT, t8=T8, t16=T16, *, student="16k"):
    if student not in ("16k", "8k"):
        raise ValueError("student must be 16k or 8k")
    """Source byte-hash verification does not reconstruct from Q16 generated tokens."""
    import numpy as np
    from tokenizers import Tokenizer
    c=json.loads(Path(candidate_path).read_text())
    need(c["schema"]=="t64-q16-bpb-document-candidate-v1","candidate schema")
    need(sha_file(root/"build_manifest.json")==c["root_manifest_sha256"],"root drift")
    need(sha_file(t8)==c["frozen8k_tokenizer_sha256"],"8K drift")
    need(sha_file(t16)==c["q16_tokenizer_sha256"],"Q16 drift")
    tok8=Tokenizer.from_file(str(t8)); tok16=Tokenizer.from_file(str(t16))
    need(tok8.token_to_id("<|endoftext|>")==0 and tok16.token_to_id("<|endoftext|>")==0,
         "frozen BOS sentinel EOS0 policy unsupported")
    starts=np.load(root/"general.doc_spans.start.npy",mmap_mode="r")
    lengths=np.load(root/"general.doc_spans.length.npy",mmap_mode="r")
    src=np.memmap(root/"general.bin",dtype="<u2",mode="r")
    rows=c["rows"]
    need(len(rows)==1024 and len({r["doc_sha256"] for r in rows})==1024,"1024 unique docs")
    for r in rows:
        n=int(r["source_doc_ordinal"])
        lo=int(starts[n]); hi=lo+int(lengths[n])
        need(0<=lo<hi<=len(src) and int(src[hi-1])==0,"G1 span/EOS bad")
        ids8=[int(z) for z in src[lo:hi-1]]
        raw=tok8.decode(ids8,skip_special_tokens=False).encode("utf8","strict")
        need(sha_bytes(raw)==r["doc_sha256"] and len(raw)==r["utf8_bytes"],"raw source hash drift")
        ids8_re=tok8.encode(raw.decode("utf8"),add_special_tokens=False).ids
        need(tok8.decode(ids8_re,skip_special_tokens=False).encode("utf8")==raw,"8K roundtrip")
        ids16=tok16.encode(raw.decode("utf8"),add_special_tokens=False).ids
        need(len(ids16)==r["q16_tokens_excluding_eos"],"token count drift")
        need(tok16.decode(ids16,skip_special_tokens=False).encode("utf8")==raw,"Q16 roundtrip")
        yield r,(ids16 if student=="16k" else ids8_re)

def build_plan(documents, candidate_sha, tokenizer_sha):
    rows=[]; docs=[]; totalbytes=0; totaltargets=0; longer=0
    seen=set()
    for info,ids in documents:
        key=info["doc_sha256"]
        need(key not in seen,"duplicate document")
        seen.add(key); n=len(ids)
        if tokenizer_sha == sha_file(T16):
            need(n==int(info["q16_tokens_excluding_eos"]),"Q16 token count mismatch")
        need(len(ids)==n and n>0,"doc target count")
        if n>256: longer+=1
        docwins=list(windows(key,ids))
        for r,_,_ in docwins:
            rows.append(r)
        need(sum(x[0]["target_count"] for x in docwins)==n,"missed target")
        docs.append({"doc_sha256":key,"source_doc_ordinal":info["source_doc_ordinal"],
                     "source_id":info["source_id"],"utf8_bytes":info["utf8_bytes"],
                     "tokens":n,"windows":len(docwins)})
        totalbytes+=int(info["utf8_bytes"]);totaltargets+=n
    return {"schema":"t64-q16-exact-once-bpb-plan-v1","policy":POLICY,
            "candidate_sha256":candidate_sha,"tokenizer_sha256":tokenizer_sha,
            "bos_input_id":0,"eos_as_target":False,"pad_as_target":False,
            "max_text_tokens_per_reset":256,
            "reset_engram_left_context":"sentinel at every chunk; position 0 BOS input",
            "context_carry_across_chunks":False,
            "metrics":{"document_count":len(docs),"docs_over_256":longer,
                       "utf8_bytes":totalbytes,"targets":totaltargets,
                       "windows":len(rows)},
            "documents":docs,"windows":rows}

def check_scores(plan, scored_rows, checkpoint_sha, arm, seed):
    need(plan["policy"]==POLICY,"policy mismatch")
    need(seed in (1996,1997),"seed not pre-registered")
    need(isinstance(arm,str) and len(arm)>0,"missing arm")
    need(isinstance(checkpoint_sha,str) and len(checkpoint_sha)==64,"checkpoint SHA")
    expected={(r["doc_sha256"],r["window"]):r for r in plan["windows"]}
    need(len(expected)==len(plan["windows"]),"duplicate plan windows")
    docs={r["doc_sha256"]:r for r in plan["documents"]}
    grouped={key:[] for key in docs}
    seen=set()
    for r in scored_rows:
        key=(r["doc_sha256"],r["window"])
        need(key in expected and key not in seen,"unexpected or duplicate score window")
        seen.add(key)
        e=expected[key]
        for field in ("start","end","target_count","input_sha256","target_sha256"):
            need(r.get(field)==e[field],f"{field} mismatch")
        need(r.get("policy")==POLICY,"score window policy drift")
        need(r.get("model_checkpoint_sha256")==checkpoint_sha,"model checkpoint drift")
        need(r.get("arm")==arm and r.get("seed")==seed,"arm/seed drift")
        need(r.get("tokenizer_sha256")==plan["tokenizer_sha256"],"tokenizer drift")
        arr=r.get("target_nll_nats")
        need(type(arr)==list and len(arr)==e["target_count"],"per-token score count mismatch")
        need(all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in arr),
             "nonfinite or negative target NLL")
        grouped[key[0]].extend(arr)
    need(seen==set(expected),"missing score windows")
    output=[]
    for doc in plan["documents"]:
        key=doc["doc_sha256"]; vals=grouped[key]
        need(len(vals)==doc["tokens"],"per-document target coverage error")
        output.append({"doc_sha256":key,"source_id":doc["source_id"],
                       "utf8_bytes":doc["utf8_bytes"],"scored_tokens":len(vals),
                       "window_count":doc["windows"],"nll_nats":math.fsum(vals)})
    allnll=math.fsum(v["nll_nats"] for v in output)
    totalbytes=sum(x["utf8_bytes"] for x in output)
    need(totalbytes==plan["metrics"]["utf8_bytes"],"raw byte denominator changed")
    need(sum(x["scored_tokens"] for x in output)==plan["metrics"]["targets"],
         "total targets changed")
    return {"schema":"t64-q16-exact-once-bpb-receipt-v1","policy":POLICY,
            "arm":arm,"seed":seed,"model_checkpoint_sha256":checkpoint_sha,
            "tokenizer_sha256":plan["tokenizer_sha256"],"candidate_sha256":plan["candidate_sha256"],
            "eos_scored":False,"full_target_coverage":True,
            "documents_scored":len(output),"windows_scored":len(seen),
            "bytes_scored":totalbytes,"target_tokens_scored":sum(x["scored_tokens"] for x in output),
            "sum_nll_nats":allnll,"bits_per_raw_byte":allnll/(math.log(2)*totalbytes),
            "documents":output}

def atomic_json(path, data):
    path=Path(path); tmp=Path(str(path)+".tmp")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def main():
    a=argparse.ArgumentParser()
    sub=a.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("plan")
    p.add_argument("--candidate",required=True);p.add_argument("--output",required=True)
    p.add_argument("--student", choices=("16k", "8k"), default="16k")
    v=sub.add_parser("score")
    v.add_argument("--plan",required=True);v.add_argument("--scores-jsonl",required=True)
    v.add_argument("--checkpoint-sha256",required=True)
    v.add_argument("--arm",required=True);v.add_argument("--seed",required=True,type=int)
    v.add_argument("--output",required=True)
    args=a.parse_args()
    if args.mode=="plan":
        c=json.loads(Path(args.candidate).read_text())
        tokenizer_sha = c["frozen8k_tokenizer_sha256"] if args.student=="8k" else c["q16_tokenizer_sha256"]
        result=build_plan(iter_source_docs(args.candidate, student=args.student),
                          sha_file(args.candidate),tokenizer_sha)
        need(result["metrics"]["document_count"]==1024,"doc count drift")
        if args.student=="16k":
            need(result["metrics"]["docs_over_256"]==908,"long document count drift")
            need(result["metrics"]["targets"]==1003132,"Q16 target count drift")
        elif args.student=="8k":
            need(result["metrics"]["docs_over_256"]==930,"long document count drift")
            need(result["metrics"]["targets"]==1083527,"8K target count drift")
        need(result["metrics"]["utf8_bytes"]==4172452,"raw byte count drift")
        atomic_json(args.output,result)
        print(json.dumps(result["metrics"],sort_keys=True))
    else:
        plan=json.loads(Path(args.plan).read_text())
        with Path(args.scores_jsonl).open(encoding="utf8") as f:
            result=check_scores(plan,(json.loads(line) for line in f if line.strip()),
                                args.checkpoint_sha256,args.arm,args.seed)
        result["plan_sha256"]=sha_file(args.plan)
        atomic_json(args.output,result)
        print(json.dumps({k:v for k,v in result.items() if k!="documents"},sort_keys=True))
if __name__=="__main__":
    main()

