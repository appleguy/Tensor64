# Copied unchanged from /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-092915-3251/q16_disjointness_gate.py; reviewed by t64-training 2026-10-24.
#!/usr/bin/env python3
"""Q16 exact-content disjointness gate. CPU only, read-only source/export.
Export-mode requires a sidecar bound to the ACTUAL selected Q16 export.
A G1 view proof must never be misrepresented as a Q16-export proof.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

HEXDIGEST = re.compile(r"^[0-9a-f]{64}$")
SCHEMA = "t64-q16-selected-training-doc-hashes-v1"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4<<20), b""): h.update(block)
    return h.hexdigest()

def need(x, explanation):
    if not x: raise ValueError(explanation)

def candidate(path):
    c=json.loads(Path(path).read_text())
    need(c["schema"]=="t64-q16-bpb-document-candidate-v1", "bad candidate schema")
    d=[r["doc_sha256"] for r in c["rows"]]
    need(len(d)==1024 and len(set(d))==1024, "candidate must contain 1024 unique docs")
    need(all(HEXDIGEST.fullmatch(s) for s in d), "bad candidate hashes")
    need(sum(r["utf8_bytes"] for r in c["rows"])==c["counts"]["utf8_bytes_total"], "byte count")
    need(sum(r["q16_tokens_excluding_eos"] for r in c["rows"])==c["counts"]["q16_tokens_no_eos"], "token count")
    return c

def audit_g1(c, root, train_view):
    import numpy as np
    # Standalone G1 diagnostic, NOT certification of the future selected Q16 export.
    root=Path(root);train_view=Path(train_view)
    need(sha(root/"build_manifest.json")==c["root_manifest_sha256"],"G1 root changed")
    need(sha(train_view)==c["train_view_index_sha256"],"G1 train view changed")
    arr=np.load(train_view,mmap_mode="r",allow_pickle=False)
    need(arr.ndim==1 and arr.size and np.issubdtype(arr.dtype,np.integer),"train view geometry")
    need(bool(np.all(arr[1:]>arr[:-1])), "train view not sorted unique")
    candidates={r["source_doc_ordinal"] for r in c["rows"]}
    idx=np.searchsorted(arr,sorted(candidates))
    ord_hits=[int(o) for o,i in zip(sorted(candidates),idx)
              if i<len(arr) and int(arr[i])==int(o)]
    # Hash comparison catches identical bytes at another G1 ordinal.
    hashes=root/"general.doc_spans.sha256.bin"
    need(hashes.stat().st_size%32==0,"G1 hash sidecar length")
    data=np.memmap(hashes,mode="r",dtype="u1",shape=(hashes.stat().st_size//32,32))
    need(int(arr[-1])<len(data),"G1 ordinal outside sidecar")
    held=np.array([bytes.fromhex(r["doc_sha256"]) for r in c["rows"]],dtype="S32")
    hits=0
    for lo in range(0,len(arr),250000):
        segment=np.ascontiguousarray(data[arr[lo:lo+250000]])
        trainhash=segment.view("S32").ravel()
        hits+=int(np.count_nonzero(np.isin(trainhash,held)))
    need(not ord_hits and hits==0, f"G1 train overlap: ordinals={len(ord_hits)}, hashes={hits}")
    return {"mode":"G1_VIEW_ONLY_NOT_Q16_EXPORT","train_ordinals":int(arr.size),
            "heldout":1024,"ordinal_hits":0,"exact_content_hits":0,
            "root_manifest_sha256":c["root_manifest_sha256"],
            "train_view_index_sha256":c["train_view_index_sha256"]}

def audit_export(c, export_dir, sidecar):
    """Receipt contract: hash file contains one 64-char SHA per exported document.
    Builder MUST generate alongside its selected Q16 training slice, from canonical
    raw UTF8 BEFORE tokenization, and atomically bind both by export manifest hash.
    """
    export_dir=Path(export_dir); sidecar=Path(sidecar)
    mpath=export_dir/"export_manifest.json"
    need(mpath.is_file(),"no actual Q16 export_manifest.json")
    manifest=json.loads(mpath.read_text())
    need(manifest.get("schema")=="t64-public-token-slice-export-v1","unknown export schema")
    need(manifest.get("tokenizer",{}).get("sha256")==c["q16_tokenizer_sha256"],"not Q16 tokenizer")
    need(manifest["tokenizer"]["vocab_size"]==16384,"wrong vocab")
    need(manifest.get("privacy",{}).get("token_ids_only") is True,"export format not token-only")
    receipt=json.loads(sidecar.read_text())
    need(receipt.get("schema")==SCHEMA,"bad source-hash receipt schema")
    need(receipt.get("complete_actual_selected_training_mix") is True,"not full training mix")
    need(receipt.get("includes_all_training_sources") is True,"some source families omitted")
    need(receipt.get("export_manifest_sha256")==sha(mpath),"receipt not bound to actual export")
    need(receipt.get("tokenizer_sha256")==c["q16_tokenizer_sha256"],"wrong receipt tokenizer")
    need(receipt.get("root_manifest_sha256")==c["root_manifest_sha256"],
         "different original root: need separately audited cross-corpus identity mapping")
    raw=Path(receipt["selected_doc_hashes_file"])
    # Resolving symlink/escape fails: receipt must reside within export folder.
    need(raw.resolve().parent==export_dir.resolve() and raw.is_file(),
         "hash file must be beside actual export")
    need(sha(raw)==receipt.get("selected_doc_hashes_sha256"),"selected hashes changed")
    text=raw.read_text(encoding="ascii")
    lines=text.splitlines()
    need(len(lines)==receipt.get("selected_document_count") and len(lines)>0,"hash count")
    need(all(HEXDIGEST.fullmatch(z) for z in lines),"not exact 64-byte source doc SHA")
    # repeats in sampler may be intentional, but repeated source doc entries here are not.
    need(len(set(lines))==len(lines),"duplicate export source document")
    hits=set(lines)&{r["doc_sha256"] for r in c["rows"]}
    need(not hits,f"Q16 export includes {len(hits)} heldout source documents")
    # This is exact-hash-only. Near duplicate, generated data and SFT sources require
    # separate family/dedup certs. Do not say fully disjoint from ALL training sources.
    return {"mode":"Q16_EXACT_HASH_EXPORT_BOUND","export_manifest_sha256":sha(mpath),
            "sidecar_sha256":sha(sidecar),"train_document_count":len(lines),
            "heldout_document_count":1024,"exact_content_hits":0,
            "dedup_family_proof":"NOT_ESTABLISHED"}

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--candidate",required=True)
    a.add_argument("--g1-root")
    a.add_argument("--g1-train-view")
    a.add_argument("--export-dir")
    a.add_argument("--source-receipt")
    a.add_argument("--output")
    p=a.parse_args()
    c=candidate(p.candidate)
    if p.g1_root and p.g1_train_view and not (p.export_dir or p.source_receipt):
        ans=audit_g1(c,p.g1_root,p.g1_train_view)
    elif p.export_dir and p.source_receipt and not (p.g1_root or p.g1_train_view):
        ans=audit_export(c,p.export_dir,p.source_receipt)
    else: raise ValueError("specify either paired --g1-* or paired --export-dir/--source-receipt")
    if p.output:
        Path(p.output).write_text(json.dumps(ans,sort_keys=True,indent=2)+"\n")
    print(json.dumps(ans,sort_keys=True))

if __name__=="__main__":
    main()
