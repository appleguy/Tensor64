#!/usr/bin/env python3
"""Independent geometric and emitted-byte audit for original teacher head maps.

Validate stored per-ID map, native ID controls and sample context behavior.
Never use output as an exact teacher likelihood or an actual training target.
"""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tokenizers import Tokenizer
import geometry as g

PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
RESEARCH=PRIVATE/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
RESEARCH_SHA="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"

@lru_cache(maxsize=3)
def cached_native(name,source_path):
    if name=="Xing4":
        import sentencepiece as spm
        return spm.SentencePieceProcessor(model_file=str(source_path))
    return Tokenizer.from_file(str(source_path))

def emit_original(name,spec,text,source_path):
    if name=="Xing4":
        p=cached_native(name,source_path)
        imm=p.encode_as_immutable_proto(text)
        ids=[v.id for v in imm.pieces]
        spans=[text[v.begin:v.end].encode("ascii") for v in imm.pieces]
        if p.decode(ids)!=text:raise ValueError("Original Xing native decode mismatch")
        return ids,spans
    tok=cached_native(name,source_path)
    enc=tok.encode(text,add_special_tokens=False)
    if tok.decode(enc.ids,skip_special_tokens=False)!=text:
        raise ValueError("Original HF native decode mismatch")
    if name=="Mellum2":
        # ByteLevel offsets are trim_offsets=True and can omit text spaces.
        # Original piece glyph bytes are the stable source-token surfaces.
        rev={int(v):k for k,v in json.loads(source_path.read_text())["model"]["vocab"].items()}
        spans=[bytes(g.BYTE_INVERSE[ch] for ch in rev[i]) for i in enc.ids]
    else:
        # Gemma offsets preserve original text across 713 ASCII docs.
        spans=[text[a:b].encode("ascii") for a,b in enc.offsets]
    return enc.ids,spans

def original_native_surface_table(name,spec,original_path):
    if name=="Xing4":
        return dict(g.sentencepiece_native_ordinary(spec,original_path))
    return dict(g.hf_native_ordinary(spec,json.loads(original_path.read_text())))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--maps",type=Path,required=True)
    ap.add_argument("--source-registry",type=Path,default=Path(__file__).with_name("sources.json"))
    ap.add_argument("--result",type=Path,required=True)
    args=ap.parse_args()
    if args.result.exists():raise FileExistsError("Independent audit receipt is write-once")
    registry=json.loads(args.source_registry.read_text())
    if registry["schema"]!="t64-tokenizer-lab-source-registry-v1":
        raise ValueError("Unknown source registry")
    if g.sha256_file(RESEARCH)!=RESEARCH_SHA:
        raise ValueError("Original strict-ASCII research panel changed")
    docs=[json.loads(s) for s in RESEARCH.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(docs)!=713 or any(row["source_role"]!="train" or not row["text"].isascii() for row in docs):
        raise ValueError("Research-only source role or count drift")
    result={"schema":"t64-independent-source-geometry-audit-v1",
        "source_data_role":"RESEARCH_ONLY_NOT_LM_TRAIN",
        "real_teacher_logits_used":False,"gpu_used":False,
        "source_context_ambiguities_not_proven_exact":True,
        "models":{}}
    for name,spec in registry["models"].items():
        source=Path(registry["private_root"])/registry["original_models_folder"]/spec["original"]
        if g.sha256_file(source)!=spec["sha256"]:
            raise ValueError("Original source tokenizer changed")
        map_path=args.maps/(name+"_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json")
        mapped=json.loads(map_path.read_text())
        if mapped.get("native_output_width")!=spec["native_head"] or mapped.get("student_sha256")!=spec["student_sha256"]:
            raise ValueError("Map is not bound to its own teacher/student")
        values=mapped["native_to_student_or_residual"]
        if len(values)!=spec["native_head"] or any(v<2 or v>g.RESIDUAL for v in values):
            raise ValueError("Unsafe map: source ID/PAD/EOS controls")
        for control in spec["controls"]:
            if values[control]!=g.RESIDUAL:raise ValueError("Native control not residual")
        source_piece=original_native_surface_table(name,spec,source)
        # Independent all-ID oracle: longest matching existing student piece
        # on raw source bytes, not the original producer's trie.
        student_path=Path(registry["private_root"])/registry["selected_students_folder"]/(name+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
        student=g.student_raw_pieces(json.loads(student_path.read_text()))
        count=Counter()
        longest_student=max(len(p) for p in student)
        student_by_id={sid:raw for raw,sid in student.items()}
        for idx in range(spec["native_head"]):
            raw=source_piece.get(idx)
            if not raw:
                if values[idx]!=g.RESIDUAL:raise ValueError("Native hole/control incorrectly mapped")
                continue
            # Independent brute-force prefix dictionary (not producer trie).
            matches=[(n,student[raw[:n]]) for n in range(1,min(len(raw),longest_student)+1) if raw[:n] in student]
            expected=max(matches)[1] if matches else g.RESIDUAL
            if values[idx]!=expected:
                raise ValueError("Independent native source byte dictionary oracle disagrees")
        for doc in docs:
            text=doc["text"]
            ids,spans=emit_original(name,spec,text,source)
            if len(ids)!=len(spans):
                raise ValueError("Source emits mismatched token piece count")
            if b"".join(spans)!=text.encode("ascii"):
                count["native_span_reconstruction_mismatch_docs"]+=1
                continue
            count["full_native_span_exact_docs"]+=1
            for idx,actual in zip(ids,spans):
                mapped_surface=source_piece.get(idx)
                if mapped_surface!=actual:
                    count["native_context_surface_mismatch_tokens"]+=1
                if values[idx]==g.RESIDUAL:
                    count["emitted_residual_tokens"]+=1
                else:
                    ordinary_sid=values[idx]
                    selected_raw=student_by_id[ordinary_sid]
                    if actual.startswith(selected_raw):
                        count["emitted_mapped_prefix_reconstruction_tokens"]+=1
                    else:
                        count["emitted_mapped_prefix_mismatch_tokens"]+=1
                count["emitted_total_tokens"]+=1
        result["models"][name]={
            "mapping_sha256":g.sha256_file(map_path),
            "teacher_width":spec["native_head"],
            "student_width":g.STUDENT_WIDTH,
            "native_raw_surface_vs_emitted_context":dict(count),
            "native_source_exact_conditional_likelihood":False}
        print("INDEPENDENT_NATIVE_GEOMETRY_OK",json.dumps({"name":name,
             "id_count":len(values),"span_docs":count["full_native_span_exact_docs"],
             "emitted_mismatch":count["emitted_mapped_prefix_mismatch_tokens"],
             "source_context_mismatch":count["native_context_surface_mismatch_tokens"]},sort_keys=True),flush=True)
    args.result.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("AUDIT_RESULT_SHA",g.sha256_file(args.result))

if __name__=="__main__":
    main()
