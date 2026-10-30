#!/usr/bin/env python3
"""Offline diagnostic: real BF16/Q4 LFM teacher probability MASS needing continuation.

Never loads a model, mutates tokenizers, dispatches GPU, or trains. Uses prior
full 128K scored teacher logp, original/native Ultra 16K tokenizer identities.
Reports distribution of probability over source tokens whose bytes are STRICT
PREFIXES OF SOME LONGER Ultra student token. These require potential teacher
continuation for exact native-student event scoring; not proof of KD error.
Also diagnoses 123 non-EOS specials/orphan residual outliers by source special.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,statistics,struct,time
from pathlib import Path
import numpy as np
try:
    from . import sco301_byte_prefix_bpm_v1 as bpm
    from . import sco301_byte_marginal_kd_v1 as byte
    from . import sco301_real_full_logp_projection_v1 as base
except ImportError:
    import sco301_byte_prefix_bpm_v1 as bpm
    import sco301_byte_marginal_kd_v1 as byte
    import sco301_real_full_logp_projection_v1 as base

SOURCE_SHA=byte.SOURCE_SHA
ULTRA_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
MAP_SHA=base.MAPPING_SHA
K=(1e-5,1e-4,1e-3,.005,.01,.05,.1)
def sha(path:Path)->str:return base.hashfile(path)

def source_token_categories(source:dict,student:dict,mapping:list[int]):
    decoder=byte.bytelevel_decoder()
    trie,_=bpm.make_trie(student,decoder)
    size=len(mapping)
    special={int(x["id"]):x["content"] for x in source["added_tokens"]}
    strict=np.zeros(size,dtype=np.bool_)
    longer=np.zeros(size,dtype=np.bool_)
    equal=np.zeros(size,dtype=np.bool_)
    for piece,tid in source["model"]["vocab"].items():
        if tid in special:continue
        raw=bytes(decoder[c] for c in piece)
        node=trie
        for v in raw:
            node=node.get(v)
            if node is None:break
        if node is not None and any(key is not None for key in node):
            strict[tid]=True
        dest,m=bpm.longest_prefix(trie,raw)
        if dest is None:
            raise ValueError("missing student byte coverage")
        if m<len(raw):longer[tid]=True
        else:equal[tid]=True
        if mapping[tid]!=dest:
            raise ValueError("source token candidate differs from pinned map")
    expected=(np.asarray(mapping)==len(student["model"]["vocab"]))
    # Ultra effective vocab is exactly 16,384 (includes two AddedTokens).
    ordinary_count=int(strict.sum()+longer.sum()+equal.sum()-np.count_nonzero(strict & longer)-np.count_nonzero(strict & equal))
    return {"strict_student_prefix":strict,"teacher_piece_longer_than_assigned_student":longer,
      "teacher_piece_equal_assigned_student":equal},special

def summarize(x:list[float])->dict:
    if not x:return {}
    a=np.asarray(x,dtype=np.float64)
    return {"mean":float(a.mean()),"median":float(np.quantile(a,.5)),
      "p90":float(np.quantile(a,.9)),"p99":float(np.quantile(a,.99)),
      "max":float(a.max()),"fraction_above_0_005":float(np.mean(a>.005)),
      "count_above_0_005":int(np.sum(a>.005))}

def audit(source_path:Path,student_path:Path,mapping_path:Path,bf:Path,q4:Path):
    if sha(source_path)!=SOURCE_SHA or sha(student_path)!=ULTRA_SHA or sha(mapping_path)!=MAP_SHA:
        raise ValueError("source tokenizer IDs have changed")
    old=json.loads(source_path.read_text(encoding="utf-8"))
    target=json.loads(student_path.read_text(encoding="utf-8"))
    m=json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping=m["source_to_student_or_residual"]
    if len(mapping)!=128000 or mapping[124900]!=0 or 1 in mapping:
        raise ValueError("invalid native source-to-Ultra EOS/PAD map")
    flags,special=source_token_categories(old,target,mapping)
    headers=[base.checked_header(path) for path in (bf,q4)]
    if headers!=[(128000,3380)]*2:
        raise ValueError("previous qualified source panel not exact 3380 rows")
    special_ids=sorted(i for i in special if i!=124900)
    mask_special=np.zeros(128000,dtype=np.bool_);mask_special[special_ids]=True
    mask_orphan=(np.asarray(mapping)==16384)&(~mask_special)
    if int(mask_orphan.sum())!=2983 or len(special_ids)!=123:
        raise ValueError("source orphan/native marker count differs from reference")
    counts={arm:collections.defaultdict(list) for arm in ("bf16","q4")}
    special_stats={arm:np.zeros(len(special_ids),dtype=np.float64) for arm in counts}
    special_max={arm:np.zeros(len(special_ids),dtype=np.float64) for arm in counts}
    highrows={arm:[] for arm in counts}
    t0=time.monotonic()
    for arm,path in (("bf16",bf),("q4",q4)):
        with path.open("rb") as f:
            f.seek(20)
            for row in range(3380):
                data=f.read(128000*4)
                if len(data)!=128000*4:raise ValueError("truncated logged 128K row")
                logits=np.frombuffer(data,dtype="<f4")
                if not np.isfinite(logits).all():raise ValueError("nonfinite teacher logprobs")
                p=np.exp(logits.astype(np.float64))
                z=float(np.sum(p))
                if abs(z-1)>4e-4:raise ValueError("source logged output not normalized")
                metrics={
                    "source_ordinary_strict_prefix_of_longer_student_piece":float(np.sum(p[flags["strict_student_prefix"]])/z),
                    "source_piece_longer_than_mapped_student_piece":float(np.sum(p[flags["teacher_piece_longer_than_assigned_student"]])/z),
                    "source_exact_student_piece":float(np.sum(p[flags["teacher_piece_equal_assigned_student"]])/z),
                    "residual_nonEOS_native_specials":float(np.sum(p[mask_special])/z),
                    "residual_unassigned_output_ids":float(np.sum(p[mask_orphan])/z),
                }
                for key,val in metrics.items():counts[arm][key].append(val)
                vals=p[special_ids]/z
                special_stats[arm]+=vals
                special_max[arm]=np.maximum(special_max[arm],vals)
                residual=metrics["residual_nonEOS_native_specials"]+metrics["residual_unassigned_output_ids"]
                if residual>.005:
                    idx=int(vals.argmax())
                    highrows[arm].append({"row":row,"total_residual":residual,
                        "dominant_special_name":special[special_ids[idx]],
                        "dominant_special_mass":float(vals[idx]),
                        "orphan_mass":metrics["residual_unassigned_output_ids"]})
    out={"schema":"sco301-real-teacher-multihop-relevance-and-special-residual-v1",
      "label":"HOST_GPU_RECORDED_CPU_REPROJECTED_UNCLEAN",
      "source_sha256":SOURCE_SHA,"ultra_sha256":ULTRA_SHA,
      "mapping_sha256":MAP_SHA,
      "bf16_file_sha256":sha(bf),"q4_file_sha256":sha(q4),
      "positions":3380,"source_train_role_prefixes":16,
      "teacher_ordinary_token_category_counts":{name:int(flag.sum()) for name,flag in flags.items()},
      "per_row":{arm:{name:summarize(vals) for name,vals in counts[arm].items()} for arm in counts},
      "residual_rows_above_0_005":highrows,
      "ranked_nonEOS_specials":{arm:sorted([
        {"name":special[token_id],
         "teacher_token_id":token_id,
         "mean_mass":float(special_stats[arm][k]/3380),
         "maximum_mass":float(special_max[arm][k])}
         for k,token_id in enumerate(special_ids)],
        key=lambda row:-row["mean_mass"])[:15] for arm in counts},
      "seconds_cpu":time.monotonic()-t0,
      "caveats":[
        "A source token being a strict prefix of a longer student token is ambiguity POTENTIAL, not known error probability.",
        "Teacher-token next-event and student canonical-token event distributions may require arbitrarily many teacher continuations.",
        "Includes 3380 prior BF16/Q4 GPU-recorded true log-prob rows, not a new model forward or scored student quality.",
        "Rare residual outliers must be distinguished by native special class; teacher orphan IDs retained.",
        "No Stage A/B or lockbox, and prior UNCLEAN source contamination residuals remain."]}
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("source","student","mapping","bf16","q4","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only audit")
    result=audit(a.source,a.student,a.mapping,a.bf16,a.q4)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({"output":str(a.output),"sha256":sha(a.output),
      "positions":result["positions"],
      "source_category_ids":result["teacher_ordinary_token_category_counts"],
      "bf16_prefix_ambiguity":result["per_row"]["bf16"]["source_ordinary_strict_prefix_of_longer_student_piece"],
      "q4_prefix_ambiguity":result["per_row"]["q4"]["source_ordinary_strict_prefix_of_longer_student_piece"],
      "bf16_high_residual_rows":len(result["residual_rows_above_0_005"]["bf16"]),
      "q4_high_residual_rows":len(result["residual_rows_above_0_005"]["q4"]),
      "bf16_top_nonEOS_special":result["ranked_nonEOS_specials"]["bf16"][:3],
      "duration_seconds":result["seconds_cpu"]},indent=2))
if __name__=="__main__":main()
