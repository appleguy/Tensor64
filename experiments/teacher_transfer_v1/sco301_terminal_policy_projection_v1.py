#!/usr/bin/env python3
"""Explicit teacher terminal-policy alternative for existing LFM-to-Ultra byte map.

Keep both native tokenizers, all model weights and prior mapping unchanged.
The existing first-hop mapping uses teacher im_end(124900)->Ultra EOS0 and
teacher endoftext(124895)->residual. Here we test a CONTEXTUAL candidate
endoftext(124895)->Ultra EOS0 as well, but ONLY for text/answer termination
contexts; it is NOT a silently adopted general conversation control policy.
"""
import argparse,copy,hashlib,json
from pathlib import Path

BASE_SHA="9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7"
SOURCE_TOKENIZER_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
ULTRA_TOKENIZER_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
ID_ENDOFTEXT=124895
ID_IMEND=124900
ULTRA_EOS=0
ULTRA_PAD=1
STUDENT=16384
N=128000

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dual_terminal_candidate(base,teacher_tokenizer,ultra_tokenizer):
    if base.get("source_model_output_width")!=N or base.get("target_student_output_width")!=STUDENT:
        raise ValueError("original map model output sizes changed")
    s={x["content"]:x["id"] for x in teacher_tokenizer["added_tokens"]}
    t={x["content"]:x["id"] for x in ultra_tokenizer["added_tokens"]}
    if (s.get("<|endoftext|>")!=ID_ENDOFTEXT or s.get("<|im_end|>")!=ID_IMEND or
        t.get("<|endoftext|>")!=0 or t.get("<|pad|>")!=1):
        raise ValueError("verified native teacher/student terminal contract changed")
    old=base["source_to_student_or_residual"]
    if len(old)!=N or old[ID_ENDOFTEXT]!=STUDENT or old[ID_IMEND]!=0 or 1 in old:
        raise ValueError("existing mapping preconditions changed")
    new=old.copy()
    new[ID_ENDOFTEXT]=0
    differences=[i for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    if differences!=[ID_ENDOFTEXT] or new.count(STUDENT)!=old.count(STUDENT)-1:
        raise ValueError("unexpected mapping change")
    result=copy.deepcopy(base)
    result.update({"schema":"sco301-LFM-original-to-Ultra-terminal-policy-dualEOS-v1",
      "evidence":"HOST_CPU_PROJECTION_ALTERNATIVE_ONLY",
      "base_projection_sha256":BASE_SHA,
      "terminal_policy":"prose/reference short answer at source end; original teacher endoftext and im_end map to Ultra EOS0; other native specials remain residual",
      "changed_source_ids":differences,
      "old_special_as_residual":ID_ENDOFTEXT,
      "teacher_native_eos":ID_IMEND,
      "student_native_eos":0,
      "student_native_pad":1,
      "source_to_student_or_residual":new,
      "source_special_total":124,
      "output_orphan_count":2983,
      "residual_count_after":old.count(STUDENT)-1,
      "valid_if":"caller has independently verified EOS semantics for this corpus/assistant response context",
      "is_not_a_model_or_training_change":True,
      "not_global_default":True,
      "limitations":["Do not conflate document EOS with arbitrary native chat-role boundary without prompt context.",
       "Must measure genuine source endoftext mass before selecting policy.",
       "Only one source ID moved; this cannot fix uncertain cross-tokenizer continuation.",
       "No token IDs in any actual model or tokenizer file have changed.",
       "Projection remains BPM first-hop approximation, not full teacher-continuation exact target."]})
    return result

def main():
    p=argparse.ArgumentParser()
    for name in ("baseline","source","student","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only")
    for path,digest in ((a.baseline,BASE_SHA),(a.source,SOURCE_TOKENIZER_SHA),
                        (a.student,ULTRA_TOKENIZER_SHA)):
        if sha(path)!=digest:raise ValueError("source bytes changed")
    b=json.loads(a.baseline.read_text(encoding="utf-8"))
    s=json.loads(a.source.read_text(encoding="utf-8"))
    t=json.loads(a.student.read_text(encoding="utf-8"))
    result=dual_terminal_candidate(b,s,t)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({"output":str(a.output),"sha256":sha(a.output),"changed_source_ids":result["changed_source_ids"],
        "residual_output_ids":result["residual_count_after"],"model_loaded":False},indent=2))
if __name__=="__main__":main()
