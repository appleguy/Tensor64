#!/usr/bin/env python3
"""Pinned native Qwen3.8-27B (248320) -> native Ultra16K byte-prefix mapping.

Do NOT change either tokenizer. Qwen has 33 added markers, uses NFC,
and its assistant chat termination marker is distinct from model EOS:
  <|endoftext|> = 248044 (config text EOS)
  <|im_end|>    = 248046 (assistant message terminator)
Both are permitted to map to Ultra EOS=0 ONLY inside the Qwen no-thinking
assistant-answer continuation. Other Qwen added tokens stay residual, PAD1
has zero mapped teacher mass. Model output hole IDs stay residual.

First-hop only: longer student tokens may need conditional teacher
continuations to score exact byte prefix. Source is static CPU audit,
NOT a real teacher scoring receipt or inference work.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from typing import Any
try:
    from . import sco301_byte_prefix_bpm_v1 as bpm
    from . import sco301_byte_marginal_kd_v1 as byte
except ImportError:
    import sco301_byte_prefix_bpm_v1 as bpm
    import sco301_byte_marginal_kd_v1 as byte

QWEN_REPO="Qwen/Qwen3.8-27B"
QWEN_REV="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
SOURCE_TOKENIZER_SHA="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
SOURCE_CONFIG_SHA="191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"
ULTRA_TOKENIZER_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
SOURCE_WIDTH=248320
TARGET_WIDTH=16384
EOS=0;PAD=1
QWEN_END_OF_TEXT=248044
QWEN_END_OF_MESSAGE=248046

def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()

def build(source:dict[str,Any],config:dict[str,Any],student:dict[str,Any])->dict[str,Any]:
    if source["model"]["type"]!="BPE" or student["model"]["type"]!="BPE":
        raise ValueError("source/target BPE contract changed")
    if source.get("normalizer")!={"type":"NFC"}:
        raise ValueError("Qwen NFC normalizer changed, prefix assumptions need re-audit")
    if config.get("text_config",{}).get("eos_token_id")!=QWEN_END_OF_TEXT or config["text_config"].get("vocab_size")!=SOURCE_WIDTH:
        raise ValueError("Qwen text output head/eos config changed")
    if set((x["content"],int(x["id"])) for x in student["added_tokens"])!={( "<|endoftext|>",EOS),( "<|pad|>",PAD)}:
        raise ValueError("Ultra native EOS/PAD changed")
    added={int(x["id"]):x["content"] for x in source["added_tokens"]}
    if len(added)!=33 or added.get(QWEN_END_OF_TEXT)!="<|endoftext|>" or added.get(QWEN_END_OF_MESSAGE)!="<|im_end|>":
        raise ValueError("Qwen native AddedTokens/end-of-message ID changed")
    if any(i<0 or i>=SOURCE_WIDTH for i in added):
        raise ValueError("source AddedToken ID outside padded output head")
    decoder=byte.bytelevel_decoder()
    trie,num_student=bpm.make_trie(student,decoder)
    student_lookup={i:bytes(decoder[ch] for ch in piece)
                    for piece,i in student["model"]["vocab"].items()
                    if i not in (EOS,PAD)}
    mapped=[TARGET_WIDTH]*SOURCE_WIDTH
    source_vocab=source["model"]["vocab"]
    seen=set()
    counts={"exact_same_bytes":0,"teacher_longer_than_student_prefix":0,
            "assistant_eos_markers":0,"other_source_added_tokens":0,
            "source_output_holes":0,"unmapped_source_bytes":0}
    for piece,tid in source_vocab.items():
        if type(tid)!=int or not 0<=tid<SOURCE_WIDTH or tid in seen:
            raise ValueError("source tokenizer token ID collision or invalid")
        seen.add(tid)
        if tid in added:continue
        try:raw=bytes(decoder[glyph] for glyph in piece)
        except KeyError as exc:raise ValueError("source token is not a ByteLevel string") from exc
        student_id,match=bpm.longest_prefix(trie,raw)
        if student_id is None:
            counts["unmapped_source_bytes"]+=1
            continue
        if student_id in (EOS,PAD) or student_lookup.get(student_id)!=raw[:match]:
            raise ValueError("invalid student byte prefix mapping")
        mapped[tid]=student_id
        if match==len(raw):counts["exact_same_bytes"]+=1
        else:counts["teacher_longer_than_student_prefix"]+=1
    for source_id,spelling in added.items():
        if source_id in (QWEN_END_OF_TEXT,QWEN_END_OF_MESSAGE):
            mapped[source_id]=EOS
            counts["assistant_eos_markers"]+=1
        else:
            counts["other_source_added_tokens"]+=1
    counts["source_output_holes"]=SOURCE_WIDTH-len(seen|set(added))
    counts["residual_output_ids"]=mapped.count(TARGET_WIDTH)
    if counts["assistant_eos_markers"]!=2 or counts["unmapped_source_bytes"]!=0 or PAD in mapped:
        raise ValueError("Qwen/Ultra EOS, ByteLevel or PAD contract failure")
    if (sum(counts[k] for k in ("exact_same_bytes","teacher_longer_than_student_prefix","assistant_eos_markers","residual_output_ids"))
        !=SOURCE_WIDTH):
        raise ValueError("Qwen total padded model output mass is not fully accounted")
    return {"schema":"sco301-qwen38-27B-native-to-ultra16k-BPM-first-hop-v1",
      "evidence":"HOST_CPU_STATIC_NO_MODEL_INFERENCE",
      "qwen_model_repo":QWEN_REPO,"qwen_revision":QWEN_REV,
      "qwen_source_tokenizer_sha256":SOURCE_TOKENIZER_SHA,
      "qwen_config_sha256":SOURCE_CONFIG_SHA,
      "student_tokenizer_sha256":ULTRA_TOKENIZER_SHA,
      "source_output_width":SOURCE_WIDTH,"student_output_width":TARGET_WIDTH,
      "source_to_student_or_residual":mapped,"residual_target_id":TARGET_WIDTH,
      "counts":counts,"student_trie_entries":num_student,
      "special_semantics":"Assistant-continuation only: Qwen <|endoftext|> and <|im_end|> -> Ultra EOS 0; Qwen 31 remaining added tokens -> residual; Ultra PAD 1 excluded.",
      "normalizer_caveat":"Qwen source normalizes NFC and Ultra tokenizer may not; score only exactly reconstructed common UTF-8 prefixes or explicitly normalized matched text.",
      "output_logit_contract":"Full 248320 Qwen native logits (not top-k completion logprobs) required for measured projection.",
      "first_hop_not_full_conditional_completion":True,
      "quantization":"Model weights are independent from tokenizer file; no inference or quality claim."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("source","config","student","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only")
    for path,expected in ((a.source,SOURCE_TOKENIZER_SHA),(a.config,SOURCE_CONFIG_SHA),(a.student,ULTRA_TOKENIZER_SHA)):
        if digest(path)!=expected:raise ValueError("source/model/Ultra tokenizer SHA changed: "+str(path))
    source=json.loads(a.source.read_text(encoding="utf-8"))
    config=json.loads(a.config.read_text(encoding="utf-8"))
    student=json.loads(a.student.read_text(encoding="utf-8"))
    result=build(source,config,student)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({"output":str(a.output),"sha256":digest(a.output),
        "source_width":SOURCE_WIDTH,"student_width":TARGET_WIDTH,
        "counts":result["counts"],"source_model_loaded":False},indent=2))
if __name__=="__main__":main()
