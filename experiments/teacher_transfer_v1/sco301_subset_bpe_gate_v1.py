#!/usr/bin/env python3
"""SCO-301: check ICLR'26 *strict BPE-prefix* assumptions on actual LFM tokens.
CPU-only. No model forward, no logits, no weights, no panel/lockbox reads.
Paper: Phan, Khisti, Ullrich, ICLR 2026, "Cross-Tokenizer Likelihood Scoring".
Their V_M' is an ordered merge-PREFIX, not any textual subset of V_M.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any

SOURCE_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
TARGET_SHA="893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
PAPER="https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html"

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):h.update(part)
    return h.hexdigest()

def bpe_structural_gate(source:dict[str,Any],target:dict[str,Any])->dict[str,Any]:
    source_model=source["model"];target_model=target["model"]
    if source_model.get("type")!="BPE" or target_model.get("type")!="BPE":
        raise ValueError("both must be BPE")
    source_core=source_model["vocab"];target_core=target_model["vocab"]
    source_merges=[tuple(m) if isinstance(m,list) else tuple(m.split(" ",1))
                   for m in source_model["merges"]]
    target_merges=[tuple(m) if isinstance(m,list) else tuple(m.split(" ",1))
                   for m in target_model["merges"]]
    # Exact prefix in **merge order** is a sufficient structural condition;
    # textual subset alone is not the same thing.
    strict_prefix=source_merges[:len(target_merges)]==target_merges
    idx={m:i for i,m in enumerate(source_merges)}
    missing=[i for i,m in enumerate(target_merges) if m not in idx]
    source_positions=[idx[m] for m in target_merges if m in idx]
    order_preserved=all(b>a for a,b in zip(source_positions,source_positions[1:]))
    skipped_before_last=None
    if source_positions:
        skipped_before_last=(source_positions[-1]+1)-len(set(source_positions))
    all_special_source={x["content"]:x for x in source.get("added_tokens",[])}
    all_special_target={x["content"]:x for x in target.get("added_tokens",[])}
    special_strings_equal=set(all_special_source)==set(all_special_target)
    special_id_relocated=sum(
        all_special_source[x]["id"]!=all_special_target[x]["id"]
        for x in set(all_special_source)&set(all_special_target))
    pretokenizer_equal=source.get("pre_tokenizer")==target.get("pre_tokenizer")
    normalizer_equal=source.get("normalizer")==target.get("normalizer")
    model_ignore_same=source_model.get("ignore_merges")==target_model.get("ignore_merges")
    target_is_text_subset=set(target_core).issubset(set(source_core))
    # This is a necessary-looking but not sufficient check for transferring
    # the specific simple full->prefix theorem. In particular,
    # "ignore_merges=true" can change canonicalization semantics.
    exact_subset_paper_fast_path_eligible=(
        strict_prefix and not missing and
        pretokenizer_equal and normalizer_equal and model_ignore_same and
        target_is_text_subset and special_strings_equal and
        not source_model.get("ignore_merges",False))
    return {
      "schema":"sco301-iclr2026-ordered-subset-BPE-gate-v1",
      "source_merge_count":len(source_merges),
      "target_merge_count":len(target_merges),
      "target_merges_exact_source_prefix":strict_prefix,
      "target_merges_outside_source_count":len(missing),
      "target_merges_source_order_preserved":order_preserved,
      "target_merges_skipped_before_last_retained":skipped_before_last,
      "first_source_merges":source_merges[:5],
      "first_target_merges":target_merges[:5],
      "first_target_merge_source_rank":source_positions[0] if source_positions else None,
      "last_target_merge_source_rank":source_positions[-1] if source_positions else None,
      "original_core_vocab_size":len(source_core),
      "reduced_core_vocab_size":len(target_core),
      "reduced_token_strings_are_original_subset":target_is_text_subset,
      "native_added_token_texts_equal":special_strings_equal,
      "native_added_tokens_relocated_ids":special_id_relocated,
      "pretokenizers_identical":pretokenizer_equal,
      "normalizers_identical":normalizer_equal,
      "source_ignore_merges":source_model.get("ignore_merges"),
      "target_ignore_merges":target_model.get("ignore_merges"),
      "simple_exact_fast_path_eligible":exact_subset_paper_fast_path_eligible,
      "reason_if_not_eligible":
        ("Paper's subset is a prefix of original BPE merge construction. "
         "An arbitrary frequency-selected text subset or an ignore_merges path "
         "does not automatically inherit the exact O(1) proof. "
         "General-case conversion or verified byte-prefix approximations remain candidates.")
          if not exact_subset_paper_fast_path_eligible else None,
    }

def toy_cover_oracle()->dict[str,float]:
    """Exact finite toy: P(ab)=.7, P(a EOS)=.2, P(b EOS)=.1.
    Source vocabulary [a,b,ab], smaller target [a,b], correct canonical strings.
    For target next 'a', source one-step a is .2 but marginal byte prefix is .9.
    """
    source_first_probs={"a":0.2,"b":0.1,"ab":0.7}
    target_first_a=source_first_probs["a"]+source_first_probs["ab"]
    naive=source_first_probs["a"]
    target_second_b_after_a=source_first_probs["ab"]/target_first_a
    return {"source_first_token_a":naive,"target_first_byte_a":target_first_a,
            "next_target_b_given_a":target_second_b_after_a,
            "naive_source_softmax_mapping_is_wrong":abs(target_first_a-naive)>0.5,
            "is_toy_probability_not_actual_LFM_logits":True}

def run(source:Path,target:Path)->dict[str,Any]:
    if sha(source)!=SOURCE_SHA or sha(target)!=TARGET_SHA:
        raise ValueError("source/target tokenizer SHA changed")
    a=json.loads(source.read_text(encoding="utf-8"))
    b=json.loads(target.read_text(encoding="utf-8"))
    result=bpe_structural_gate(a,b)
    result.update({
        "source_sha256":SOURCE_SHA,"target_sha256":TARGET_SHA,
        "paper":PAPER,
        "toy_exact_oracle":toy_cover_oracle(),
        "evidence":"HOST_CPU_STRUCTURAL_UNCLEAN_NOT_MODEL_PROBABILITIES",
        "native_special_semantics_must_be_handled_separately":True,
        "no_teacher_forward_or_gpu_run":True,
        "limitations":[
          "The subset theorem refers to ordered merge-prefix vocabularies, not arbitrary same-strings-with-new-IDs subsets.",
          "Validity of canonical BPE generated sequences is an additional model-side assumption, not proven by tokenizer JSON.",
          "LFM uses additional special tokens and ignore_merges; non-native role text must not be treated as a special token.",
          "This check does not prove exact general-case conversion is impossible, or that a restricted token span cannot be scored.",
          "No probabilities, accuracy, quality or performance have been measured by this audit.",
        ]})
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only report")
    result=run(a.source,a.target)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({"output":str(a.output),"sha256":sha(a.output),
       "target_merge_count":result["target_merge_count"],
       "source_merge_count":result["source_merge_count"],
       "exact_source_order_prefix":result["target_merges_exact_source_prefix"],
       "source_order_preserved":result["target_merges_source_order_preserved"],
       "skipped_before_last":result["target_merges_skipped_before_last_retained"],
       "ignore_merges":result["source_ignore_merges"],
       "simple_exact_fast_path_eligible":result["simple_exact_fast_path_eligible"],
       "toy_prob_a_under_old_next_token":result["toy_exact_oracle"]["source_first_token_a"],
       "toy_prob_a_under_subtoken_event":result["toy_exact_oracle"]["target_first_byte_a"]},indent=2))
if __name__=="__main__":main()
