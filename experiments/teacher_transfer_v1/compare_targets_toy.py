#!/usr/bin/env python3
"""TOY/CPU ONLY: compare 16K-target constructions against exact IID byte-string marginal.
Imports the *existing repo fixtures*; no model weights, GPU, network or private assets.
Harvested from ChatGPT queue C thread 20261025-003115-822b (target construction); the only edits are file-relative paths.
This script is a toy/oracle, not a trainer or cache producer.

Interpretation guardrails:
- First-piece is eligible only at shared teacher/student *input* boundaries.
- Pruned teacher predicts a conditional distribution over surviving teacher token IDs,
  not the unrestricted model's decoded-string marginal.
- ALM is a binary matched-chunk likelihood objective, NOT a vocabulary categorical
  distribution. Accordingly report path likelihood gap, not invented ALM TV/KL.
- exact_iid_teacher_string_next is an exact oracle only for stationary IID synthetic
  teacher tokens, not actual autoregressive Qwen logits.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
sys.path.insert(0, str(SRC))
from marginalization_fixture import build_prefix_index, marginal_next, _normalise
from soft_label_mass import exact_iid_teacher_string_next
from alm_loss import align_sequences

WORDS = ("a", "ab", "abc", "b", "bc", "c")
PROBS = (0.10, 0.20, 0.30, 0.05, 0.15, 0.20)
PIECES = ((0,), (0,1), (0,1,2), (1,), (1,2), (2,))
ALPHABET = (0,1,2)
SURVIVING = (0,3,5)  # teacher IDs for a, b, c, exact student strings


def norm(m):
    z = sum(m.values())
    assert z > 0.0
    return {str(k): float(m.get(k,0.0)/z) for k in ALPHABET}

def tv(a,b):
    return 0.5 * sum(abs(a.get(str(k),0) - b.get(str(k),0)) for k in ALPHABET)

def dist(p, indices):
    m = {k:0.0 for k in ALPHABET}
    for i in indices:
        m[PIECES[i][0]] += p[i]
    return norm(m)

def run_case(token_ids):
    assert len(token_ids)==6 and len(set(token_ids))==6
    d = {tid:pcs for tid,pcs in zip(token_ids, PIECES)}
    p = {tid:prob for tid,prob in zip(token_ids, PROBS)}
    dense = np.zeros(max(token_ids)+1, dtype=np.float64)
    for tid,prob in p.items(): dense[tid]=prob
    index=build_prefix_index(d)
    m0,end0,tot0=marginal_next(dense,d,index,())
    assert math.isclose(end0,0.0) and math.isclose(tot0,1.0)
    oracle0=norm(exact_iid_teacher_string_next(d,p,())["next"])
    oracle_a=norm(exact_iid_teacher_string_next(d,p,(0,))["next"])
    oracle_ab=norm(exact_iid_teacher_string_next(d,p,(0,1))["next"])
    p1=dist(PROBS,range(6))
    pruned=dist(PROBS,SURVIVING)
    cont, end_mass, total = marginal_next(dense,d,index,(0,))
    continuation=norm(cont)
    assert math.isclose(sum(PROBS[i] for i in SURVIVING),0.35)
    assert math.isclose(tv(p1,oracle0),0.0,abs_tol=1e-12)
    assert math.isclose(tv(p1,oracle_a),2/3,abs_tol=1e-12)
    assert math.isclose(end_mass/total,1/6,abs_tol=1e-12)
    # Actual ALM alignment fixture: teacher 'ab' as one token, student 'a','b'.
    al=align_sequences(np.array([0,2],dtype=np.int64),np.array([0,1,1],dtype=np.int64))
    assert al.n_chunks==1 and al.total_bytes==2 and al.chunk_bytes.tolist()==[2]
    # Canonical path probabilities differ from exact string-prefix marginal.
    # No ALM categorical next-token target is defined: TV/KL = not applicable.
    prefixes=((0,), (0,1), (0,1,2))
    alm_rows=[]
    for indices,prefix in zip((0,1,2),prefixes):
        exact=exact_iid_teacher_string_next(d,p,prefix)
        main_path=PROBS[indices]
        alm_rows.append({
            "text":WORDS[indices],
            "main_path_teacher_likelihood":main_path,
            "exact_decoded_prefix_probability":exact["prefix_probability"],
            "absolute_path_vs_prefix_gap":abs(main_path-exact["prefix_probability"]),
            "not_an_ALM_next_token_TV":True,
            "note":"main-path factor only; actual ALM may add boundary debiasing and merge chunks"
        })
    return {
      "teacher_ids":token_ids, "toy_teacher_probs":list(PROBS),
      "teacher_token_strings":list(WORDS),"student_pieces":["a","b","c"],
      "initial_boundary":{
         "exact_next":oracle0,
         "p1_full_distribution":p1,
         "p1_TV_vs_exact":tv(p1,oracle0),
         "pruned_teacher_distribution":pruned,
         "pruned_TV_vs_exact":tv(pruned,oracle0),
         "pruned_retained_teacher_mass":sum(PROBS[i] for i in SURVIVING),
         "pruned_deleted_teacher_mass":1-sum(PROBS[i] for i in SURVIVING),
         "p1_top3_TV_vs_exact":tv(dist(PROBS,(1,2,5)),oracle0)
      },
      "after_student_prefix_a":{
         "exact_next":oracle_a,
         "unmodified_boundary_p1_reused_INELIGIBLE":p1,
         "reused_p1_TV_vs_exact":tv(p1,oracle_a),
         "pruned_iid_teacher_next_AFTER_REWRITING_PROCESS":pruned,
         "pruned_TV_vs_original_exact":tv(pruned,oracle_a),
         "one_teacher_token_continuation_only":continuation,
         "continuation_only_TV_vs_full_exact":tv(continuation,oracle_a),
         "end_mass_among_teacher_tokens_matching_a":end_mass/total,
      },
      "after_student_prefix_ab":{"exact_next":oracle_ab},
      "alm":{
         "shared_chunk_alignment_ab":{"teacher_tokens":1,"student_tokens":2,
            "chunks":al.n_chunks,"byte_span":al.total_bytes},
         "main_path_vs_exact_string_prefix_events":alm_rows,
         "categorical_next_token_distribution":None,"categorical_TV_vs_exact":None,
         "reason":"ALM matches a selected chunk event via binary likelihood divergence; not a next-piece categorical target"
      },
      "byte_string_marginal":{
         "initial_boundary":oracle0,"after_a":oracle_a,"after_ab":oracle_ab,
         "TV_against_itself":0.0,
         "qualification":"EXACT for IID fixture only; general autoregressive teacher requires all relevant prefix branch conditionals"
      }
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    a=ap.parse_args()
    src=SRC/"fixtures/toy_mass_comparison_20261024.json"
    fixture=json.loads(src.read_text())
    out={"label":"SYNTHETIC/TOY", "method":"CPU deterministic fixed probability and repo fixtures",
         "fixture":str(src.relative_to(REPO)),"contexts":["at boundary","after a","after ab"],
         "teachers":{}}
    for teacher,row in fixture["rows"].items():
        result=run_case(row["teacher_ids"])
        assert math.isclose(result["after_student_prefix_a"]["exact_next"]["1"],
                            row["full_sequence_after_a_exact"]["1"],abs_tol=1e-12)
        assert math.isclose(result["initial_boundary"]["p1_top3_TV_vs_exact"],
                            row["top3_vs_exact_boundary_tv"],abs_tol=1e-12)
        out["teachers"][teacher]=result
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for key,r in out["teachers"].items():
        b=r["initial_boundary"]; i=r["after_student_prefix_a"]
        print(f"{key}: at shared boundary P1 TV {b['p1_TV_vs_exact']:.6f}; pruned TV {b['pruned_TV_vs_exact']:.6f}; "+
              f"top3 P1 TV {b['p1_top3_TV_vs_exact']:.6f}; inside-a *invalid reuse* P1 TV {i['reused_p1_TV_vs_exact']:.6f}; "+
              f"continuation-only TV {i['continuation_only_TV_vs_full_exact']:.6f}; ALM next-token TV N/A")
if __name__=="__main__": main()
