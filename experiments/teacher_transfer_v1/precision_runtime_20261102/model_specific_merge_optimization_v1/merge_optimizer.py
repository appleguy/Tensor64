"""Dependency-closed teacher-token frequency-weighted ASCII BPE merge selector.

This is a source-native merge-graph heuristic inspired by leaf-pruning/AdaptBPE.
It is NOT a replication of published algorithms or exact likelihood scoring.
"""
from __future__ import annotations

import copy
import functools
import json
import math
from collections import Counter
from tokenizers import Tokenizer

def _prepare_source(parent,helper):
    bases=set(helper.BYTE_TO_GLYPH.values())
    vocab=parent["model"]["vocab"]
    if parent["model"]["type"]!="BPE" or not bases.issubset(vocab):
        raise ValueError("Only source native ByteLevel BPE with full bases")
    added={x["content"] for x in parent.get("added_tokens",[])}
    parents={}
    ranked={}
    # Some source BPEs (notably ignore_merges=true) store original merge rows
    # whose inputs are NOT already reachable at that source rank. They cannot
    # be safely retained by sorting on the original rank alone. Preserve
    # only source-order-derivable ASCII merge nodes; never silently repair
    # non-topological ancestry by changing the source's merge order.
    seen_source_rank=set(bases)
    merges=parent["model"]["merges"]
    for rank,row in enumerate(merges):
        left,right=helper.parse_merge(row)
        piece=left+right
        if piece in parents:continue
        if (piece not in vocab or piece in added or
            not helper.merged_ascii(piece) or
            left not in seen_source_rank or right not in seen_source_rank):
            continue
        parents[piece]=(left,right)
        ranked[piece]=rank
        seen_source_rank.add(piece)
    if len(parents)<16126:
        raise ValueError("Original source has too few ASCII merge nodes")
    return bases,parents,ranked


def make_selector(parent,helper):
    bases,parents,ranked=_prepare_source(parent,helper)
    visiting=set()
    @functools.lru_cache(maxsize=None)
    def closure(piece):
        if piece in bases:return ()
        if piece in visiting:
            raise ValueError("BPE merge graph cyclic")
        pair=parents.get(piece)
        if pair is None:return None
        visiting.add(piece)
        merged=set()
        for part in pair:
            branch=closure(part)
            if branch is None:
                visiting.remove(piece)
                return None
            merged.update(branch)
        merged.add(piece)
        visiting.remove(piece)
        return tuple(sorted(merged,key=ranked.__getitem__))
    return bases,parents,ranked,closure


def _student_from_selected(parent,retained,selected,helper):
    if len(selected)!=256+16126 or len(retained)!=16126:
        raise ValueError("Wrong optimized BPE merged/ID count")
    doc=copy.deepcopy(parent)
    sorted_glyphs=sorted(selected,key=parent["model"]["vocab"].__getitem__)
    doc["model"]["vocab"]={
      helper.EOS:0,helper.PAD:1,
      **{piece:idx+2 for idx,piece in enumerate(sorted_glyphs)}}
    doc["model"]["merges"]=retained
    doc["model"]["unk_token"]=None
    doc["added_tokens"]=[
      {"id":i,"content":label,"single_word":False,"lstrip":False,
       "rstrip":False,"normalized":False,"special":True}
      for i,label in enumerate((helper.EOS,helper.PAD))]
    doc["normalizer"]=None
    doc["post_processor"]=None
    doc["padding"]=None
    doc["truncation"]=None
    helper.validate_child(doc,retained,selected)
    tok=Tokenizer.from_str(json.dumps(doc,ensure_ascii=False))
    if tok.get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("HF optimized tokenizer serialization width differs")
    for sample in ("abc def 123"," \n\tA","é e\u0301","東京","😀","A\x00B",
                   "def foo(x):\n  return x + 42"):
        helper.encode_exact(tok,doc,sample)
    return tok,doc


def _rank_fill(selected,parents,ranked,bases,budget):
    # Filling in original source-merge order keeps full closure and supplies
    # 16,126 learned pieces even when native teacher emits a narrow lexicon.
    appended=0
    for piece in sorted(parents,key=ranked.__getitem__):
        if len(selected)>=budget:break
        if piece in selected:continue
        a,b=parents[piece]
        if a in selected and b in selected:
            selected.add(piece)
            appended+=1
    if len(selected)!=budget:
        raise ValueError("Source ASCII reachable merge graph cannot fill 16K budget")
    return appended


def optimize(parent,helper,emitted_weighted,profile):
    bases,parents,ranked,closure=make_selector(parent,helper)
    budget=256+16126
    selected=set(bases)
    common={
      "source_ascii_merges_available":len(parents),
      "source_native_emitted_candidate_pieces":len(emitted_weighted),
      "original_teacher_merge_dependency_closure_enforced":True,
      "original_source_merge_prefix_retained":False,
      "new_student_normalizer":None,
    }
    if profile=="rank_asc":
        appended=_rank_fill(selected,parents,ranked,bases,budget)
        common["merge_target_packages_selected"]=0
        common["original_rank_fill"]=appended
    else:
        if profile not in ("frequency_closure","length_closure"):
            raise ValueError("Unknown preregistered search profile")
        package=[]
        for piece,weight in emitted_weighted.items():
            if weight<=0 or piece not in ranked:continue
            branch=closure(piece)
            if branch is None:continue
            raw=helper.piece_bytes(piece)
            if raw is None or len(raw)<=1 or any(v>=128 for v in raw):continue
            # Frozen source-emitted frequency × length-gain / ancestor cost.
            initial_cost=len(branch)
            if profile=="frequency_closure":
                priority=weight*math.sqrt(len(raw))/math.sqrt(1+initial_cost)
            else:
                priority=weight**0.75*(len(raw)-1)**1.25/(1+initial_cost)
            package.append((priority,ranked[piece],piece,branch,weight))
        package.sort(key=lambda e:(-e[0],e[1],e[2]))
        counts=Counter()
        for _,rank,piece,branch,weight in package:
            needed=[x for x in branch if x not in selected]
            if not needed:continue
            if len(selected)+len(needed)>budget:
                counts["packages_over_budget"]+=1
                continue
            # Every piece is dependency-closed in the ORIGINAL source graph.
            selected.update(needed)
            counts["packages_selected"]+=1
            counts["new_merged_pieces"]+=len(needed)
            if len(selected)==budget:break
        appended=_rank_fill(selected,parents,ranked,bases,budget)
        common.update({
            "merge_target_packages_selected":counts["packages_selected"],
            "original_rank_fill":appended,
            "packages_skipped_budget":counts["packages_over_budget"],
            "score_formula":profile,
        })
    retained=[
        parent["model"]["merges"][ranked[piece]]
        for piece in sorted(selected-bases,key=ranked.__getitem__)]
    tok,doc=_student_from_selected(parent,retained,selected,helper)
    common["merge_count"]=len(retained)
    common["original_teacher_merge_first_selected_rank"]=min(
       ranked[k] for k in selected-bases)
    common["original_teacher_merge_last_selected_rank"]=max(
       ranked[k] for k in selected-bases)
    return tok,doc,common
