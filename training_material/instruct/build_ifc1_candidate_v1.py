#!/usr/bin/env python3
"""IFC1 teacher-IF SFT arm: adapter around build_s2if_candidate_v1 (Decon v2, S1 pool recipe, document-disjoint v2 builder; unmodified).
  prep   : verified/sft.jsonl -> drop system prompt (S2-IF v2 rows were [user, assistant]) -> all constraint_results true -> Decon v2 (IFEval-541 prompts)
           -> candidate JSONL in screen_existing_sft_v1 'smoltalk' format.  (then run unchanged: screen_existing_sft_v1 -> refine_screened_v2 -> v3)
  finish : hard 96-token cap on assistant (DROP, never truncate) + general rows = round(0.25*constraint rows) from the S1 v3 c96 pool (same
           decontam v2 + length/format-cue rules as S2-IF v2), sampled with random.Random(1996) -> compile with document-disjoint v2 builder."""
from __future__ import annotations
import argparse, collections, json, random, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
import build_s2if_candidate_v1 as B  # noqa: E402


def prep(a):
    dec = B.Decon(a.ifeval, a.ifeval_dir, "v2")
    cnt = collections.Counter(); a.out.mkdir(parents=True)
    drops = (a.out / "prep_drops.jsonl").open("w", encoding="utf-8")
    kept = (a.out / "candidates_smoltalk_format.jsonl").open("w", encoding="utf-8")
    for line in a.rows.open(encoding="utf-8"):
        r = json.loads(line); cnt["input"] += 1
        m = r["messages"]
        assert [x["role"] for x in m] == ["system", "user", "assistant"], r["id"]
        if cnt["input"] == 1: cnt["system_prompts_dropped_per_row"] = 1
        if not all(r["constraint_results"]):
            cnt["drop:constraint_result_false"] += 1; continue
        msgs = [{"role": "user", "content": m[1]["content"]}, {"role": "assistant", "content": m[2]["content"]}]
        h = dec.v2_hit(msgs[0]["content"], [x["content"] for x in msgs])
        if h:
            cnt["drop:ifeval_" + h[0]] += 1
            drops.write(json.dumps({"id": r["id"], "kind": h[0], "key": h[1], "detail": h[2]}) + "\n"); continue
        cnt["prep_kept"] += 1
        kept.write(json.dumps({"id": "ifc1:" + r["id"], "source_id": "ifc1_artemis", "provenance": {"subsource": "ifc1_artemis"}, "messages": msgs,
                               "ifc1_types": sorted({c["type"] for c in r["constraints"]})}, ensure_ascii=False) + "\n")
    (a.out / "prep_counts.json").write_text(json.dumps(dict(cnt), indent=1, sort_keys=True)); print(dict(cnt))


def finish(a):
    from tokenizers import Tokenizer
    from build_selection_corpus_v1 import FROZEN_8K_SHA, sha_file, truncate
    assert sha_file(a.tokenizer_dir / "tokenizer.json") == FROZEN_8K_SHA
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    dec = B.Decon(a.ifeval, a.ifeval_dir, "v2")
    a.work_dir.mkdir(parents=True); cnt = collections.Counter()
    cons, atoks = [], []
    for split in ("train", "heldout"):
        for line in (a.screened_dir / f"{split}_clean_sft.jsonl").open(encoding="utf-8"):
            r = json.loads(line); cnt["screened_in"] += 1
            n = len(tk.encode(r["messages"][1]["content"]).ids)
            if n > a.max_tokens:
                cnt["dropped_by_cap_gt_%d" % a.max_tokens] += 1; continue
            cons.append(r); atoks.append(n)
    cnt["constraint_rows_kept"] = len(cons)
    s1 = []
    for line in (a.s1_dir / "train_clean_sft.jsonl").open(encoding="utf-8"):
        r = json.loads(line); new, ok = [], True
        for m in r["messages"]:
            if m["role"] != "assistant": new.append(m); continue
            t, _ = truncate(m["content"], tk, a.max_tokens)
            if t is None: ok = False; break
            new.append({"role": "assistant", "content": t})
        if ok and dec.v2_hit(new[0]["content"], [t["content"] for t in new]): cnt["s1v3_c96_dropped_ifeval_v2"] += 1
        elif ok and any(B.S1_CUE.search(t["content"]) for t in new if t["role"] == "user"): cnt["s1v3_c96_dropped_length_or_format_cue_in_prompt"] += 1
        elif ok: r["messages"] = new; s1.append(r)
    cnt["s1v3_c96_pool"] = len(s1)
    n_gen = int(round(0.25 * len(cons)))
    s1.sort(key=lambda r: r["id"])
    s1 = sorted(random.Random(1996).sample(s1, n_gen), key=lambda r: r["id"])
    cnt["general_rows"] = len(s1)
    allrows = sorted(cons + s1, key=lambda r: B.sha_text("ifc1-order:" + r["id"]))
    train = a.work_dir / "train_clean_sft.jsonl"
    with train.open("x", encoding="utf-8") as w:
        for r in allrows: w.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (a.work_dir / "finish_counts.json").write_text(json.dumps(dict(cnt), indent=1, sort_keys=True))
    gt = [len(tk.encode(r["messages"][1]["content"]).ids) for r in s1]
    def st(x): x = sorted(x); return {"n": len(x), "median": statistics.median(x), "mean": round(statistics.mean(x), 1), "p90": x[int(0.9 * (len(x) - 1))], "max": x[-1]}
    stats = {"constraint": st(atoks), "general": st(gt), "all": st(atoks + gt)}
    (a.work_dir / "answer_token_stats.json").write_text(json.dumps(stats, indent=1))
    rep = a.s1_dir / "filter_report.json"
    from experiments.t64_quality.build_document_disjoint_corpus_v2 import build
    manifest = {"schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": FROZEN_8K_SHA, "require_source_groups": True,
                "source_files": [{"path": str(train), "sha256": sha_file(train), "family": "dialogue",
                                  "origin": f"ifc1: {len(cons)} constraint rows + {len(s1)} S1v3-c{a.max_tokens} rows; S1 dir report {sha_file(rep)[:16]}"}]}
    mp = a.work_dir / "source_manifest.json"; mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    extra = {"english_only_no_code_screen": True, "math_exclusion_screen": True, "instruction_sft_only": True, "refusal_safety_persona_screen": True,
             "locked_eval_and_factual_items_screened": True, "ifeval_541_8gram_hard_drop": True, "truncate_assistant_tokens": a.max_tokens,
             "owner_approval_for_gpu_training": False, "raw_source_rights_unreviewed": True, "locked_eval_semantic_overlap_verified": False,
             "constraint_rows": len(cons), "s1v3_c96_rows": len(s1), "general_sample_seed": 1996, "system_prompt_dropped": True,
             "note": "IFC1 teacher-IF SFT arm: constraint rows (cap-dropped, not truncated) + S1 v3 c96 general rows at 25% of constraint rows"}
    r = build(mp, a.tokenizer_dir, a.out, val_ppm=a.val_ppm, extra_manifest=extra)
    print(json.dumps({"train_tokens": r["token_counts"].get("dialogue:train"), "val_tokens": r["token_counts"].get("dialogue:val"),
                      "manifest_sha256": sha_file(a.out / "build_manifest.json"), **cnt, "stats": stats}))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    DIR = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015")
    p = sub.add_parser("prep"); p.add_argument("--rows", type=Path, required=True); p.add_argument("--ifeval", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--ifeval-dir", type=Path, default=DIR)
    f = sub.add_parser("finish")
    for k in ("screened-dir", "s1-dir", "tokenizer-dir", "work-dir", "out", "ifeval"): f.add_argument("--" + k, type=Path, required=True)
    f.add_argument("--ifeval-dir", type=Path, default=DIR); f.add_argument("--max-tokens", type=int, default=96); f.add_argument("--val-ppm", type=int, default=50000)
    a = ap.parse_args(); {"prep": prep, "finish": finish}[a.cmd](a)

if __name__ == "__main__":
    main()
