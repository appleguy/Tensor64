#!/usr/bin/env python3
"""S2-IF (constraint-following) SFT candidate, two stages around the existing Lane M screen code (not rewritten):

  prep   : raw smol-constraints (+ optional Tulu-3 persona IF) -> Tulu role-framing drop -> IFEval 8-gram hard drop (all 541 prompts, lowercased
           whitespace tokens, any user/assistant turn) -> constraint parse + verify-original (s2if_constraints_v1) -> candidate JSONL in
           the `smoltalk` input format of screen_existing_sft_v1.py.  Every drop is logged (stage, reason, id, text head).
  (then run, unchanged: screen_existing_sft_v1.py -> refine_screened_v2.py -> refine_screened_v3.py)
  finish : constraint-aware c96 truncation (build_selection_corpus_v1.truncate; drop when the cut breaks a constraint) + 1:1 mix with the
           S1 v3 c96 rows + compile with the document-disjoint v2 builder (frozen 8192 tokenizer, 5% prompt-disjoint validation).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import s2if_constraints_v1 as C  # noqa: E402

ROLE = re.compile(r"(?is)^\s*(as an? |as the |as my |you are |you're |you will be |imagine you|imagine that you|imagine yourself|imagine being|act as|acting as|"
                  r"pretend|assume the|assume you|play the role|take on the role|take the role|suppose you|i want you to act|i want you to be|"
                  r"role[- ]?play|in the role of|from the perspective of|speak as|respond as|answer as)")
TULU_SAFE = {"punctuation:use no comma", "keywords:exclude words", "case:in english and lowercase", "in english and capital", "format:title"}
TULU_CUE = re.compile(r"(?i)(\bat least\b|\bat most\b|\bno more than\b|\bless than\b|\bfewer than\b|\bexactly\b|\bparagraphs?\b|\bbullet|\bsections?\b|\bpostscript|\bp\.s\b|"
                      r"\bconclude|\bfinish|\bend (?:with|your|the)\b|\bstart (?:with|your)\b|\bbegin with\b|\bjson\b|\bquot|\bnumber of\b|\bwords? (?:long|or)\b|"
                      r"\b\d+\s+words\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:sentences?|lines?|items?|points?|paragraphs?|bullets?)\b|"
                      r"\bplaceholder|\brepeat\b|\bletter\b|\bcapital words\b|\bfrequency\b|\btwice\b|\bseparated\b|\bmarkdown\b|\bhighlight)")


S1_CUE = re.compile(TULU_CUE.pattern + r"|\b\d+[- ]words?\b|\bwords?\b.{0,20}\b(?:minimum|maximum|limit)|\b(?:minimum|maximum) of\b|\bin\s+\d+\s+(?:sentences|paragraphs)\b", re.I)


def sha_text(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def grams(tokens, n=8):
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def load_ifeval(path):
    g, n = {}, 0
    for line in Path(path).open(encoding="utf-8"):
        r = json.loads(line)
        n += 1
        for x in grams(r["prompt"].lower().split()):
            g.setdefault(x, r["key"])
    return g, n


class Decon:
    """IFEval decontamination. mode 'strict' = any shared 8-gram (v1). mode 'v2' = remove IFEval instruction-template spans on both sides
    (official instruction description strings + any 8-gram occurring in >=5 distinct IFEval prompts), then hard-drop any remaining shared 8-gram
    inside the surviving runs, and near-duplicates (5-gram-shingle Jaccard >= 0.5 vs any IFEval prompt)."""

    def __init__(self, ifeval_path, ifeval_dir, mode):
        import ast
        self.mode = mode
        self.prompts = [json.loads(l)["prompt"] for l in Path(ifeval_path).open(encoding="utf-8")]
        self.strict = {}
        for i, p in enumerate(self.prompts):
            for g in grams(p.lower().split()):
                self.strict.setdefault(g, i)
        cnt = collections.defaultdict(set)
        for i, p in enumerate(self.prompts):
            for g in grams(p.lower().split()):
                cnt[g].add(i)
        self.template = {g for g, v in cnt.items() if len(v) >= 5}
        self.n_data_template = len(self.template)
        src = Path(ifeval_dir, "instruction_following_eval", "instructions.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for piece in re.split(r"\{[^}]*\}", node.value):
                    self.template |= grams(piece.lower().split())
        # also the option lists in the registry (e.g. 'My answer is yes.')
        self.n_template = len(self.template)
        self.ref = {}
        for i, p in enumerate(self.prompts):
            for run in self.runs(p.lower().split()):
                for g in grams(run):
                    self.ref.setdefault(g, i)
        self.shingles = [self.sh(p) for p in self.prompts]

    @staticmethod
    def sh(text, n=5):
        w = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

    def runs(self, toks):
        mark = [False] * len(toks)
        for i in range(len(toks) - 7):
            if " ".join(toks[i:i + 8]) in self.template:
                for j in range(i, i + 8):
                    mark[j] = True
        out, cur = [], []
        for t, m in zip(toks, mark):
            if m:
                if cur:
                    out.append(cur); cur = []
            else:
                cur.append(t)
        if cur:
            out.append(cur)
        return out

    def strict_hit(self, text):
        h = next((g for g in grams(text.lower().split()) if g in self.strict), None)
        return (self.strict[h], h) if h else None

    def v2_hit(self, user, texts):
        """texts: all turns. returns (kind, key, detail) or None"""
        for t in texts:
            for run in self.runs(t.lower().split()):
                h = next((g for g in grams(run) if g in self.ref), None)
                if h:
                    return ("topic_8gram", self.ref[h], h)
        s = self.sh(user)
        if s:
            for i, o in enumerate(self.shingles):
                if o and len(s & o) / len(s | o) >= 0.5:
                    return ("near_dup_jaccard", i, "")
        return None


def prep(a):
    import pyarrow.parquet as pq
    out = a.out
    out.mkdir(parents=True)
    ife, n_ife = load_ifeval(a.ifeval)
    if n_ife != 541:
        raise SystemExit("IFEval input must have 541 prompts")
    dec = Decon(a.ifeval, a.ifeval_dir, a.decontam)
    v1v2 = collections.Counter()
    rows = []
    for split in ("train", "test"):
        for i, r in enumerate(pq.read_table(a.smol_dir / f"{split}-00000-of-00001.parquet").to_pylist()):
            rows.append({"id": f"smolcon:{split}:{i}", "src": "smol_constraints", "messages": r["messages"], "tags": None})
    if a.tulu:
        for r in pq.read_table(a.tulu).to_pylist():
            rows.append({"id": "tulu_if:" + r["id"], "src": "tulu_if", "messages": r["messages"], "tags": r["constraints"]})
    cnt = collections.Counter()
    drops = (out / "prep_drops.jsonl").open("w", encoding="utf-8")
    kept = (out / "candidates_smoltalk_format.jsonl").open("w", encoding="utf-8")
    meta = {}
    boundary = []
    type_stats = collections.defaultdict(collections.Counter)  # type -> stage-outcome counts (rows with that type)

    def drop(r, stage, reason, types=()):
        cnt[(r["src"], stage, reason)] += 1
        for t in types or ["(unparsed)"]:
            type_stats[(r["src"], t)][stage + ":" + reason.split(":")[0]] += 1
        m = r["messages"]
        drops.write(json.dumps({"id": r["id"], "src": r["src"], "stage": stage, "reason": reason, "user": m[0]["content"][:300],
                                "assistant": m[-1]["content"][:300]}, ensure_ascii=False) + "\n")

    for r in rows:
        cnt[(r["src"], "0_input", "rows")] += 1
        m = r["messages"]
        if len(m) != 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
            drop(r, "1_structure", "not_single_turn_user_assistant"); continue
        u, asst = m[0]["content"], m[1]["content"]
        if r["src"] == "tulu_if" and ROLE.match(u):
            drop(r, "2_role_framing", "tulu_prompt_opens_with_role_framing"); continue
        # IFEval 8-gram hard drop over every turn
        hit = None
        for role, txt in (("user", u), ("assistant", asst)):
            h1 = dec.strict_hit(txt)
            if h1:
                hit = (role, h1[0], h1[1]); break
        h2 = dec.v2_hit(u, [u, asst])
        v1v2[(r["src"], "v1_hit" if hit else "v1_clear", "v2_hit" if h2 else "v2_clear")] += 1
        if hit and not h2 and len(boundary) < 400:
            boundary.append({"id": r["id"], "v1": hit[2], "user": u[:400], "assistant": asst[:300]})
        if a.decontam == "v2":
            hit = ("v2", h2[1], h2[0] + ":" + h2[2]) if h2 else None
        if hit:
            drop(r, "3_ifeval_8gram", f"{hit[0]}_turn_shares_8gram_with_ifeval_key_{hit[1]}:{hit[2]}"); continue
        if r["src"] == "smol_constraints":
            cs, why = C.parse(u)
            if why:
                drop(r, "4_constraint_parse", why); continue
            types = C.types_of(cs)
            bad = C.verify(cs, asst)
            if bad:
                drop(r, "5_original_violates_constraint", "violates:" + bad, types); continue
            meta[r["id"]] = types
        else:
            tags = set(r["tags"])
            if not tags <= TULU_SAFE:
                drop(r, "4_constraint_parse", "tulu_tags_not_truncation_safe:" + "|".join(sorted(tags - TULU_SAFE))); continue
            cue = TULU_CUE.search(u)
            if cue:
                drop(r, "4_constraint_parse", "tulu_fragile_text_cue:" + cue.group(0).lower()); continue
            meta[r["id"]] = sorted(tags)
        for t in meta[r["id"]]:
            type_stats[(r["src"], t)]["prep_kept"] += 1
        cnt[(r["src"], "6_prep_kept", "rows")] += 1
        kept.write(json.dumps({"id": r["id"], "source_id": r["src"], "provenance": {"subsource": r["src"]}, "messages": m}, ensure_ascii=False) + "\n")
    kept.close(); drops.close()
    (out / "decontam_v1_vs_v2.json").write_text(json.dumps({"|".join(k): v for k, v in sorted(v1v2.items())}, indent=1))
    (out / "boundary_kept_v2_dropped_v1.json").write_text(json.dumps(boundary, indent=1, ensure_ascii=False))
    (out / "prep_meta_types.json").write_text(json.dumps(meta, sort_keys=True))
    (out / "prep_counts.json").write_text(json.dumps({"|".join(k): v for k, v in sorted(cnt.items())}, indent=1, sort_keys=True))
    (out / "prep_type_stats.json").write_text(json.dumps({"|".join(k): dict(v) for k, v in sorted(type_stats.items())}, indent=1, sort_keys=True))
    agg = collections.Counter()
    for (s, st, rs), v in cnt.items():
        agg[(s, st, rs.split(":")[0].split("_key_")[0])] += v
    for k, v in sorted(agg.items()):
        print(v, *k)


def finish(a):
    from tokenizers import Tokenizer
    from build_selection_corpus_v1 import FROZEN_8K_SHA, sha_file, truncate
    if sha_file(a.tokenizer_dir / "tokenizer.json") != FROZEN_8K_SHA:
        raise SystemExit("not the frozen 8192 tokenizer")
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    meta = json.loads(a.prep_meta.read_text())
    ife, _ = load_ifeval(a.ifeval)
    dec = Decon(a.ifeval, a.ifeval_dir, a.decontam)
    a.work_dir.mkdir(parents=True)
    cnt = collections.Counter()
    type_stats = collections.defaultdict(collections.Counter)
    drops = (a.work_dir / "finish_drops.jsonl").open("w", encoding="utf-8")
    cons_rows = []
    for split in ("train", "heldout"):
        for line in (a.screened_dir / f"{split}_clean_sft.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            cnt["screened_in"] += 1
            m = r["messages"]
            u, asst = m[0]["content"], m[1]["content"]
            types = meta[r["id"]]
            tulu = r["id"].startswith("tulu_if:")
            new, cut = truncate(asst, tk, a.max_tokens)
            reason = None
            if new is None:
                reason = "cannot_cut_cleanly_within_%d_tokens" % a.max_tokens
            elif tulu:
                tags = set(types)
                if "case:in english and lowercase" in tags and not C.official("change_case:english_lowercase")(new): reason = "case:in english and lowercase"
                elif "in english and capital" in tags and not C.official("change_case:english_capital")(new): reason = "in english and capital"
                elif "punctuation:use no comma" in tags and not C.official("punctuation:no_comma")(new): reason = "punctuation:use no comma"
                elif "format:title" in tags and not C.official("detectable_format:title")(new): reason = "format:title"
                if reason:
                    reason = "truncation_breaks:" + reason
            else:
                cs, why = C.parse(u)
                assert not why, (r["id"], why)
                bad = C.verify(cs, new)
                if bad:
                    reason = "truncation_breaks:" + bad
            if reason:
                cnt["dropped:" + reason.split(":")[0]] += 1
                for t in types:
                    type_stats[(r["id"].split(":")[0], t)]["finish_dropped:" + reason] += 1
                drops.write(json.dumps({"id": r["id"], "reason": reason, "user": u[:300], "assistant_head": asst[:200], "assistant_tokens": len(tk.encode(asst).ids)}, ensure_ascii=False) + "\n")
                continue
            for t in types:
                type_stats[(r["id"].split(":")[0], t)]["kept" + ("_truncated" if cut else "_unchanged")] += 1
            cnt["kept"] += 1; cnt["kept_truncated" if cut else "kept_unchanged"] += 1
            r["messages"] = [m[0], {"role": "assistant", "content": new}]
            r["s2if_types"] = types
            cons_rows.append(r)
    drops.close()
    # S1 v3 c96 rows (same recipe as build_truncated_corpus_v1) from the TRAIN file only, deterministic hash-ordered sample of the same size
    s1 = []
    for line in (a.s1_dir / "train_clean_sft.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        new, ok = [], True
        for m in r["messages"]:
            if m["role"] != "assistant":
                new.append(m); continue
            t, _ = truncate(m["content"], tk, a.max_tokens)
            if t is None:
                ok = False; break
            new.append({"role": "assistant", "content": t})
        if ok and ((a.decontam == "strict" and any(g in ife for t in new for g in grams(t["content"].lower().split())))
                   or (a.decontam == "v2" and dec.v2_hit(new[0]["content"], [t["content"] for t in new]))):
            cnt["s1v3_c96_dropped_ifeval_8gram"] += 1
        elif ok and any(S1_CUE.search(t["content"]) for t in new if t["role"] == "user"):
            cnt["s1v3_c96_dropped_length_or_format_cue_in_prompt"] += 1  # a 96-token cut would contradict an explicit length/format request
        elif ok:
            r["messages"] = new
            s1.append(r)
    cnt["s1v3_c96_pool"] = len(s1)
    n_mix = int(round(len(cons_rows) * a.s1_ratio))
    s1.sort(key=lambda r: sha_text("s2if-mix:" + r["id"]))
    s1 = sorted(s1[:n_mix], key=lambda r: r["id"])
    cnt["s1v3_c96_mixed"] = len(s1)
    allrows = sorted(cons_rows + s1, key=lambda r: sha_text("s2if-order:" + r["id"]))
    train = a.work_dir / "train_clean_sft.jsonl"
    with train.open("x", encoding="utf-8") as w:
        for r in allrows:
            w.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (a.work_dir / "finish_counts.json").write_text(json.dumps(dict(cnt), indent=1, sort_keys=True))
    (a.work_dir / "finish_type_stats.json").write_text(json.dumps({"|".join(k): dict(v) for k, v in sorted(type_stats.items())}, indent=1, sort_keys=True))
    rep = json.loads((a.s1_dir / "filter_report.json").read_text())
    from experiments.t64_quality.build_document_disjoint_corpus_v2 import build
    manifest = {"schema": "t64-raw-document-source-list-v2", "tokenizer_sha256": FROZEN_8K_SHA, "require_source_groups": True,
                "source_files": [{"path": str(train), "sha256": sha_file(train), "family": "dialogue",
                                  "origin": f"s2if: {len(cons_rows)} constraint rows + {len(s1)} S1v3-c{a.max_tokens} rows; S1 dir report {sha_file(a.s1_dir / 'filter_report.json')[:16]}"}]}
    mp = a.work_dir / "source_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    extra = {"english_only_no_code_screen": True, "math_exclusion_screen": True, "instruction_sft_only": True,
             "refusal_safety_persona_screen": True, "locked_eval_and_factual_items_screened": True, "ifeval_541_8gram_hard_drop": True,
             "truncate_assistant_tokens": a.max_tokens, "owner_approval_for_gpu_training": False, "raw_source_rights_unreviewed": True,
             "locked_eval_semantic_overlap_verified": False, "constraint_rows": len(cons_rows), "s1v3_c96_rows": len(s1),
             "note": "S2-IF candidate: constraint-following rows + S1 v3 c96 mix"}
    r = build(mp, a.tokenizer_dir, a.out, val_ppm=a.val_ppm, extra_manifest=extra)
    print(json.dumps({"train_tokens": r["token_counts"].get("dialogue:train"), "val_tokens": r["token_counts"].get("dialogue:val"),
                      "manifest_sha256": sha_file(a.out / "build_manifest.json"), **cnt}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--smol-dir", type=Path, required=True)
    p.add_argument("--tulu", type=Path)
    p.add_argument("--ifeval", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decontam", choices=["strict", "v2"], default="strict")
    p.add_argument("--ifeval-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015"))
    f = sub.add_parser("finish")
    f.add_argument("--screened-dir", type=Path, required=True)
    f.add_argument("--prep-meta", type=Path, required=True)
    f.add_argument("--s1-dir", type=Path, required=True)
    f.add_argument("--tokenizer-dir", type=Path, required=True)
    f.add_argument("--work-dir", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--ifeval", type=Path, required=True)
    f.add_argument("--decontam", choices=["strict", "v2"], default="strict")
    f.add_argument("--ifeval-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015"))
    f.add_argument("--max-tokens", type=int, default=96)
    f.add_argument("--s1-ratio", type=float, default=1.0)
    f.add_argument("--val-ppm", type=int, default=50000)
    a = ap.parse_args()
    {"prep": prep, "finish": finish}[a.cmd](a)


if __name__ == "__main__":
    main()
