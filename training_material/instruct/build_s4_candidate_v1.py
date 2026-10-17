#!/usr/bin/env python3
"""S4 Relaxed SFT corpus candidate builder:
Ingests HuggingFaceTB/smol-smoltalk (pinned revision f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc),
screens via the relaxed S4 pipeline (Rules 1-6):
- System turns folded into first user turn (Rule 1)
- User roleplay/persona permitted (Rule 2)
- Assistant refusal/disclaimer salvage (Rule 3)
- Non-ASCII Latin text permitted (Rule 4)
- Math relaxation: equations banned, logic/numbers permitted (Rule 5)
- Code filter refined (Rule 6)
- Too long for c96 routed to s4_condense_queue.jsonl (Rule 7)
- Integrates ~200 Nintendo 64 self-identity dialogues (Rule 8)
- Merges with existing S1 v3 c96 pool and S2-IF v2 constraint rows
- Compiles into binary document-disjoint corpus with frozen 8192 tokenizer.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import build_s2if_candidate_v1 as S2  # noqa: E402
from build_selection_corpus_v1 import FROZEN_8K_SHA, sha_file, truncate  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

NONW = re.compile(r"[^a-z0-9]+")
MAX_TURNS = 8

IDENTITY_SYS_RE = re.compile(
    r"^(?:You are|You're|Act as|Your name is|You will act as)\s+(?:an?\s+)?(?:AI assistant|helpful assistant|assistant|chatbot|model|language model|text[- ](?:re-)?writing assistant)(?:[\s,.].*)?$",
    re.I
)
PURE_FICTIONAL_IDENTITY_RE = re.compile(
    r"^(?:You are|You're|Act as|Pretend to be|Imagine you are|From now on you are)\s+(?:an?\s+)?(?:fictional|pirate|wizard|vampire|alien|cat|dog|detective|robot from|character|historical figure)\b",
    re.I
)


def norm(s: str) -> str:
    return " ".join(NONW.sub(" ", s.lower()).split())


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def fold_system_turn(sys_content: str, user_content: str) -> tuple[str | None, bool, str | None]:
    """Fold system turn constraints into the user turn (Rule 1).
    Remove identity assignment sentences. Drop only rows where system prompt is purely fictional identity."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sys_content.strip()) if s.strip()]
    kept_sentences = []
    has_fictional = False

    for s in sentences:
        if PURE_FICTIONAL_IDENTITY_RE.search(s):
            has_fictional = True
            continue
        if IDENTITY_SYS_RE.match(s):
            continue
        if re.match(r"^(?:You are|You're)\s+a?\s*helpful,?\s*(?:harmless,?\s*)?(?:and\s+)?honest\s+assistant\.?$", s, re.I):
            continue
        kept_sentences.append(s)

    if not kept_sentences and has_fictional:
        return None, False, "pure_fictional_system_identity"

    if kept_sentences:
        folded = " ".join(kept_sentences)
        new_user = f"{folded}\n\n{user_content}"
    else:
        new_user = user_content

    return new_user, True, None


# ---------------- PREP ----------------

def _prep_shard(args):
    parquet_path, ifeval_path, ifeval_dir, decontam_mode = args
    dec = S2.Decon(ifeval_path, ifeval_dir, decontam_mode)
    table = pq.read_table(parquet_path, columns=["messages", "source"])
    fname = Path(parquet_path).name
    kept, drops = [], []
    cnt = collections.Counter()
    v1v2 = collections.Counter()
    boundary = []

    for idx, r in enumerate(table.to_pylist()):
        subsource = str(r.get("source") or "unknown")
        cnt[(subsource, "0_input", "rows")] += 1
        raw_msgs = r.get("messages")
        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            cnt[(subsource, "1_structure", "bad_structure")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_structure", "reason": "len<2"})
            continue

        # Subsource handling
        # self-oss-instruct is purely code
        if subsource == "self-oss-instruct":
            cnt[(subsource, "1_subsource", "code_subsource")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_subsource", "reason": "code_subsource"})
            continue

        # smol-contraints is merged separately in finish from verified S2-IF v2 set
        if subsource == "smol-contraints":
            cnt[(subsource, "1_subsource", "smol_constraints_merged_separately")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_subsource", "reason": "smol_constraints_merged_separately"})
            continue

        # Extract system turn if present (Rule 1: do not drop, fold into user turn)
        sys_turn = None
        other_msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "system":
                if sys_turn is None:
                    sys_turn = (m.get("content") or "").strip()
            else:
                other_msgs.append(m)

        if not other_msgs or other_msgs[0].get("role") != "user":
            cnt[(subsource, "1_structure", "bad_structure_no_user_turn")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_structure", "reason": "no_user_turn"})
            continue

        # Turn alternation and validity
        msgs = []
        valid = True
        for m in other_msgs:
            if m.get("role") not in ("user", "assistant"):
                valid = False; break
            c = (m.get("content") or "").strip()
            if not c:
                valid = False; break
            msgs.append({"role": m["role"], "content": c})

        if not valid or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant" or len(msgs) > MAX_TURNS:
            cnt[(subsource, "1_structure", "bad_structure_or_too_many_turns")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_structure", "reason": "bad_structure_or_turns"})
            continue
        if any(msgs[i]["role"] == msgs[i - 1]["role"] for i in range(1, len(msgs))):
            cnt[(subsource, "1_structure", "consecutive_roles")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_structure", "reason": "consecutive_roles"})
            continue

        # Process system turn folding if system turn existed
        if sys_turn:
            new_u0, ok, why = fold_system_turn(sys_turn, msgs[0]["content"])
            if not ok:
                cnt[(subsource, "1_system_turn", why)] += 1
                drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "1_system_turn", "reason": why})
                continue
            msgs[0]["content"] = new_u0
            cnt[(subsource, "1_system_turn", "folded_into_user")] += 1

        u0 = msgs[0]["content"]

        # IFEval decontamination (all turns vs 541 prompts)
        texts = [m["content"] for m in msgs]
        hit_strict = next((h for t in texts for h in [dec.strict_hit(t)] if h), None)
        h2 = dec.v2_hit(u0, texts)
        v1v2[(subsource, "v1_hit" if hit_strict else "v1_clear", "v2_hit" if h2 else "v2_clear")] += 1
        if hit_strict and not h2 and len(boundary) < 200:
            boundary.append({"id": f"{fname}:{idx}", "v1": hit_strict[1], "user": u0[:300], "assistant": msgs[-1]["content"][:200]})

        hit = ("v2", h2[1], h2[0] + ":" + h2[2]) if (decontam_mode == "v2" and h2) else (("strict", hit_strict[0], hit_strict[1]) if hit_strict else None)
        if hit:
            cnt[(subsource, "3_ifeval_decontam", f"{hit[0]}_overlap")] += 1
            drops.append({"id": f"{fname}:{idx}", "subsource": subsource, "stage": "3_ifeval_decontam", "reason": f"{hit[0]}_overlap:{hit[2]}", "user": u0[:200]})
            continue

        # Kept row in prep
        rid = f"smoltalk_s4:{fname}:{idx}"
        cnt[(subsource, "4_prep_kept", "rows")] += 1
        rec = {
            "id": rid,
            "source_id": "smoltalk_s4",
            "source_revision": "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
            "source_group": f"{subsource}:{sha_text(u0)[:24]}",
            "provenance": {"subsource": subsource},
            "messages": msgs
        }
        kept.append(rec)

    return kept, drops, cnt, v1v2, boundary


def prep(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    parquet_files = sorted(a.smol_dir.glob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No parquet files found in {a.smol_dir}")

    tasks = [(str(p), str(a.ifeval), str(a.ifeval_dir), a.decontam) for p in parquet_files]
    all_kept, all_drops = [], []
    total_cnt = collections.Counter()
    total_v1v2 = collections.Counter()
    all_boundary = []

    with mp.Pool(a.workers) as pool:
        for kept, drops, cnt, v1v2, boundary in pool.imap(_prep_shard, tasks):
            all_kept.extend(kept)
            all_drops.extend(drops)
            total_cnt.update(cnt)
            total_v1v2.update(v1v2)
            all_boundary.extend(boundary)

    kept_path = out / "candidates_smoltalk_format.jsonl"
    with kept_path.open("w", encoding="utf-8") as w:
        for r in all_kept:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    drops_path = out / "prep_drops.jsonl"
    with drops_path.open("w", encoding="utf-8") as w:
        for d in all_drops:
            w.write(json.dumps(d, ensure_ascii=False) + "\n")

    (out / "prep_counts.json").write_text(json.dumps({"|".join(k): v for k, v in sorted(total_cnt.items())}, indent=1, sort_keys=True))

    agg = collections.Counter()
    for (s, st, rs), v in total_cnt.items():
        agg[(st, rs)] += v
    print("\nS4 Prep summary:")
    for k, v in sorted(agg.items()):
        print(f"  {v:7d} {k[0]:20s} {k[1]}")
    print(f"Prep kept total: {len(all_kept)} rows written to {kept_path}")


# ---------------- FINISH ----------------

def finish(a):
    if sha_file(a.tokenizer_dir / "tokenizer.json") != FROZEN_8K_SHA:
        raise SystemExit("not the frozen 8192 tokenizer")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))

    dec = S2.Decon(a.ifeval, a.ifeval_dir, a.decontam)
    a.work_dir.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    drops = (a.work_dir / "finish_drops.jsonl").open("w", encoding="utf-8")
    
    # Rule 7: Too long for c96 condense queue
    condense_path = a.work_dir / "s4_condense_queue.jsonl"
    condense_out = condense_path.open("w", encoding="utf-8")

    seen_exact = set()
    seen_first = set()

    # 1. Load S2-IF v2 constraint rows
    cons_rows = []
    if a.s2if_file and a.s2if_file.exists():
        for line in a.s2if_file.open(encoding="utf-8"):
            r = json.loads(line)
            rid = r.get("id", "")
            if rid.startswith(("smolcon:", "tulu_if:")):
                msgs = r["messages"]
                d = sha_text(json.dumps(msgs, sort_keys=True, ensure_ascii=False))
                nf = norm(msgs[0]["content"])
                seen_exact.add(d)
                seen_first.add(nf)
                cons_rows.append(r)
                cnt["s2if_constraint_kept"] += 1
    print(f"Loaded {len(cons_rows)} S2-IF v2 constraint rows.")

    # 2. Load Self-Identity rows (Rule 8) - prioritized so N64 identity takes precedence over generic chatbot identities
    self_rows = []
    if a.self_identity_file and a.self_identity_file.exists():
        for line in a.self_identity_file.open(encoding="utf-8"):
            r = json.loads(line)
            d = sha_text(json.dumps(r["messages"], sort_keys=True, ensure_ascii=False))
            nf = norm(r["messages"][0]["content"])
            seen_exact.add(d)
            seen_first.add(nf)
            self_rows.append(r)
            cnt["self_identity_kept"] += 1
    print(f"Loaded {len(self_rows)} self-identity dialogues (Rule 8).")

    # 3. Load S1 v3 c96 pool
    s1_rows = []
    s1_train = a.s1_dir / "train_clean_sft.jsonl"
    for line in s1_train.open(encoding="utf-8"):
        r = json.loads(line)
        new, ok = [], True
        for m in r["messages"]:
            if m["role"] != "assistant":
                new.append(m); continue
            t, _ = truncate(m["content"], tk, a.max_tokens)
            if t is None:
                ok = False
                # Rule 7: route to condense queue
                tok_len = len(tk.encode(m["content"]).ids)
                condense_out.write(json.dumps({
                    "id": r["id"],
                    "src": "s1v3",
                    "prompt": r["messages"][0]["content"],
                    "full_answer": m["content"],
                    "tokens": tok_len,
                    "messages": r["messages"]
                }, ensure_ascii=False) + "\n")
                cnt["s1v3_routed_to_condense_queue"] += 1
                break
            new.append({"role": "assistant", "content": t})
        if not ok:
            continue
        if dec.v2_hit(new[0]["content"], [t["content"] for t in new]):
            cnt["s1v3_dropped_ifeval_decontam"] += 1
            continue
        if any(S2.S1_CUE.search(t["content"]) for t in new if t["role"] == "user"):
            cnt["s1v3_dropped_length_or_format_cue"] += 1
            continue

        d = sha_text(json.dumps(new, sort_keys=True, ensure_ascii=False))
        nf = norm(new[0]["content"])
        if d in seen_exact or nf in seen_first:
            cnt["s1v3_dropped_duplicate"] += 1
            continue
        seen_exact.add(d)
        seen_first.add(nf)
        r["messages"] = new
        s1_rows.append(r)
        cnt["s1v3_c96_kept"] += 1
    print(f"Loaded and filtered {len(s1_rows)} S1 v3 c96 rows.")

    # 4. Load S4 screened smol-smoltalk rows (train and heldout)
    smol_rows = []
    for split in ("train", "heldout"):
        src = a.screened_dir / f"{split}_clean_sft.jsonl"
        if not src.exists():
            continue
        for line in src.open(encoding="utf-8"):
            r = json.loads(line)
            cnt["smol_screened_in"] += 1
            msgs = r["messages"]
            new, ok = [], True
            for m in msgs:
                if m["role"] != "assistant":
                    new.append(m); continue
                t, _ = truncate(m["content"], tk, a.max_tokens)
                if t is None:
                    ok = False
                    # Rule 7: route to condense queue
                    tok_len = len(tk.encode(m["content"]).ids)
                    condense_out.write(json.dumps({
                        "id": r["id"],
                        "src": (r.get("provenance") or {}).get("subsource") or "smoltalk_s4",
                        "prompt": msgs[0]["content"],
                        "full_answer": m["content"],
                        "tokens": tok_len,
                        "messages": msgs
                    }, ensure_ascii=False) + "\n")
                    cnt["smol_routed_to_condense_queue"] += 1
                    break
                new.append({"role": "assistant", "content": t})

            if not ok:
                drops.write(json.dumps({"id": r["id"], "reason": "routed_to_condense_queue", "user": msgs[0]["content"][:200]}, ensure_ascii=False) + "\n")
                continue

            if any(S2.S1_CUE.search(t["content"]) for t in new if t["role"] == "user"):
                cnt["smol_dropped_length_or_format_cue"] += 1
                drops.write(json.dumps({"id": r["id"], "reason": "length_or_format_cue_in_prompt", "user": msgs[0]["content"][:200]}, ensure_ascii=False) + "\n")
                continue

            if dec.v2_hit(new[0]["content"], [t["content"] for t in new]):
                cnt["smol_dropped_ifeval_post_trunc"] += 1
                drops.write(json.dumps({"id": r["id"], "reason": "ifeval_post_truncation_overlap", "user": msgs[0]["content"][:200]}, ensure_ascii=False) + "\n")
                continue

            d = sha_text(json.dumps(new, sort_keys=True, ensure_ascii=False))
            nf = norm(new[0]["content"])
            if d in seen_exact or nf in seen_first:
                cnt["smol_dropped_duplicate"] += 1
                continue
            seen_exact.add(d)
            seen_first.add(nf)

            r["messages"] = new
            smol_rows.append(r)
            cnt["smol_kept"] += 1

    drops.close()
    condense_out.close()
    print(f"Processed smol-smoltalk: {len(smol_rows)} kept from {cnt['smol_screened_in']} screened rows.")
    print(f"Rule 7 Condense queue written: {cnt['smol_routed_to_condense_queue'] + cnt['s1v3_routed_to_condense_queue']} dialogues to {condense_path}")

    # 5. Merge all sources
    all_rows = cons_rows + self_rows + s1_rows + smol_rows
    # Deterministic hash ordering
    all_rows.sort(key=lambda r: sha_text("s4-order:" + r["id"]))
    print(f"Total merged S4 corpus: {len(all_rows)} dialogues (cons={len(cons_rows)}, self_id={len(self_rows)}, s1={len(s1_rows)}, smol={len(smol_rows)}).")

    train_path = a.work_dir / "train_clean_sft.jsonl"
    with train_path.open("w", encoding="utf-8") as w:
        for r in all_rows:
            w.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    (a.work_dir / "finish_counts.json").write_text(json.dumps(dict(cnt), indent=1, sort_keys=True))

    # 6. Compile into binary format using build_document_disjoint_corpus_v2
    from experiments.t64_quality.build_document_disjoint_corpus_v2 import build
    manifest = {
        "schema": "t64-raw-document-source-list-v2",
        "tokenizer_sha256": FROZEN_8K_SHA,
        "require_source_groups": True,
        "source_files": [
            {
                "path": str(train_path),
                "sha256": sha_file(train_path),
                "family": "dialogue",
                "origin": f"s4: {len(cons_rows)} constraint rows + {len(s1_rows)} S1v3-c{a.max_tokens} + {len(smol_rows)} smoltalk-c{a.max_tokens} + {len(self_rows)} self-id rows"
            }
        ]
    }
    mp_file = a.work_dir / "source_manifest.json"
    mp_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    extra = {
        "english_only_no_code_screen": True,
        "math_exclusion_screen": True,
        "instruction_sft_only": True,
        "refusal_safety_persona_screen": True,
        "locked_eval_and_factual_items_screened": True,
        "ifeval_541_template_aware_decontam": True,
        "truncate_assistant_tokens": a.max_tokens,
        "owner_approval_for_gpu_training": False,
        "raw_source_rights_unreviewed": True,
        "locked_eval_semantic_overlap_verified": False,
        "constraint_rows": len(cons_rows),
        "s1v3_c96_rows": len(s1_rows),
        "smol_smoltalk_c96_rows": len(smol_rows),
        "self_identity_rows": len(self_rows),
        "condense_queue_size": cnt["smol_routed_to_condense_queue"] + cnt["s1v3_routed_to_condense_queue"],
        "total_dialogues": len(all_rows),
        "policy": "t64-s4-relaxed-filters-v1",
        "note": "S4 relaxed candidate: system folded, persona relaxed, refusal salvaged, Latin allowed, math/code refined, self-identity added"
    }

    res = build(mp_file, a.tokenizer_dir, a.out, val_ppm=a.val_ppm, extra_manifest=extra)
    print("\nS4 Compilation result:")
    print(json.dumps({
        "train_tokens": res["token_counts"].get("dialogue:train"),
        "val_tokens": res["token_counts"].get("dialogue:val"),
        "manifest_sha256": sha_file(a.out / "build_manifest.json"),
        "condense_queue_size": cnt["smol_routed_to_condense_queue"] + cnt["s1v3_routed_to_condense_queue"],
        **cnt
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep")
    p.add_argument("--smol-dir", type=Path, required=True)
    p.add_argument("--ifeval", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decontam", choices=["strict", "v2"], default="v2")
    p.add_argument("--ifeval-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015"))
    p.add_argument("--workers", type=int, default=8)

    f = sub.add_parser("finish")
    f.add_argument("--screened-dir", type=Path, required=True)
    f.add_argument("--s1-dir", type=Path, required=True)
    f.add_argument("--s2if-file", type=Path)
    f.add_argument("--self-identity-file", type=Path, default=HERE / "self_identity_200.jsonl")
    f.add_argument("--tokenizer-dir", type=Path, required=True)
    f.add_argument("--work-dir", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--ifeval", type=Path, required=True)
    f.add_argument("--ifeval-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015"))
    f.add_argument("--decontam", choices=["strict", "v2"], default="v2")
    f.add_argument("--max-tokens", type=int, default=96)
    f.add_argument("--val-ppm", type=int, default=50000)

    a = ap.parse_args()
    {"prep": prep, "finish": finish}[a.cmd](a)


if __name__ == "__main__":
    main()
