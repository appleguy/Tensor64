"""CPU-only four-teacher ASCII repair of the frozen Ultra16K tokenizer.

The candidate keeps the original ID for every retained Ultra piece and fills
vacated ordinary-ID slots with reachable ASCII merges drawn from the four
source-pinned teacher merge lists. Teacher-piece occurrence on the 567 design
rows supplies an equal-teacher-weighted priority. The candidate is tokenizer
geometry only: no token IDs are passed to a trained head and no model is run.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import heapq
import json
from pathlib import Path
import time

import run as ref
from tokenizers import Tokenizer

OUT = ref.OUT / "ULTRA_ASCII_REPAIR_V1"
TEACHERS = ("Nemotron", "LFM25", "QwenGroot", "Ling")
UNICODE = ("e\u0301", "\u00e9", "\u6771\u4eac", "\U0001f680",
           "ma\u00f1ana", "A\x00B", "line1\nline2\r\nend")


def read_source():
    if OUT.exists():
        raise FileExistsError(f"Write-once output already exists: {OUT}")
    if ref.sha(ref.CORPUS) != ref.CORPUS_HASH:
        raise ValueError("Frozen 713-row source hash changed")
    if ref.sha(ref.ULTRA) != ref.EXPECTED["Ultra16K"][1]:
        raise ValueError("Frozen Ultra tokenizer hash changed")
    rows = [json.loads(line) for line in ref.CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (len(rows) != 713 or sum(x["diagnostic_split"] == "design" for x in rows) != 567
            or sum(x["diagnostic_split"] == "holdout" for x in rows) != 146):
        raise ValueError("Frozen 567/146 panel shape changed")
    if any(x["source_role"] != "train" or not x["text"].isascii() for x in rows):
        raise ValueError("Source role or strict-ASCII condition changed")
    return rows


def piece_counts(tok, doc, texts):
    counts = Counter()
    for text in texts:
        for piece in ref.encode_exact(tok, doc, text):
            if not all(b < 128 for b in piece):
                raise ValueError("Non-ASCII source piece in strict-ASCII panel")
            counts[piece] += 1
    return counts, sum(counts.values())


def repair_candidate(rows):
    ultra_doc = json.loads(ref.ULTRA.read_text(encoding="utf-8"))
    ultra_vocab = ultra_doc["model"]["vocab"]
    if len(ultra_vocab) != 16384 or ultra_vocab.get(ref.EOS) != 0 or ultra_vocab.get(ref.PAD) != 1:
        raise ValueError("Unexpected frozen Ultra vocabulary/control IDs")
    design = [x["text"] for x in rows if x["diagnostic_split"] == "design"]
    design_piece_counts = {}
    source_docs = {}
    total_tokens = {}
    merge_sources = []
    for teacher in TEACHERS:
        path, digest = ref.EXPECTED[teacher]
        if ref.sha(path) != digest:
            raise ValueError("Source tokenizer hash changed: " + teacher)
        doc = json.loads(path.read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(path))
        counts, total = piece_counts(tok, doc, design)
        design_piece_counts[teacher] = counts
        total_tokens[teacher] = total
        source_docs[teacher] = (doc, tok)
    for teacher in TEACHERS:
        doc, _ = source_docs[teacher]
        for rank, row in enumerate(doc["model"].get("merges", [])):
            left, right = ref.parse_merge(row)
            out = left + right
            raw = ref.piece_bytes(out)
            if raw is None or len(raw) < 2 or any(b >= 128 for b in raw):
                continue
            # Equal teacher weight; normalize for different teacher token rates.
            score = sum(design_piece_counts[t].get(raw, 0) / total_tokens[t] for t in TEACHERS) / len(TEACHERS)
            merge_sources.append((left, right, out, score, teacher, rank, row))

    base = set(ref.BYTE_TO_GLYPH.values())
    if not base.issubset(ultra_vocab):
        raise ValueError("Ultra does not contain the full ByteLevel base")
    selected = set(base)
    chosen, chosen_out = [], set()
    # Build a dependency frontier so each accepted merge is reachable from
    # already selected symbols; source rank breaks equal-score ties.
    dependents = defaultdict(list)
    heap = []
    for item in merge_sources:
        left, right, out, score, teacher, rank, row = item
        dependents[left].append(item)
        dependents[right].append(item)
        if left in selected and right in selected:
            heapq.heappush(heap, (-score, rank, teacher, left, right, out, row))
    while len(chosen) < 16126 and heap:
        neg_score, rank, teacher, left, right, out, row = heapq.heappop(heap)
        if out in selected or left not in selected or right not in selected:
            continue
        chosen.append((left, right, out, -neg_score, teacher, rank, row))
        selected.add(out)
        for item in dependents.get(out, ()):
            a, b, new_out, score, src, src_rank, src_row = item
            if a in selected and b in selected and new_out not in selected:
                heapq.heappush(heap, (-score, src_rank, src, a, b, new_out, src_row))
    if len(chosen) != 16126:
        raise ValueError(f"Teacher union yielded only {len(chosen)} reachable ASCII merges")

    # Keep every selected Ultra token at its original ID. New pieces occupy
    # only slots vacated by omitted Ultra pieces; both directions are recorded.
    old_ordinary = {piece: idx for piece, idx in ultra_vocab.items() if idx >= 2}
    retained = selected & set(old_ordinary)
    new_pieces = selected - retained
    if not base.issubset(retained):
        raise ValueError("At least one byte base would lose its original ID")
    free_ids = sorted(set(old_ordinary.values()) - {old_ordinary[p] for p in retained})
    new_order = [item[2] for item in chosen if item[2] in new_pieces]
    if len(new_order) != len(new_pieces) or len(free_ids) != len(new_pieces):
        raise ValueError("Candidate pieces and available stable-ID slots disagree")
    vocab = {ref.EOS: 0, ref.PAD: 1}
    vocab.update({p: old_ordinary[p] for p in retained})
    vocab.update(dict(zip(new_order, free_ids)))
    if len(vocab) != 16384 or set(vocab.values()) != set(range(16384)):
        raise ValueError("Candidate does not have exactly 16,384 continuous IDs")
    child = copy.deepcopy(ultra_doc)
    child["model"]["vocab"] = vocab
    # Normalize all source variants to the pair-array form used by the pinned
    # Ultra JSON; the four teacher files do not all serialize MergeType alike.
    child["model"]["merges"] = [list(ref.parse_merge(x[6])) for x in chosen]
    ref.validate_child(child, child["model"]["merges"], selected)
    tok = Tokenizer.from_str(json.dumps(child, ensure_ascii=False))
    for text in UNICODE:
        ref.encode_exact(tok, child, text)
    old_to_new = {str(i): (vocab.get(piece) if piece in selected else None)
                  for piece, i in old_ordinary.items()}
    retained_id_reverse = {vocab[p]: old_ordinary[p] for p in retained}
    new_to_old = {str(i): (i if i < 2 else retained_id_reverse.get(i)) for i in range(16384)}
    stats = {
        "schema": "tensor64-ultra-ascii-consensus-repair-v1",
        "parent_ultra_sha256": ref.EXPECTED["Ultra16K"][1],
        "source_sha256": ref.CORPUS_HASH,
        "source_docs": {"design": 567, "diagnostic": 146, "total": 713},
        "source_role": "train; diagnostic is not source-family-disjoint",
        "teachers": {name: {"tokenizer_sha256": ref.EXPECTED[name][1], "design_tokens": total_tokens[name]}
                     for name in TEACHERS},
        "objective": "equal-weight mean of teacher-normalized emitted-piece frequency; design rows only",
        "budget": {"total": 16384, "EOS": 0, "PAD": 1, "byte_bases": 256, "learned": 16126},
        "kept_ultra_piece_count_including_byte_bases": len(retained),
        "repaired_piece_count": len(new_pieces),
        "new_candidate_piece_count": len(new_pieces),
        "stable_original_ids_preserved": len(retained),
        "old_to_candidate_id_map": old_to_new,
        "candidate_to_old_id_map": new_to_old,
        "selected_merge_provenance_counts": dict(Counter(x[4] for x in chosen)),
        "candidate_merge_count": len(chosen),
        "candidate_ascii_only": True,
        "ordered_teacher_prefix_fast_path": False,
        "trained_head_compatible": False,
        "student_head_or_model_touched": False,
    }
    return child, tok, stats, source_docs


def score_candidate(rows, child, candidate_tok, source_docs):
    ultra_doc = json.loads(ref.ULTRA.read_text(encoding="utf-8"))
    ultra_tok = Tokenizer.from_file(str(ref.ULTRA))
    ordinary = ref.ordinary_vocab_bytes(child)
    ultra_ordinary = ref.ordinary_vocab_bytes(ultra_doc)
    result = {}
    for teacher in TEACHERS:
        teacher_doc, teacher_tok = source_docs[teacher]
        records = {k: [] for k in ("candidate", "ultra")}
        for row in rows:
            text = row["text"]
            t = ref.encode_exact(teacher_tok, teacher_doc, text)
            for label, student_tok, student_doc, vocab in (
                    ("candidate", candidate_tok, child, ordinary),
                    ("ultra", ultra_tok, ultra_doc, ultra_ordinary)):
                s = ref.encode_exact(student_tok, student_doc, text)
                common = len(ref.endpoints(s) & ref.endpoints(t))
                ws_ends = {i for i, b in enumerate(text.encode("ascii"), 1) if b in (9, 10, 11, 12, 13, 32)}
                cand_ws = len((ref.endpoints(s) & ref.endpoints(t)) & ws_ends)
                teacher_ws = len(set(ref.endpoints(t)) & ws_ends)
                student_ws = len(set(ref.endpoints(s)) & ws_ends)
                records[label].append({"split": row["diagnostic_split"], "bytes": len(text),
                                       "s": len(s), "t": len(t), "a": common,
                                       "o": sum(p in vocab for p in t),
                                       "ws_a": cand_ws, "ws_s": student_ws, "ws_t": teacher_ws})
        result[teacher] = {}
        for split in ("design", "holdout", "all"):
            c = ref.metric(records["candidate"], split)
            u = ref.metric(records["ultra"], split)
            rows_c = [x for x in records["candidate"] if split == "all" or x["split"] == split]
            rows_u = [x for x in records["ultra"] if split == "all" or x["split"] == split]
            cws_a = sum(x["ws_a"] for x in rows_c)
            uws_a = sum(x["ws_a"] for x in rows_u)
            cws_t = sum(x["ws_t"] for x in rows_c)
            uws_t = sum(x["ws_t"] for x in rows_u)
            c["Ultra_C_s"] = u["student_boundary_coverage"]
            c["C_s_delta_vs_Ultra"] = c["student_boundary_coverage"] - u["student_boundary_coverage"]
            c["Ultra_bytes_per_student_token"] = u["bytes_per_student_token"]
            c["whitespace_teacher_boundary_retention"] = cws_a / cws_t if cws_t else None
            c["Ultra_whitespace_teacher_boundary_retention"] = uws_a / uws_t if uws_t else None
            c["whitespace_student_boundary_coverage"] = cws_a / sum(x["ws_s"] for x in rows_c) if sum(x["ws_s"] for x in rows_c) else None
            if split in ("holdout", "all"):
                c["paired_boot95_C_s_delta_vs_Ultra"] = ref.paired_ci(records["candidate"], records["ultra"], split)
            result[teacher][split] = c
    return result


def main():
    started = time.monotonic()
    rows = read_source()
    child, tok, stats, sources = repair_candidate(rows)
    scores = score_candidate(rows, child, tok, sources)
    OUT.mkdir(parents=True, exist_ok=False)
    candidate_path = OUT / "ULTRA_ASCII_REPAIR_V1.tokenizer.json"
    report_path = OUT / "ULTRA_ASCII_REPAIR_V1.json"
    with candidate_path.open("x", encoding="utf-8") as f:
        json.dump(child, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    disk_tok = Tokenizer.from_file(str(candidate_path))
    if disk_tok.get_vocab_size(with_added_tokens=True) != 16384:
        raise ValueError("Serialized repair candidate vocabulary changed")
    for text in UNICODE:
        ref.encode_exact(disk_tok, child, text)
    summary = {**stats,
               "evidence": "HOST / UNCLEAN / CPU tokenizer geometry; not model scoring or training",
               "gpu_used": False, "teacher_logits_used": False, "trained_head_ids_used": False,
               "candidate_sha256": ref.sha(candidate_path),
               "candidate_comparison": scores,
               "unicode_lossless_fixtures": len(UNICODE),
               "roundtrip_docs": 713,
               "runtime_seconds": time.monotonic() - started,
               "retention": "preserve through 2026-11-30; no automatic promotion"}
    with report_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    print("ULTRA_ASCII_REPAIR_DONE", json.dumps({
        "candidate_sha256": summary["candidate_sha256"],
        "report_sha256": ref.sha(report_path),
        "retained_ultra": stats["kept_ultra_piece_count_including_byte_bases"],
        "repaired": stats["repaired_piece_count"],
        "teacher_results": {t: {s: {k: round(v, 6) for k, v in scores[t][s].items()
                                     if k in ("student_boundary_coverage", "C_s_delta_vs_Ultra",
                                              "bytes_per_student_token", "teacher_boundary_retention",
                                              "teacher_occurrence_exact", "whitespace_teacher_boundary_retention")}
                                   for s in ("design", "holdout", "all")} for t in TEACHERS}}, sort_keys=True))


if __name__ == "__main__":
    main()
