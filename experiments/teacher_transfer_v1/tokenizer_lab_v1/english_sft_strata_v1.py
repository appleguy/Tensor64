#!/usr/bin/env python3
"""Source-pinned English-first TRAIN *candidate* stratifier, off-console.

Selects unchanged source conversations whose ALL assistant outputs are plain
ASCII prose-style. Other examples remain in the immutable original dataset.
This is a source-role/format pilot, NOT rights/semantic/eval clearance,
English-language identification, a new tokenizer or a trained model.

Special/control tokens are NEVER stripped or relabelled. A raw marker appearing
in assistant content receives 'control_review', not silent deletion.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from plain_english_output_audit import violations as advisory_style_flags

CONTROL = re.compile(
    r"(?i)<\|(?:im_start|im_end|start_header_id|end_header_id|eot_id|"
    r"begin_of_text|end_of_text|assistant|user|system|analysis|final|"
    r"think|end_of_turn|pad|bos|eos)[^|]*\|>|</?think>|"
    r"</?im_(?:start|end)>|\[/?INST\]|</?s>"
)
NON_ASCII = {"non_ascii"}
STRUCTURED = {"markdown", "html", "url", "latex", "code_like", "json_object"}
CONTROL_CHANNELS = {"analysis", "commentary", "thinking", "reasoning"}

def classify_dialogue(obj: object) -> tuple[str, set[str]]:
    """Classify output training targets ONLY, not input/user/special role IDs."""
    if not isinstance(obj, dict):
        return "malformed", {"not_object"}
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return "malformed", {"messages_absent"}
    assistant = []
    for msg in msgs:
        if (not isinstance(msg, dict) or
            msg.get("role") not in ("user", "assistant") or
            not isinstance(msg.get("content"), str)):
            return "malformed", {"message_shape"}
        if msg["role"] == "assistant":
            assistant.append(msg)
    if not assistant:
        return "malformed", {"no_assistant"}
    flags = set()
    for msg in assistant:
        text = msg["content"]
        if not text.strip():
            return "malformed", {"empty_answer"}
        flags.update(advisory_style_flags(text))
        if CONTROL.search(text) or str(msg.get("channel", "")).lower() in CONTROL_CHANNELS:
            flags.add("control_marker_or_channel")
    if "control_marker_or_channel" in flags:
        return "control_review", flags
    if flags & STRUCTURED:
        return "optional_structured", flags
    if flags & NON_ASCII:
        return "optional_unicode", flags
    if "control_char" in flags:
        return "optional_control_character", flags
    return "plain_ascii_core_candidate", flags

def sha_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            hasher.update(b)
    return hasher.hexdigest()

def read_manifest(source: Path, manifest: Path) -> tuple[str, str]:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if doc.get("schema") != "t64-raw-document-source-list-v2":
        raise ValueError("Expected original role-bound source manifest v2")
    files = doc.get("source_files")
    if not isinstance(files, list) or len(files) != 1:
        raise ValueError("Pilot requires exactly one isolated TRAIN file")
    row = files[0]
    if (row.get("family") != "dialogue" or
        Path(row.get("path", "")).resolve() != source.resolve()):
        raise ValueError("Declared source path/family mismatch")
    expected_sha = row.get("sha256")
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("Malformed original source SHA")
    return expected_sha, sha_file(manifest)

def evaluate(source: Path, manifest: Path, out_dir: Path,
             windows: int, per_window: int) -> dict:
    if not source.is_file():
        raise FileNotFoundError(source)
    if out_dir.exists():
        raise FileExistsError("Create-only output directory already exists")
    declared_source_sha, manifest_sha = read_manifest(source, manifest)
    size = source.stat().st_size
    if windows < 1 or windows > 32 or per_window < 1 or per_window > 10000:
        raise ValueError("Bounded 1..32 windows, 1..10000 records per window")
    if size < 100_000:
        windows = 1
    out_dir.mkdir(parents=True, mode=0o700)
    accepted = out_dir / "plain_ascii_core_CANDIDATE_ONLY.jsonl"
    counts = Counter()
    flag_counts = Counter()
    per_source = Counter()
    raw_digest = hashlib.sha256()
    accepted_digest = hashlib.sha256()
    positions = []
    total = 0
    with source.open("rb") as inp, accepted.open("xb") as out:
        for w in range(windows):
            start = (size * w) // windows
            end = (size * (w+1)) // windows
            inp.seek(start)
            if start:
                inp.readline()  # Move past possible partial input record.
            read = 0
            while read < per_window and inp.tell() < end:
                raw = inp.readline()
                if not raw:
                    break
                if len(raw) > 1_000_000:
                    raise ValueError("Unexpected overlarge dialogue record")
                read += 1
                total += 1
                raw_digest.update(raw)
                obj = json.loads(raw.decode("utf-8"))
                tier, flags = classify_dialogue(obj)
                counts[tier] += 1
                flag_counts.update(flags)
                if tier == "plain_ascii_core_candidate":
                    out.write(raw)  # Exact original record, no text/control rewrites.
                    accepted_digest.update(raw)
                    per_source[str(obj.get("source", "unknown"))] += 1
            positions.append({"window": w, "start_byte": start,
                              "end_byte": end, "records_read": read})
    if total == 0:
        raise RuntimeError("Pilot sampled zero input records")
    report = {
        "schema": "t64-english-first-sft-strata-v1",
        "scope": "bounded multiwindow private TRAIN-source sample",
        "original_source": str(source),
        "original_source_size_bytes": size,
        "source_sha256_from_manifest_UNVERIFIED_THIS_PASS": declared_source_sha,
        "source_manifest_sha256_verified": manifest_sha,
        "original_full_source_hash_recomputed": False,
        "sampling": "deterministic spaced byte windows, NOT source-family random/semantic independent",
        "window_stats": positions,
        "sample_records": total,
        "sampled_input_raw_sha256": raw_digest.hexdigest(),
        "classification_counts": dict(sorted(counts.items())),
        "surface_flag_counts": dict(sorted(flag_counts.items())),
        "candidate_file": str(accepted),
        "candidate_file_sha256": sha_file(accepted),
        "candidate_bytes_sha256_as_written": accepted_digest.hexdigest(),
        "candidate_bytes": accepted.stat().st_size,
        "accepted_by_source": dict(sorted(per_source.items())),
        "originals_unchanged": True,
        "every_assistant_turn_checked": True,
        "user_input_not_filtered_or_rewritten": True,
        "native_student_special_IDs_untouched": True,
        "thinking_markers_not_stripped": True,
        "markdown_and_other_content_still_representable": True,
        "output_style_is_not_tokenizer_representability": True,
        "plain_ascii_is_not_semantic_English_proof": True,
        "rights_redistribution_and_release_certified": False,
        "source_family_semantic_disjointness_certified": False,
        "external_test_or_lockbox_cleanliness_certified": False,
        "admitted_for_training": False,
        "new_student_weights_trained": False,
        "gpu_used": False,
    }
    with (out_dir / "STRATA_REPORT.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--per-window", type=int, default=512)
    args = p.parse_args()
    report = evaluate(args.source, args.manifest, args.out_dir,
                      args.windows, args.per_window)
    print("ENGLISH_SFT_STRATA_V1_OK", json.dumps({
        "samples": report["sample_records"],
        "tiers": report["classification_counts"],
        "flags": report["surface_flag_counts"],
        "core_sha256": report["candidate_file_sha256"],
        "source_groups": len(report["accepted_by_source"]),
        "sampled_sha256": report["sampled_input_raw_sha256"],
        "training_admitted": report["admitted_for_training"],
    }, sort_keys=True))

if __name__ == "__main__":
    main()
