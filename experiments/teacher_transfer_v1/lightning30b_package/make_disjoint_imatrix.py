#!/usr/bin/env python3
"""Write a private, deterministic imatrix text sample from the pinned pretraining view."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SOURCE_NAMES = {0: "dclm_edu0", 1: "fineweb_dedup0", 2: "cosmopedia0", 3: "wikipedia_en0"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonl_hashes(path: Path) -> set[str]:
    out = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out.add(str(row["sha256"]).lower())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/Volumes/NVM/Tensor64-Data/g2/out/g2_root_a"))
    ap.add_argument("--view", type=Path, default=Path("/Volumes/NVM/Tensor64-Data/g2/out/pod10b_view_train"))
    ap.add_argument("--tokenizer", type=Path, default=Path("experiments/t64_quality/tokenizer.json"))
    ap.add_argument("--stage-a", type=Path, default=Path("/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl"))
    ap.add_argument("--stage-b", type=Path, default=Path("/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB_final/manifest.jsonl"))
    ap.add_argument("--panel", type=Path, default=Path("/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/supervl_base_64doc_panel_proposal.json"))
    ap.add_argument("--tokens", type=int, default=1_048_576, help="number of source-view token IDs to decode")
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--out-text", type=Path, required=True, help="private output path; do not add it to Git")
    ap.add_argument("--out-receipt", type=Path, required=True, help="private provenance receipt path")
    a = ap.parse_args()

    receipt_path = a.view / "train_general.view_receipt.json"
    view_ord_path = a.view / "train_general.view_doc_ordinals.npy"
    meta_path = a.root / "general.doc_spans.metadata.npy"
    start_path = a.root / "general.doc_spans.cumulative_starts.npy"
    sha_path = a.root / "general.doc_spans.sha256.bin"
    data_path = a.root / "general.bin"
    locked_path = a.root / "locked_eval_hits.json"
    view_receipt = json.loads(receipt_path.read_text())
    root_manifest_path = a.root / "build_manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text())
    expected_tok = root_manifest["tokenizer"]["sha256"]
    tok_sha = sha256(a.tokenizer)
    if tok_sha != expected_tok:
        raise SystemExit(f"training-view tokenizer mismatch: {tok_sha} != {expected_tok}")
    if view_receipt.get("split") != "train" or view_receipt.get("persona_marker") != "exclude":
        raise SystemExit("view is not the pinned train/persona-excluded pretraining view")

    excluded_shas = jsonl_hashes(a.stage_a) | jsonl_hashes(a.stage_b)
    panel = json.loads(a.panel.read_text())
    excluded_shas |= {str(d["sha256"]).lower() for d in panel["selected_documents"]}
    locked = json.loads(locked_path.read_text())
    locked_ordinals = np.asarray(locked["doc_ordinals"], dtype=np.int64)
    locked_shas = {str(s).lower() for s in locked.get("doc_sha256", [])}
    excluded_shas |= locked_shas
    eval_sha_raw = np.frombuffer(b"".join(bytes.fromhex(s) for s in sorted(excluded_shas)), dtype="V32")

    meta = np.load(meta_path, mmap_mode="r", allow_pickle=False)
    ordinals = np.load(view_ord_path, mmap_mode="r", allow_pickle=False)
    starts = np.load(start_path, mmap_mode="r", allow_pickle=False)
    if meta.dtype.names is None or not {"source_id", "token_count", "holdout_flag"}.issubset(meta.dtype.names):
        raise SystemExit("unexpected document metadata schema")
    doc_sha = np.memmap(sha_path, dtype=np.uint8, mode="r").reshape(-1, 32).view("V32").reshape(-1)
    if len(doc_sha) != len(meta) or starts.shape[0] != len(meta):
        raise SystemExit("document hashes/cumulative starts do not cover the metadata table")
    selected_meta = meta[ordinals]
    selected_sha = doc_sha[ordinals]
    not_locked = ~np.isin(ordinals, locked_ordinals, assume_unique=False)
    not_eval_doc = ~np.isin(selected_sha, eval_sha_raw, assume_unique=False)
    eligible = (selected_meta["holdout_flag"] == 0) & not_locked & not_eval_doc
    eligible_ord = np.asarray(ordinals[eligible], dtype=np.int64)
    eligible_meta = meta[eligible_ord]
    eligible_tokens: dict[int, int] = {}
    for sid in np.unique(eligible_meta["source_id"]):
        eligible_tokens[int(sid)] = int(eligible_meta[eligible_meta["source_id"] == sid]["token_count"].sum(dtype=np.uint64))
    total_eligible = sum(eligible_tokens.values())
    if a.tokens <= 0 or total_eligible < a.tokens:
        raise SystemExit(f"not enough eligible pretraining tokens: {total_eligible}")
    quotas = {sid: (a.tokens * count) // total_eligible for sid, count in eligible_tokens.items()}
    remainder = a.tokens - sum(quotas.values())
    for sid in sorted(eligible_tokens, key=lambda s: (-(a.tokens * eligible_tokens[s] % total_eligible), s))[:remainder]:
        quotas[sid] += 1

    rng = np.random.default_rng(a.seed)
    chosen: list[tuple[int, int, int]] = []
    for sid, quota in sorted(quotas.items()):
        docs = eligible_ord[eligible_meta["source_id"] == sid]
        order = rng.permutation(len(docs))
        remaining = quota
        for index in order:
            ordinal = int(docs[int(index)])
            length = int(meta[ordinal]["token_count"])
            if length <= 0:
                continue
            take = min(length, remaining)
            chosen.append((ordinal, take, sid))
            remaining -= take
            if remaining == 0:
                break
        if remaining:
            raise SystemExit(f"source {sid} did not supply its requested {quota} token IDs")
    chosen.sort(key=lambda x: x[0])

    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    tokens = np.memmap(data_path, dtype="<u2", mode="r")
    if a.out_text.exists() or a.out_receipt.exists():
        raise SystemExit("refusing to overwrite an existing private imatrix artifact")
    a.out_text.parent.mkdir(parents=True, exist_ok=True)
    a.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    selected_manifest = []
    selected_by_source = {str(sid): 0 for sid in sorted(quotas)}
    docs_by_source = {str(sid): 0 for sid in sorted(quotas)}
    with a.out_text.open("w", encoding="utf-8", newline="\n") as out:
        os.chmod(a.out_text, 0o600)
        for ordinal, take, sid in chosen:
            start = int(starts[ordinal])
            end = start + int(meta[ordinal]["token_count"])
            if end - start != int(meta[ordinal]["token_count"]):
                raise SystemExit(f"document token count mismatch at ordinal {ordinal}")
            text = tokenizer.decode(tokens[start:start + take].tolist(), skip_special_tokens=True)
            if not text.strip():
                raise SystemExit(f"empty decoded selection at document ordinal {ordinal}")
            out.write(text)
            out.write("\n\n")
            digest = bytes(doc_sha[ordinal]).hex()
            if digest in excluded_shas:
                raise SystemExit(f"selected evaluation/locked document {ordinal}")
            selected_manifest.append({"ordinal": ordinal, "source_id": sid, "token_ids": take, "doc_sha256": digest})
            selected_by_source[str(sid)] += take
            docs_by_source[str(sid)] += 1
    text_sha = sha256(a.out_text)
    result = {
        "schema": "t64-lightning-imatrix-training-text-v1",
        "status": "private-generated",
        "output_text_path": str(a.out_text),
        "output_text_sha256": text_sha,
        "output_text_bytes": a.out_text.stat().st_size,
        "source_view_receipt_sha256": sha256(receipt_path),
        "root_build_manifest_sha256": sha256(root_manifest_path),
        "root_manifest_sha256": view_receipt["root_manifest_sha256"],
        "view_spec_sha256": view_receipt["spec_sha256"],
        "student_tokenizer_sha256": tok_sha,
        "selection_seed": a.seed,
        "selected_student_token_ids": sum(selected_by_source.values()),
        "selected_tokens_by_source_id": selected_by_source,
        "selected_documents_by_source_id": docs_by_source,
        "eligible_tokens_by_source_id": {str(k): v for k, v in sorted(eligible_tokens.items())},
        "source_names": {str(k): SOURCE_NAMES.get(k, "unknown") for k in sorted(eligible_tokens)},
        "eval_document_sha_count": len(excluded_shas),
        "locked_eval_ordinal_count": int(len(locked_ordinals)),
        "stage_a_manifest_sha256": sha256(a.stage_a),
        "stage_b_manifest_sha256": sha256(a.stage_b),
        "panel_proposal_sha256": sha256(a.panel),
        "selected_document_receipt": selected_manifest,
        "notes": "Private training text only. Source membership and token IDs are pinned; GGUF imatrix tooling retokenizes decoded text with the teacher tokenizer.",
    }
    a.out_receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(a.out_receipt, 0o600)
    print(json.dumps({k: v for k, v in result.items() if k != "selected_document_receipt"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
