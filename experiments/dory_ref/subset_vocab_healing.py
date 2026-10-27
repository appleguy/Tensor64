"""Subset-vocabulary teacher healing primitives and streaming cache/training code.

The training cache stores T0 final hidden states, student-token labels, aligned
row masks, and full-softmax P1 targets only after they have been projected to
the student vocabulary. Unaligned rows have no P1 target and are trained with
text CE. All arrays are sharded so the writer and head trainer keep bounded
working sets.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from tt_common import token_bytes
except ModuleNotFoundError:  # direct package/script use from the repository root
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_transfer_v1"))
    from tt_common import token_bytes


class AlignmentError(ValueError):
    """Tokenizers did not encode the same byte string or a row could not be aligned."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_new(path: str | Path, value: Mapping | list) -> Path:
    """Write a small JSON artifact without ever replacing an existing file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return target


def _torch_save_new(value, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        torch.save(value, stream)
    return target


def _manifest_rows(value) -> tuple[list[str], dict[str, str]]:
    """Read the common JSON/JSONL document-id manifest shapes."""
    hashes: dict[str, str] = {}
    if isinstance(value, dict):
        raw_hashes = value.get("doc_hashes", {})
        if isinstance(raw_hashes, dict):
            hashes.update({str(k): str(v).lower() for k, v in raw_hashes.items()})
        if isinstance(value.get("doc_ids"), list):
            value = value["doc_ids"]
        elif isinstance(value.get("ids"), list):
            value = value["ids"]
        elif isinstance(value.get("items"), list):
            value = value["items"]
        elif isinstance(value.get("selected_document_receipt"), dict):
            value = value["selected_document_receipt"].get("items", [])
        elif "doc_id" in value:
            value = [value]
        else:
            raise ValueError("document manifest object must contain doc_ids, ids, items, or doc_id")
    if not isinstance(value, list):
        raise ValueError("document manifest must be a list or supported object")
    ids: list[str] = []
    for row in value:
        if isinstance(row, dict):
            if "doc_id" not in row:
                raise ValueError("document manifest row has no doc_id")
            doc_id = str(row["doc_id"])
            content_hash = row.get("text_sha256", row.get("doc_sha256", row.get("sha256")))
            if content_hash is not None:
                hashes[doc_id] = str(content_hash).lower()
        else:
            doc_id = str(row)
        ids.append(doc_id)
    return ids, hashes


def load_doc_id_manifest(path: str | Path) -> tuple[list[str], dict[str, str]]:
    source = Path(path)
    raw = source.read_text(encoding="utf-8")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        value = rows
    return _manifest_rows(value)


def build_cache_provenance(
    docs_jsonl: str | Path,
    selected_doc_ids: str | Path,
    official_eval_ids: str | Path,
    split_label: str,
    *,
    source_receipts: Iterable[str | Path] = (),
    extra_source_files: Mapping[str, str | Path] | None = None,
) -> dict:
    """Hash selected source documents and enforce train/evaluation split rules."""
    if split_label not in ("train", "eval"):
        raise ValueError("split_label must be 'train' or 'eval'")
    selected_ids, listed_hashes = load_doc_id_manifest(selected_doc_ids)
    official_ids, official_hashes = load_doc_id_manifest(official_eval_ids)
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selected document manifest contains duplicate ids")
    if len(official_ids) != len(set(official_ids)):
        raise ValueError("official evaluation manifest contains duplicate ids")
    selected_set, official_set = set(selected_ids), set(official_ids)
    if split_label == "train":
        overlap = selected_set & official_set
        if overlap:
            raise ValueError("official evaluation document ids cannot be used for training: "
                             + ", ".join(sorted(overlap)[:8]))
    elif not selected_set <= official_set:
        missing = selected_set - official_set
        raise ValueError("evaluation cache contains ids outside the official evaluation manifest: "
                         + ", ".join(sorted(missing)[:8]))

    wanted = selected_set
    source_doc_hashes: dict[str, str] = {}
    with open(docs_jsonl, "r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row["doc_id"])
            if doc_id not in wanted:
                continue
            if doc_id in source_doc_hashes:
                raise ValueError(f"selected document id occurs more than once in source: {doc_id}")
            source_doc_hashes[doc_id] = hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()
    missing_source = selected_set - set(source_doc_hashes)
    if missing_source:
        raise ValueError(f"{len(missing_source)} selected ids are absent from the document source")
    for doc_id, expected_hash in listed_hashes.items():
        if doc_id in source_doc_hashes and source_doc_hashes[doc_id] != expected_hash:
            raise ValueError(f"selected source text hash differs from its manifest for {doc_id}")
    official_hash_values = set(official_hashes.values())
    if split_label == "train":
        hash_overlap = set(source_doc_hashes.values()) & official_hash_values
        if hash_overlap:
            raise ValueError("official evaluation document content hashes cannot be used for training")
    else:
        for doc_id, expected_hash in official_hashes.items():
            if doc_id in source_doc_hashes and source_doc_hashes[doc_id] != expected_hash:
                raise ValueError(f"evaluation source text hash differs from its official manifest for {doc_id}")

    file_hashes = {
        "docs_jsonl": sha256_file(docs_jsonl),
        "selected_doc_ids": sha256_file(selected_doc_ids),
        "official_eval_ids": sha256_file(official_eval_ids),
    }
    file_names = {
        "docs_jsonl": Path(docs_jsonl).name,
        "selected_doc_ids": Path(selected_doc_ids).name,
        "official_eval_ids": Path(official_eval_ids).name,
    }
    for index, path in enumerate(source_receipts):
        role = f"source_receipt_{index:03d}"
        file_hashes[role] = sha256_file(path)
        file_names[role] = Path(path).name
    for name, path in (extra_source_files or {}).items():
        if name in file_hashes:
            raise ValueError(f"duplicate source-file provenance role: {name}")
        file_hashes[str(name)] = sha256_file(path)
        file_names[str(name)] = Path(path).name
    return {
        "split_label": split_label,
        "source_doc_ids": sorted(selected_set),
        "source_doc_hashes": {doc_id: source_doc_hashes[doc_id] for doc_id in sorted(source_doc_hashes)},
        "source_file_hashes": file_hashes,
        "source_file_names": file_names,
        "official_eval_doc_ids": sorted(official_set),
        "official_eval_doc_hashes": {doc_id: official_hashes[doc_id] for doc_id in sorted(official_hashes)},
    }


def validate_cache_provenance(provenance: Mapping) -> dict:
    result = dict(provenance)
    split_label = result.get("split_label")
    ids = result.get("source_doc_ids")
    hashes = result.get("source_doc_hashes")
    files = result.get("source_file_hashes")
    file_names = result.get("source_file_names")
    official_ids = result.get("official_eval_doc_ids")
    official_hashes = result.get("official_eval_doc_hashes", {})
    if split_label not in ("train", "eval"):
        raise ValueError("cache provenance requires split_label='train' or 'eval'")
    if not isinstance(ids, list) or not ids or len(ids) != len(set(map(str, ids))):
        raise ValueError("cache provenance requires a nonempty unique source_doc_ids list")
    if not isinstance(hashes, dict) or set(map(str, hashes)) != set(map(str, ids)):
        raise ValueError("cache provenance source_doc_hashes must cover source_doc_ids exactly")
    if not isinstance(files, dict) or not files:
        raise ValueError("cache provenance requires source_file_hashes")
    required_file_roles = {"docs_jsonl", "selected_doc_ids", "official_eval_ids"}
    if not required_file_roles <= {str(key) for key in files}:
        raise ValueError("cache provenance must hash docs_jsonl, selected_doc_ids, and official_eval_ids")
    if not isinstance(file_names, dict) or {str(k) for k in file_names} != {str(k) for k in files}:
        raise ValueError("cache provenance source_file_names must identify every source-file hash role")
    if not isinstance(official_ids, list) or len(official_ids) != len(set(map(str, official_ids))):
        raise ValueError("cache provenance requires a unique official_eval_doc_ids list")
    if not isinstance(official_hashes, dict):
        raise ValueError("official_eval_doc_hashes must be a mapping")
    id_set = set(map(str, ids))
    official_set = set(map(str, official_ids))
    normalized_hashes = {str(k): str(v).lower() for k, v in hashes.items()}
    normalized_official_hashes = {str(k): str(v).lower() for k, v in official_hashes.items()}
    if not set(normalized_official_hashes) <= official_set:
        raise ValueError("official evaluation hashes refer to ids outside the official id manifest")
    if split_label == "train":
        if id_set & official_set:
            raise ValueError("official evaluation document ids cannot be used for training")
        if set(normalized_hashes.values()) & set(normalized_official_hashes.values()):
            raise ValueError("official evaluation document hashes cannot be used for training")
    elif not id_set <= official_set:
        raise ValueError("evaluation cache ids must be a subset of official evaluation ids")
    result["source_doc_ids"] = sorted(id_set)
    result["source_doc_hashes"] = {doc_id: normalized_hashes[doc_id] for doc_id in sorted(id_set)}
    result["source_file_hashes"] = {str(k): str(v).lower() for k, v in files.items()}
    result["source_file_names"] = {str(k): str(v) for k, v in file_names.items()}
    result["official_eval_doc_ids"] = sorted(official_set)
    result["official_eval_doc_hashes"] = normalized_official_hashes
    return result


def cache_provenance(cache_dir: str | Path) -> dict:
    summary_path = Path(cache_dir) / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"cache summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = validate_cache_provenance(summary)
    if sorted(map(str, summary.get("doc_ids", []))) != provenance["source_doc_ids"]:
        raise ValueError(f"cache document ids differ from source provenance in {summary_path}")
    return provenance


def checkpoint_provenance(state: Mapping) -> dict:
    provenance = state.get("data_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("checkpoint has no split/hash provenance; refusing to use it")
    return validate_cache_provenance(provenance)


def assert_checkpoint_matches_cache(state: Mapping, cache_dir: str | Path) -> dict:
    current = cache_provenance(cache_dir)
    saved = checkpoint_provenance(state)
    fields = ("split_label", "source_doc_ids", "source_doc_hashes", "source_file_hashes", "source_file_names",
              "official_eval_doc_ids", "official_eval_doc_hashes")
    if any(saved.get(field) != current.get(field) for field in fields):
        raise ValueError("checkpoint source document ids/hashes or source files differ from the current cache")
    if (state.get("source_doc_ids") != current["source_doc_ids"]
            or state.get("source_doc_hashes") != current["source_doc_hashes"]
            or state.get("source_file_hashes") != current["source_file_hashes"]
            or state.get("source_file_names") != current["source_file_names"]
            or state.get("split_label") != current["split_label"]):
        raise ValueError("checkpoint top-level source document ids/hashes differ from the current cache")
    return current


def assert_checkpoint_eval_disjoint(state: Mapping, eval_cache: str | Path) -> dict:
    train = checkpoint_provenance(state)
    evaluate = cache_provenance(eval_cache)
    if train["split_label"] != "train" or evaluate["split_label"] != "eval":
        raise ValueError("evaluation requires a train-provenance checkpoint and an eval-provenance cache")
    if not set(evaluate["source_doc_ids"]) <= set(train["official_eval_doc_ids"]):
        raise ValueError("evaluation cache is outside the official evaluation-id manifest pinned by training")
    train_ids, eval_ids = set(train["source_doc_ids"]), set(evaluate["source_doc_ids"])
    if train_ids & eval_ids:
        raise ValueError("evaluation document ids overlap training provenance")
    train_hashes = set(train["source_doc_hashes"].values())
    eval_hashes = set(evaluate["source_doc_hashes"].values())
    if train_hashes & eval_hashes:
        raise ValueError("evaluation document content hashes overlap training provenance")
    train_eval_hashes = set(train["official_eval_doc_hashes"].values())
    if train_eval_hashes and eval_hashes - train_eval_hashes:
        raise ValueError("evaluation cache content hashes differ from the official evaluation manifest")
    train_eval_manifest_hash = train["source_file_hashes"].get("official_eval_ids")
    eval_manifest_hash = evaluate["source_file_hashes"].get("official_eval_ids")
    if not train_eval_manifest_hash or train_eval_manifest_hash != eval_manifest_hash:
        raise ValueError("training and evaluation caches do not pin the same official evaluation manifest")
    return evaluate


def assert_healed_targets_match(
    cache_dir: str | Path,
    t1_checkpoint: str | Path,
    healed_target_dir: str | Path,
) -> dict:
    target_root = Path(healed_target_dir)
    summary_path = target_root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"healed-target summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    current = cache_provenance(cache_dir)
    target_provenance = validate_cache_provenance(summary)
    fields = ("split_label", "source_doc_ids", "source_doc_hashes", "source_file_hashes", "source_file_names",
              "official_eval_doc_ids", "official_eval_doc_hashes")
    if any(target_provenance.get(field) != current.get(field) for field in fields):
        raise ValueError("healed-target provenance differs from the current training cache")
    if summary.get("source_checkpoint_sha256") != sha256_file(t1_checkpoint):
        raise ValueError("healed targets were generated from a different T1 checkpoint")
    expected_shards = {path.name for path in list_shards(cache_dir)}
    actual_shards = {path.name for path in target_root.glob("shard_*.pt")}
    if actual_shards != expected_shards:
        raise ValueError("healed-target shard inventory differs from the training cache")
    return summary


def prepare_checkpoint_dir(path: str | Path, resume: bool) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    entries = list(root.iterdir())
    checkpoints = [entry for entry in entries if entry.name.startswith("checkpoint_") and entry.suffix == ".pt"]
    unexpected = [entry for entry in entries if entry not in checkpoints]
    if unexpected:
        raise FileExistsError(f"checkpoint output contains existing non-checkpoint artifacts: {root}")
    if not resume and entries:
        raise FileExistsError(f"checkpoint output already exists; choose a fresh directory or resume: {root}")
    if resume and not checkpoints:
        raise FileNotFoundError(f"resume requested but no checkpoint exists in {root}")
    return root


@dataclass(frozen=True)
class WindowAlignment:
    student_ids: np.ndarray
    teacher_ids: np.ndarray
    student_context_byte_ends: np.ndarray
    teacher_row_indices: np.ndarray
    aligned: np.ndarray
    student_token_byte_lengths: np.ndarray
    total_bytes: int


def _piece_bytes(tok, token_id: int) -> bytes:
    token = tok.id_to_token(int(token_id))
    if token is None:
        raise AlignmentError(f"tokenizer has no token for id {token_id}")
    raw = token_bytes(token)
    # Added tokens are not in the byte-level BPE alphabet. If a literal special
    # string occurs in the source text, its source bytes are still unambiguous.
    return raw if raw is not None else token.encode("utf-8")


def encode_ids_and_lengths(tok, text: str) -> tuple[np.ndarray, np.ndarray]:
    enc = tok.encode(text, add_special_tokens=False)
    ids = np.asarray(enc.ids, dtype=np.int64)
    lengths = np.asarray([len(_piece_bytes(tok, i)) for i in ids], dtype=np.int64)
    if int(lengths.sum()) != len(text.encode("utf-8")):
        raise AlignmentError("token bytes do not reconstruct the input window")
    return ids, lengths


def align_window(text: str, student_tok, teacher_tok) -> WindowAlignment:
    """Align each student next-token row to a native teacher logit row.

    A target row is aligned when the byte offset before its target token is a
    teacher token boundary. The row offsets are 0 and the ends of all student
    tokens except the last. Counting token ends instead gives the same
    aligned/unaligned row count because both window endpoints are boundaries.
    """
    student_ids, student_lens = encode_ids_and_lengths(student_tok, text)
    teacher_ids, teacher_lens = encode_ids_and_lengths(teacher_tok, text)
    if len(student_ids) == 0 or len(teacher_ids) == 0:
        raise AlignmentError("empty token sequence")

    teacher_ends = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(teacher_lens, dtype=np.int64))
    )
    if int(teacher_ends[-1]) != len(text.encode("utf-8")):
        raise AlignmentError("teacher byte total differs from the window")
    teacher_row_at_end = {int(byte_end): row for row, byte_end in enumerate(teacher_ends)}

    student_ends = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(student_lens, dtype=np.int64))
    )
    context_ends = student_ends[:-1].copy()
    teacher_rows = np.asarray(
        [teacher_row_at_end.get(int(offset), -1) for offset in context_ends],
        dtype=np.int64,
    )
    aligned = teacher_rows >= 0
    if len(context_ends) != len(student_ids):
        raise AlignmentError("student row count mismatch")
    return WindowAlignment(
        student_ids=student_ids,
        teacher_ids=teacher_ids,
        student_context_byte_ends=context_ends,
        teacher_row_indices=teacher_rows,
        aligned=aligned,
        student_token_byte_lengths=student_lens,
        total_bytes=len(text.encode("utf-8")),
    )


def build_student_to_teacher_map(
    student_tok,
    teacher_tok,
    special_pairs: Mapping[int, int] | None = None,
) -> np.ndarray:
    """Return student id -> exact teacher embedding id; -1 marks unused specials.

    Regular student tokens must be exact teacher tokens. Explicit special pairs
    are written student_id -> teacher_id, for example student EOS 0 -> teacher
    EOS 2. A pad row without an exact counterpart stays unmapped and is zeroed.
    """
    pairs = dict(special_pairs or {})
    size = student_tok.get_vocab_size(with_added_tokens=True)
    teacher_vocab = teacher_tok.get_vocab(with_added_tokens=True)
    student_added = student_tok.get_added_tokens_decoder()
    teacher_added = teacher_tok.get_added_tokens_decoder()
    result = np.full(size, -1, dtype=np.int64)
    for sid, tid in pairs.items():
        if sid not in student_added or tid not in teacher_added:
            raise ValueError(f"special pair {sid}->{tid} must name added tokens on both sides")
        result[sid] = tid
    for sid in range(size):
        if result[sid] >= 0 or sid in student_added:
            continue
        token = student_tok.id_to_token(sid)
        if token is None or token_bytes(token) is None:
            continue
        tid = teacher_vocab.get(token)
        if tid is None or tid in teacher_added:
            raise ValueError(f"student regular token {sid} is not an exact teacher token: {token!r}")
        result[sid] = int(tid)
    return result


def build_p1_projection(
    teacher_tok,
    student_tok,
    logits_dim: int | None = None,
    special_pairs: Mapping[int, int] | None = None,
) -> np.ndarray:
    """Return teacher id -> first student piece id, or -1 for excluded mass.

    Softmax is applied to the full teacher logits before this map is used.
    P1 targets are the pushforward of mapped teacher probability, normalized
    conditional on the mapped event; excluded probability mass is recorded.
    """
    tsize = teacher_tok.get_vocab_size(with_added_tokens=True)
    ssize = student_tok.get_vocab_size(with_added_tokens=True)
    width = int(logits_dim if logits_dim is not None else tsize)
    if width < tsize:
        raise ValueError(f"logits width {width} is smaller than tokenizer size {tsize}")
    pairs = dict(special_pairs or {})
    t_added = teacher_tok.get_added_tokens_decoder()
    s_added = student_tok.get_added_tokens_decoder()
    s_added_by_content = {v.content: int(k) for k, v in s_added.items()}
    s_vocab = student_tok.get_vocab(with_added_tokens=True)
    projection = np.full(width, -1, dtype=np.int64)
    for tid in range(tsize):
        if tid in t_added:
            if tid in pairs:
                sid = int(pairs[tid])
            else:
                sid = s_added_by_content.get(t_added[tid].content, -1)
            if sid >= 0:
                if sid >= ssize:
                    raise ValueError(f"invalid projected student id {sid}")
                projection[tid] = sid
            continue
        token = teacher_tok.id_to_token(tid)
        if token is None or token_bytes(token) is None:
            continue
        if token in s_vocab:
            sid = int(s_vocab[token])
        else:
            pieces = student_tok.model.tokenize(token)
            if not pieces:
                continue
            sid = int(pieces[0].id)
        if not 0 <= sid < ssize:
            raise ValueError(f"invalid projected student id {sid} for teacher id {tid}")
        projection[tid] = sid
    return projection


def project_full_softmax(
    logits: torch.Tensor,
    projection: np.ndarray | torch.Tensor,
    student_vocab: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-softmax P1 distribution and mapped mass, before any top-k truncation."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape [rows, teacher_vocab]")
    proj = torch.as_tensor(projection, dtype=torch.long, device=logits.device)
    if proj.numel() != logits.shape[-1]:
        raise ValueError("projection width differs from teacher logits")
    keep = (proj >= 0) & (proj < student_vocab)
    if not torch.any(keep):
        raise ValueError("projection has no mapped teacher rows")
    probs = torch.softmax(logits.float(), dim=-1)
    targets = torch.zeros((logits.shape[0], student_vocab), dtype=torch.float32, device=logits.device)
    targets.scatter_add_(1, proj[keep].expand(logits.shape[0], -1), probs[:, keep])
    mass = targets.sum(dim=-1)
    if torch.any(~torch.isfinite(mass)) or torch.any(mass <= 0):
        raise ValueError("teacher row has zero or non-finite mapped mass")
    return targets / mass[:, None], mass


def gather_rows(table: torch.Tensor, student_to_teacher: np.ndarray) -> torch.Tensor:
    """Copy table rows in student-id order; unmapped special rows are zero."""
    mapping = torch.as_tensor(student_to_teacher, dtype=torch.long, device=table.device)
    out = torch.zeros((len(mapping), *table.shape[1:]), dtype=table.dtype, device=table.device)
    valid = mapping >= 0
    out[valid] = table.index_select(0, mapping[valid])
    return out


def row_nll_summary(
    logits: torch.Tensor,
    targets: torch.Tensor,
    aligned: torch.Tensor | np.ndarray,
    total_bytes: int,
) -> dict:
    """Split student NLL into aligned and unaligned row contributions."""
    if logits.ndim != 2 or targets.ndim != 1 or len(logits) != len(targets):
        raise ValueError("expected logits [rows,vocab] and target ids [rows]")
    mask = torch.as_tensor(aligned, dtype=torch.bool, device=logits.device)
    if len(mask) != len(targets) or total_bytes <= 0:
        raise ValueError("alignment mask or byte denominator is invalid")
    nll = F.cross_entropy(logits.float(), targets.to(logits.device).long(), reduction="none")
    a = nll[mask]
    u = nll[~mask]
    log2 = math.log(2.0)
    return {
        "rows": int(len(nll)),
        "aligned_rows": int(mask.sum()),
        "unaligned_rows": int((~mask).sum()),
        "aligned_fraction": float(mask.float().mean()) if len(mask) else None,
        "total_bytes": int(total_bytes),
        "nll_nats": float(nll.sum().item()),
        "bits_per_byte": float(nll.sum().item() / log2 / total_bytes),
        "aligned_nll_nats": float(a.sum().item()),
        "unaligned_nll_nats": float(u.sum().item()),
        "aligned_bpb_contribution": float(a.sum().item() / log2 / total_bytes),
        "unaligned_bpb_contribution": float(u.sum().item() / log2 / total_bytes),
        "aligned_bits_per_row": float(a.mean().item() / log2) if len(a) else None,
        "unaligned_bits_per_row": float(u.mean().item() / log2) if len(u) else None,
    }


def utf8_byte_windows(text: str, max_bytes: int = 1024) -> list[str]:
    """Split on Unicode code points so every window is valid UTF-8."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    out: list[str] = []
    current: list[str] = []
    used = 0
    for ch in text:
        n = len(ch.encode("utf-8"))
        if used + n > max_bytes and current:
            out.append("".join(current))
            current, used = [], 0
        current.append(ch)
        used += n
    if current:
        out.append("".join(current))
    return out


def panel_windows(
    docs_jsonl: str | Path,
    panel_ids_json: str | Path,
    window_bytes: int = 1024,
) -> Iterator[tuple[str, int, str]]:
    """Yield (doc_id, window_index, text); source text is never copied to shards."""
    docs: dict[str, str] = {}
    with open(docs_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                docs[str(item["doc_id"])] = str(item["text"])
    ids, _ = load_doc_id_manifest(panel_ids_json)
    missing = [doc_id for doc_id in ids if doc_id not in docs]
    if missing:
        raise ValueError(f"{len(missing)} panel ids are absent from the document source")
    for doc_id in ids:
        for window_index, text in enumerate(utf8_byte_windows(docs[doc_id], window_bytes)):
            if text:
                yield doc_id, window_index, text


def cache_document_ids(cache_dir: str | Path) -> set[str]:
    summary_path = Path(cache_dir) / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"cache summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    doc_ids = summary.get("doc_ids")
    if not isinstance(doc_ids, list) or not doc_ids:
        raise ValueError(f"cache summary has no document id inventory: {summary_path}")
    return {str(doc_id) for doc_id in doc_ids}


class TeacherAdapter(Protocol):
    device: torch.device

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    def hidden_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor: ...

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...

    def input_weight(self) -> torch.Tensor: ...

    def output_weight(self) -> torch.Tensor: ...

    def output_scale(self) -> torch.Tensor | None: ...

    def output_bias(self) -> torch.Tensor | None: ...


class DoryAdapter:
    """Adapter for experiments/dory_ref/dory_ref.py without constructing a second model."""

    def __init__(self, model, loops: int | None = None):
        self.model = model
        self.device = torch.device(model.dev)
        self.loops = loops

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(len(input_ids), dtype=torch.long, device=self.device)
        hidden, _ = self.model.forward(input_ids, positions, loops=self.loops)
        return hidden

    def hidden_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Run the frozen Dory stack while preserving gradients to input embeddings."""
        model = self.model
        embeddings = embeddings.to(device=self.device, dtype=model.emb.dtype)
        positions = torch.arange(len(embeddings), dtype=torch.long, device=self.device)
        h = embeddings

        def justnorm(value: torch.Tensor) -> torch.Tensor:
            value32 = value.float()
            return (value32 * torch.rsqrt(value32.pow(2).sum(-1, keepdim=True) + 1e-6)).to(value.dtype)

        def run(i: int, value: torch.Tensor) -> torch.Tensor:
            return model.layer(i, value, positions, None)[0]

        for i in range(model.n_in):
            h = run(i, h)
        inp = h
        state = inp
        for _ in range(self.loops or model.loops):
            h = justnorm(state + inp)
            for i in range(model.n_in, model.n_in + model.n_rec):
                h = run(i, h)
            state = justnorm(h)
        h = state
        for i in range(model.n_in + model.n_rec, model.nl):
            h = run(i, h)
        return h

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.logits(hidden_states)

    def input_weight(self) -> torch.Tensor:
        return self.model.emb

    def output_weight(self) -> torch.Tensor:
        return self.model.head

    def output_scale(self) -> torch.Tensor | None:
        return self.model.logit_scale

    def output_bias(self) -> torch.Tensor | None:
        return None


class HFBackboneAdapter:
    """Adapter for an already-loaded HF causal LM; uses its post-norm base output."""

    def __init__(self, model, device: str | torch.device, gradient_checkpointing: bool = False):
        self.model = model
        self.device = torch.device(device)
        if gradient_checkpointing:
            if not hasattr(self.model, "gradient_checkpointing_enable"):
                raise TypeError("model does not expose gradient_checkpointing_enable()")
            self.model.gradient_checkpointing_enable()
            self.model.train()
        else:
            self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def hidden_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        input_weight = self.model.get_input_embeddings().weight
        embeddings = embeddings.to(device=self.device, dtype=input_weight.dtype)
        out = self.model.model(
            inputs_embeds=embeddings[None, :, :],
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state[0]

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model.model(
            input_ids=input_ids[None, :].to(self.device),
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state[0]

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.model.get_output_embeddings()(hidden_states)
        scale = self.output_scale()
        return logits * scale.to(device=logits.device, dtype=logits.dtype) if scale is not None else logits

    def input_weight(self) -> torch.Tensor:
        return self.model.get_input_embeddings().weight

    def output_weight(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight

    def output_scale(self) -> torch.Tensor | None:
        scale = getattr(self.model, "logit_scale", None)
        return scale if isinstance(scale, torch.Tensor) else None

    def output_bias(self) -> torch.Tensor | None:
        bias = getattr(self.model.get_output_embeddings(), "bias", None)
        return bias if isinstance(bias, torch.Tensor) else None


class StreamingShardWriter:
    """Bounded-memory writer; each atomic PT shard contains a small record list."""

    def __init__(self, root: str | Path, max_rows: int = 2048, metadata: Mapping | None = None):
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "manifest.jsonl").exists() or (self.root / "metadata.json").exists():
            raise FileExistsError(f"cache manifest or metadata already exists: {self.root}")
        if list(self.root.glob("shard_*.pt")):
            raise FileExistsError(f"cache already contains shards: {self.root}")
        self.max_rows = max_rows
        self.buffer: list[dict] = []
        self.buffer_rows = 0
        self.shard_index = 0
        self.manifest = (self.root / "manifest.jsonl").open("x", encoding="utf-8")
        if metadata is not None:
            write_json_new(self.root / "metadata.json", dict(metadata))

    def add(self, record: dict) -> None:
        n = int(record["student_ids"].numel())
        if (n <= 0 or record["hidden"].shape[0] != n
                or record["aligned"].numel() != n
                or record["p1_targets"].shape[0] != int(record["aligned"].sum())):
            raise ValueError("cache record tensors have inconsistent row counts")
        self.buffer.append(record)
        self.buffer_rows += n
        if self.buffer_rows >= self.max_rows:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        name = f"shard_{self.shard_index:06d}.pt"
        path = self.root / name
        _torch_save_new({"schema": "t64-t0-state-shard-v1", "records": self.buffer}, path)
        rows = sum(int(r["student_ids"].numel()) for r in self.buffer)
        aligned = sum(int(r["aligned"].sum()) for r in self.buffer)
        meta = {
            "shard": name,
            "records": len(self.buffer),
            "rows": rows,
            "aligned_rows": aligned,
            "unaligned_rows": rows - aligned,
        }
        self.manifest.write(json.dumps(meta, sort_keys=True) + "\n")
        self.manifest.flush()
        self.buffer.clear()
        self.buffer_rows = 0
        self.shard_index += 1

    def close(self) -> None:
        self.flush()
        self.manifest.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _adapter_initial_tables(
    adapter: TeacherAdapter,
    student_to_teacher: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    in_w = adapter.input_weight().detach()
    out_w = adapter.output_weight().detach()
    if out_w.ndim != 2:
        raise ValueError("output head must be a matrix")
    embed = gather_rows(in_w, student_to_teacher)
    head = gather_rows(out_w, student_to_teacher)
    scale = adapter.output_scale()
    if scale is None:
        scale_rows = torch.ones(head.shape[0], dtype=torch.float32, device=head.device)
    elif scale.numel() == 1:
        scale_rows = scale.detach().float().reshape(1).expand(head.shape[0]).clone()
    else:
        scale_rows = gather_rows(scale.detach().reshape(-1, 1), student_to_teacher).reshape(-1)
    output_bias = getattr(adapter, "output_bias", lambda: None)()
    bias_rows = gather_rows(output_bias.detach().reshape(-1, 1), student_to_teacher).reshape(-1) if output_bias is not None else None
    return embed, head, scale_rows, bias_rows


def write_t0_state_cache(
    adapter: TeacherAdapter,
    teacher_tok,
    student_tok,
    records: Iterable[tuple[str, int, str]],
    output_dir: str | Path,
    teacher_bos_id: int,
    student_to_teacher: np.ndarray,
    p1_projection: np.ndarray,
    *,
    eos_student_id: int = 0,
    logits_chunk_rows: int = 16,
    max_rows_per_shard: int = 2048,
    model_label: str = "unrecorded",
    tokenizer_hashes: Mapping[str, str] | None = None,
    cache_provenance: Mapping | None = None,
) -> dict:
    """Write student-tokenized T0 states plus aligned full-softmax P1 targets.

    The model is called once on native tokens and once on the student-tokenized
    context for each byte window. The student input ids are remapped through the
    exact-subset row map, so the frozen backbone and T0 input rows are identical.
    """
    if cache_provenance is None:
        raise ValueError("cache_provenance is required; include split label and source hashes")
    provenance = validate_cache_provenance(cache_provenance)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"refusing to write into a nonempty state-cache directory: {root}")

    device = adapter.device
    student_vocab = student_tok.get_vocab_size(with_added_tokens=True)
    if len(student_to_teacher) != student_vocab:
        raise ValueError("student-to-teacher map width differs from student tokenizer")
    if p1_projection.ndim != 1:
        raise ValueError("P1 projection must be a 1-D array")
    if logits_chunk_rows <= 0:
        raise ValueError("logits_chunk_rows must be positive")
    embed, head, scale, bias = _adapter_initial_tables(adapter, student_to_teacher)
    if len(p1_projection) != adapter.output_weight().shape[0]:
        raise ValueError("P1 map width differs from output head")
    metadata = {
        "schema": "t64-t0-state-cache-v1",
        "model_label": model_label,
        "teacher_vocab": int(len(p1_projection)),
        "student_vocab": int(student_vocab),
        "hidden_size": int(head.shape[1]),
        "teacher_bos_id": int(teacher_bos_id),
        "student_eos_id": int(eos_student_id),
        "student_to_teacher_sha256": hashlib.sha256(student_to_teacher.astype("<i8").tobytes()).hexdigest(),
        "p1_projection_sha256": hashlib.sha256(p1_projection.astype("<i8").tobytes()).hexdigest(),
        "tokenizer_hashes": dict(tokenizer_hashes or {}),
        **provenance,
        "state_dtype": "float16",
        "target_dtype": "float16",
                "p1_rule": "full teacher softmax, first-piece scatter-add, conditional on mapped mass; aligned rows only",
        "alignment_rule": "student target row is aligned iff its context byte offset is a teacher token boundary",
        "max_rows_per_shard": int(max_rows_per_shard),
    }
    _torch_save_new(
        {
            "student_embedding": embed.detach().to(device="cpu", dtype=torch.float16),
            "bos_embedding": adapter.input_weight()[teacher_bos_id].detach().to(device="cpu", dtype=torch.float16),
            "head": head.detach().to(device="cpu", dtype=torch.float16),
            "scale": scale.detach().to(device="cpu", dtype=torch.float32),
            "head_bias": (bias.detach().to(device="cpu", dtype=torch.float32)
                          if bias is not None else torch.zeros(0, dtype=torch.float32)),
            "student_to_teacher": torch.from_numpy(student_to_teacher.astype(np.int64)),
        },
        root / "initial_tables.pt",
    )
    native_nll_total = 0.0
    student_rows_total = 0
    aligned_rows_total = 0
    total_bytes = 0
    record_index = 0
    doc_ids_seen: set[str] = set()
    doc_text_hashers: dict[str, object] = {}
    next_window_index: dict[str, int] = {}
    declared_doc_ids = set(provenance["source_doc_ids"])
    with StreamingShardWriter(root, max_rows=max_rows_per_shard, metadata=metadata) as writer:
        for doc_id, window_index, text in records:
            doc_id = str(doc_id)
            if doc_id not in declared_doc_ids:
                raise ValueError(f"cache record is outside the declared source document inventory: {doc_id}")
            expected_window_index = next_window_index.get(doc_id, 0)
            if int(window_index) != expected_window_index:
                raise ValueError(f"cache windows are not in contiguous document order for {doc_id}")
            next_window_index[doc_id] = expected_window_index + 1
            hasher = doc_text_hashers.setdefault(doc_id, hashlib.sha256())
            hasher.update(text.encode("utf-8"))
            al = align_window(text, student_tok, teacher_tok)
            sid = torch.as_tensor(al.student_ids, dtype=torch.long, device=device)
            tid = torch.as_tensor(al.teacher_ids, dtype=torch.long, device=device)
            mapped = torch.as_tensor(student_to_teacher, dtype=torch.long, device=device)
            mapped_student = mapped.index_select(0, sid)
            if torch.any(mapped_student < 0):
                raise ValueError("text window contains a student id without an exact teacher input row")
            native_input = torch.cat(
                (torch.tensor([teacher_bos_id], dtype=torch.long, device=device), tid)
            )
            student_context = torch.cat(
                (
                    torch.tensor([teacher_bos_id], dtype=torch.long, device=device),
                    mapped_student[:-1],
                )
            )
            with torch.inference_mode():
                teacher_hidden = adapter.hidden(native_input)
                student_hidden = adapter.hidden(student_context)
                if len(teacher_hidden) != len(tid) + 1 or len(student_hidden) != len(sid):
                    raise ValueError("adapter returned an unexpected hidden-state row count")
                aligned_students = np.flatnonzero(al.aligned)
                aligned_pos = {int(student_row): pos for pos, student_row in enumerate(aligned_students)}
                p1_targets = torch.zeros((len(aligned_students), student_vocab), dtype=torch.float16)
                mapped_mass = torch.zeros(len(aligned_students), dtype=torch.float16)
                student_rows_by_teacher = {
                    int(trow): i
                    for i, trow in enumerate(al.teacher_row_indices.tolist())
                    if trow >= 0
                }
                native_nll = 0.0
                for start in range(0, len(tid), logits_chunk_rows):
                    stop = min(len(tid), start + logits_chunk_rows)
                    logits = adapter.logits(teacher_hidden[start:stop]).float()
                    native_nll += float(
                        F.cross_entropy(logits, tid[start:stop], reduction="sum").item()
                    )
                    target_positions = [
                        (row, student_row)
                        for row, student_row in student_rows_by_teacher.items()
                        if start <= row < stop
                    ]
                    if target_positions:
                        teacher_rows = torch.as_tensor(
                            [row - start for row, _ in target_positions],
                            dtype=torch.long,
                            device=device,
                        )
                        target_rows = torch.as_tensor(
                            [aligned_pos[student_row] for _, student_row in target_positions],
                            dtype=torch.long,
                        )
                        targets, mass = project_full_softmax(
                            logits.index_select(0, teacher_rows),
                            p1_projection,
                            student_vocab,
                        )
                        p1_targets[target_rows] = targets.to(device="cpu", dtype=torch.float16)
                        mapped_mass[target_rows] = mass.to(device="cpu", dtype=torch.float16)
            rec = {
                "record_id": int(record_index),
                "doc_id": str(doc_id),
                "window_index": int(window_index),
                "student_ids": torch.as_tensor(al.student_ids, dtype=torch.int32),
                "hidden": student_hidden.detach().to(device="cpu", dtype=torch.float16),
                "aligned": torch.as_tensor(al.aligned, dtype=torch.bool),
                "teacher_rows": torch.as_tensor(al.teacher_row_indices, dtype=torch.int32),
                "context_byte_ends": torch.as_tensor(al.student_context_byte_ends, dtype=torch.int32),
                "student_token_byte_lengths": torch.as_tensor(al.student_token_byte_lengths, dtype=torch.int16),
                "p1_targets": p1_targets,
                "p1_mapped_mass": mapped_mass,
                "text_bytes": int(al.total_bytes),
                "teacher_tokens": int(len(al.teacher_ids)),
                "native_nll_nats": float(native_nll),
            }
            writer.add(rec)
            doc_ids_seen.add(str(doc_id))
            native_nll_total += native_nll
            student_rows_total += len(al.student_ids)
            aligned_rows_total += int(al.aligned.sum())
            total_bytes += al.total_bytes
            record_index += 1
    if doc_ids_seen != set(provenance["source_doc_ids"]):
        missing = set(provenance["source_doc_ids"]) - doc_ids_seen
        raise ValueError(f"cache records do not cover the declared source document inventory: {sorted(missing)[:8]}")
    for doc_id, hasher in doc_text_hashers.items():
        if hasher.hexdigest() != provenance["source_doc_hashes"][doc_id]:
            raise ValueError(f"cache record text hash differs from source provenance for {doc_id}")
    result = {
        **metadata,
        "records": record_index,
        "doc_ids": sorted(doc_ids_seen),
        "student_rows": student_rows_total,
        "aligned_rows": aligned_rows_total,
        "unaligned_rows": student_rows_total - aligned_rows_total,
        "aligned_fraction": aligned_rows_total / max(student_rows_total, 1),
        "total_bytes": total_bytes,
        "native_nll_nats": native_nll_total,
        "native_bits_per_byte": native_nll_total / math.log(2.0) / max(total_bytes, 1),
    }
    write_json_new(root / "summary.json", result)
    return result


def list_shards(cache_dir: str | Path) -> list[Path]:
    paths = sorted(Path(cache_dir).glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no cache shards in {cache_dir}")
    return paths


def load_shard(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


class HeadOnly(nn.Module):
    def __init__(self, head: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.weight = nn.Parameter(head.detach().float().clone())
        self.scale = nn.Parameter(scale.detach().float().clone())
        self.bias = nn.Parameter(bias.detach().float().clone()) if bias is not None and bias.numel() else None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden.float(), self.weight, self.bias) * self.scale


def _kl_from_probs(student_logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    target = target_probs.float().clamp_min(0)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    log_student = F.log_softmax(student_logits.float(), dim=-1)
    return F.kl_div(log_student, target, reduction="batchmean")


@dataclass
class HeadTrainConfig:
    out_dir: str
    mode: str = "T1"  # T1, A, or B
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    p1_kl_weight: float = 1.0
    unaligned_kl_weight: float = 1.0
    epochs: int = 1
    max_steps: int = 0
    grad_clip: float = 1.0
    checkpoint_every: int = 1
    pause_file: str = ""
    resume: str = ""
    seed: int = 1996


class HeadOnlyTrainer:
    """Deterministic T1 or paired A/B head-only fit over cached frozen states."""

    def __init__(
        self,
        cache_dir: str | Path,
        config: HeadTrainConfig,
        device: str | torch.device = "cpu",
        healed_target_dir: str | Path | None = None,
        initial_tables_path: str | Path | None = None,
        head_init_checkpoint: str | Path | None = None,
    ):
        if config.mode not in ("T1", "A", "B"):
            raise ValueError("mode must be T1, A, or B")
        if config.mode == "B" and healed_target_dir is None:
            raise ValueError("B arm requires unaligned healed-teacher target shards")
        if config.mode == "B" and head_init_checkpoint is None:
            raise ValueError("B arm requires its source T1 checkpoint")
        self.cache_dir = Path(cache_dir)
        self.data_provenance = cache_provenance(self.cache_dir)
        if self.data_provenance["split_label"] != "train":
            raise ValueError("T1/A/B head training requires a train-split cache")
        self.shards = list_shards(cache_dir)
        self.source_doc_ids = list(self.data_provenance["source_doc_ids"])
        self.healed_target_dir = Path(healed_target_dir) if healed_target_dir else None
        self.cfg = config
        self.device = torch.device(device)
        self.out = prepare_checkpoint_dir(config.out_dir, bool(config.resume))
        init_path = Path(initial_tables_path) if initial_tables_path else self.cache_dir / "initial_tables.pt"
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        init_bias = init.get("head_bias")
        self.model = HeadOnly(init["head"], init["scale"], init_bias).to(self.device)
        if head_init_checkpoint is not None:
            start = torch.load(head_init_checkpoint, map_location="cpu", weights_only=True)
            assert_checkpoint_matches_cache(start, self.cache_dir)
            if start.get("mode") != "T1":
                raise ValueError("A/B continuation must start from a T1 checkpoint")
            if config.mode == "B":
                assert_healed_targets_match(self.cache_dir, head_init_checkpoint, healed_target_dir)
            with torch.no_grad():
                self.model.weight.copy_(start["head"].to(self.device))
                self.model.scale.copy_(start["scale"].to(self.device))
                if self.model.bias is not None:
                    self.model.bias.copy_(start["bias"].to(self.device))
        torch.manual_seed(config.seed)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self.step = 0
        self.epoch = 0
        self.shard_cursor = 0
        self.record_cursor = 0
        self.stop_requested = False
        self._loaded_shard_index = -1
        self._loaded_records: list[dict] = []
        self._loaded_healed_records: list[dict] = []
        self._last_saved_path: Path | None = None
        self._last_saved_step: int | None = None
        if config.resume:
            self.load(self.latest() if config.resume == "auto" else Path(config.resume))

    def latest(self) -> Path | None:
        paths = sorted(self.out.glob("checkpoint_*.pt"))
        return paths[-1] if paths else None

    def _save_path(self) -> Path:
        return self.out / f"checkpoint_{self.step:08d}.pt"

    def save(self) -> Path:
        path = self._save_path()
        if path.exists():
            if self._last_saved_path == path and self._last_saved_step == self.step:
                return path
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
        _torch_save_new(
            {
                "schema": "t64-head-checkpoint-v1",
                "mode": self.cfg.mode,
                "head": self.model.weight.detach().cpu(),
                "scale": self.model.scale.detach().cpu(),
                "bias": self.model.bias.detach().cpu() if self.model.bias is not None else torch.zeros(0),
                "optimizer": self.optimizer.state_dict(),
                "step": self.step,
                "epoch": self.epoch,
                "shard_cursor": self.shard_cursor,
                "record_cursor": self.record_cursor,
                "torch_rng_state": torch.random.get_rng_state(),
                "config": dataclasses.asdict(self.cfg),
                "source_doc_ids": self.source_doc_ids,
                "source_doc_hashes": self.data_provenance["source_doc_hashes"],
                "source_file_hashes": self.data_provenance["source_file_hashes"],
                "source_file_names": self.data_provenance["source_file_names"],
                "split_label": self.data_provenance["split_label"],
                "data_provenance": self.data_provenance,
            },
            path,
        )
        self._last_saved_path = path
        self._last_saved_step = self.step
        return path

    def load(self, path: Path | None) -> None:
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("mode") != self.cfg.mode:
            raise ValueError("checkpoint mode differs from current training arm")
        assert_checkpoint_matches_cache(state, self.cache_dir)
        if state.get("source_doc_ids") != self.source_doc_ids:
            raise ValueError("checkpoint source_doc_ids differ from the current cache")
        with torch.no_grad():
            self.model.weight.copy_(state["head"].to(self.device))
            self.model.scale.copy_(state["scale"].to(self.device))
            if self.model.bias is not None:
                self.model.bias.copy_(state["bias"].to(self.device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.shard_cursor = int(state["shard_cursor"])
        self.record_cursor = int(state["record_cursor"])
        torch.random.set_rng_state(state["torch_rng_state"])
        self._last_saved_path = Path(path)
        self._last_saved_step = self.step

    def _record_at_cursor(self) -> tuple[dict, dict | None]:
        if self.shard_cursor >= len(self.shards):
            self.epoch += 1
            self.shard_cursor = 0
            self.record_cursor = 0
        shard_path = self.shards[self.shard_cursor]
        if self._loaded_shard_index != self.shard_cursor:
            self._loaded_records = load_shard(shard_path)["records"]
            self._loaded_healed_records = []
            if self.cfg.mode == "B":
                healed_path = self.healed_target_dir / shard_path.name
                self._loaded_healed_records = load_shard(healed_path)["records"]
            self._loaded_shard_index = self.shard_cursor
        records = self._loaded_records
        if self.record_cursor >= len(records):
            self.shard_cursor += 1
            self.record_cursor = 0
            return self._record_at_cursor()
        record = records[self.record_cursor]
        healed = None
        if self.cfg.mode == "B":
            healed_record = self._loaded_healed_records[self.record_cursor]
            if int(healed_record["record_id"]) != int(record["record_id"]):
                raise ValueError("healed target shard does not match cache record order")
            healed = healed_record
        return record, healed

    def _loss(self, record: dict, healed: dict | None) -> tuple[torch.Tensor, dict]:
        hidden = record["hidden"].to(self.device)
        ids = record["student_ids"].to(self.device).long()
        aligned = record["aligned"].to(self.device).bool()
        p1 = record["p1_targets"].to(self.device)
        logits = self.model(hidden)
        ce = F.cross_entropy(logits.float(), ids)
        p1_kl = logits.new_zeros(())
        if aligned.any():
            p1_kl = _kl_from_probs(logits[aligned], p1)
        extra = logits.new_zeros(())
        if self.cfg.mode == "B":
            unaligned = ~aligned
            if unaligned.any():
                h_targets = healed["unaligned_targets"].to(self.device)
                if len(h_targets) != int(unaligned.sum()):
                    raise ValueError("healed targets do not match unaligned rows")
                extra = _kl_from_probs(logits[unaligned], h_targets)
        total = ce + self.cfg.p1_kl_weight * p1_kl
        if self.cfg.mode == "B":
            total = total + self.cfg.unaligned_kl_weight * extra
        return total, {
            "ce": float(ce.detach().item()),
            "p1_kl": float(p1_kl.detach().item()),
            "unaligned_kl": float(extra.detach().item()),
            "rows": len(ids),
            "aligned_rows": int(aligned.sum()),
        }

    def train(self, until_steps: int = 0) -> dict:
        target_steps = self.cfg.max_steps or until_steps
        if target_steps <= 0:
            target_steps = self.cfg.epochs * sum(
                len(load_shard(p)["records"]) for p in self.shards
            )
        stop_at = min(target_steps, self.step + until_steps) if until_steps else target_steps
        curve: list[dict] = []
        while self.step < stop_at:
            if self.stop_requested or (self.cfg.pause_file and Path(self.cfg.pause_file).exists()):
                path = self.save()
                return {"status": "paused", "step": self.step, "checkpoint": str(path), "curve": curve}
            record, healed = self._record_at_cursor()
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss, stats = self._loss(record, healed)
            if not torch.isfinite(loss):
                path = self.save()
                raise FloatingPointError(f"non-finite loss at step {self.step}; checkpoint={path}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip).item())
            if not math.isfinite(grad_norm):
                path = self.save()
                raise FloatingPointError(f"non-finite gradient at step {self.step}; checkpoint={path}")
            self.optimizer.step()
            self.step += 1
            self.record_cursor += 1
            shard_records = len(self._loaded_records)
            if self.record_cursor >= shard_records:
                self.shard_cursor += 1
                self.record_cursor = 0
                self._loaded_shard_index = -1
                self._loaded_records = []
                self._loaded_healed_records = []
            curve.append({"step": self.step, "loss": float(loss.detach().item()), **stats})
            if self.cfg.checkpoint_every and self.step % self.cfg.checkpoint_every == 0:
                self.save()
        path = self.save()
        return {"status": "complete", "step": self.step, "checkpoint": str(path), "curve": curve}


class EmbeddingHead(nn.Module):
    """T2 parameters: the student input table plus an optional trainable T1 head."""

    def __init__(self, embedding: torch.Tensor, bos_embedding: torch.Tensor,
                 head: torch.Tensor, scale: torch.Tensor, train_head: bool,
                 bias: torch.Tensor | None = None):
        super().__init__()
        self.embedding = nn.Parameter(embedding.detach().float().clone())
        self.bos_embedding = nn.Parameter(bos_embedding.detach().float().clone(), requires_grad=False)
        self.weight = nn.Parameter(head.detach().float().clone(), requires_grad=train_head)
        self.scale = nn.Parameter(scale.detach().float().clone(), requires_grad=train_head)
        self.bias = (nn.Parameter(bias.detach().float().clone(), requires_grad=train_head)
                     if bias is not None and bias.numel() else None)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden.float(), self.weight, self.bias) * self.scale


@dataclass
class EmbeddingTrainConfig:
    out_dir: str
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    p1_kl_weight: float = 1.0
    unaligned_kl_weight: float = 0.0
    train_head: bool = False
    epochs: int = 1
    max_steps: int = 0
    grad_clip: float = 1.0
    checkpoint_every: int = 1
    pause_file: str = ""
    resume: str = ""
    seed: int = 1996


class EmbeddingTrainer:
    """T2 input-embedding healing through a frozen backbone with input gradients."""

    def __init__(self, cache_dir: str | Path, adapter: TeacherAdapter,
                 t1_checkpoint: str | Path, config: EmbeddingTrainConfig,
                 device: str | torch.device = "cpu",
                 healed_target_dir: str | Path | None = None):
        if not hasattr(adapter, "hidden_from_embeddings"):
            raise TypeError("adapter must implement hidden_from_embeddings for T2")
        self.cache_dir = Path(cache_dir)
        self.data_provenance = cache_provenance(self.cache_dir)
        if self.data_provenance["split_label"] != "train":
            raise ValueError("T2 embedding training requires a train-split cache")
        self.shards = list_shards(cache_dir)
        self.source_doc_ids = list(self.data_provenance["source_doc_ids"])
        self.adapter = adapter
        self.device = torch.device(device)
        self.healed_target_dir = Path(healed_target_dir) if healed_target_dir else None
        self.cfg = config
        self.out = prepare_checkpoint_dir(config.out_dir, bool(config.resume))
        init = torch.load(self.cache_dir / "initial_tables.pt", map_location="cpu", weights_only=True)
        start = torch.load(t1_checkpoint, map_location="cpu", weights_only=True)
        assert_checkpoint_matches_cache(start, self.cache_dir)
        if start.get("mode") != "T1":
            raise ValueError("T2 initialization requires a T1 checkpoint")
        if config.unaligned_kl_weight and self.healed_target_dir is not None:
            assert_healed_targets_match(self.cache_dir, t1_checkpoint, self.healed_target_dir)
        self.model = EmbeddingHead(
            init["student_embedding"], init["bos_embedding"], start["head"], start["scale"], config.train_head,
            start.get("bias"),
        ).to(self.device)
        torch.manual_seed(config.seed)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
        self.step = 0
        self.epoch = 0
        self.shard_cursor = 0
        self.record_cursor = 0
        self.stop_requested = False
        self._loaded_shard_index = -1
        self._loaded_records: list[dict] = []
        self._loaded_healed_records: list[dict] = []
        self._last_saved_path: Path | None = None
        self._last_saved_step: int | None = None
        if config.resume:
            self.load(self.latest() if config.resume == "auto" else Path(config.resume))

    def latest(self) -> Path | None:
        paths = sorted(self.out.glob("checkpoint_*.pt"))
        return paths[-1] if paths else None

    def save(self) -> Path:
        path = self.out / f"checkpoint_{self.step:08d}.pt"
        if path.exists():
            if self._last_saved_path == path and self._last_saved_step == self.step:
                return path
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
        _torch_save_new({
            "schema": "t64-embedding-checkpoint-v1",
            "mode": "T2",
            "embedding": self.model.embedding.detach().cpu(),
            "bos_embedding": self.model.bos_embedding.detach().cpu(),
            "head": self.model.weight.detach().cpu(),
            "scale": self.model.scale.detach().cpu(),
            "bias": self.model.bias.detach().cpu() if self.model.bias is not None else torch.zeros(0),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "shard_cursor": self.shard_cursor,
            "record_cursor": self.record_cursor,
            "torch_rng_state": torch.random.get_rng_state(),
            "config": dataclasses.asdict(self.cfg),
            "source_doc_ids": self.source_doc_ids,
            "source_doc_hashes": self.data_provenance["source_doc_hashes"],
            "source_file_hashes": self.data_provenance["source_file_hashes"],
            "source_file_names": self.data_provenance["source_file_names"],
            "split_label": self.data_provenance["split_label"],
            "data_provenance": self.data_provenance,
        }, path)
        self._last_saved_path = path
        self._last_saved_step = self.step
        return path

    def load(self, path: Path | None) -> None:
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("mode") != "T2":
            raise ValueError("checkpoint is not a T2 checkpoint")
        assert_checkpoint_matches_cache(state, self.cache_dir)
        if state.get("source_doc_ids") != self.source_doc_ids:
            raise ValueError("checkpoint source_doc_ids differ from the current cache")
        with torch.no_grad():
            self.model.embedding.copy_(state["embedding"].to(self.device))
            self.model.bos_embedding.copy_(state["bos_embedding"].to(self.device))
            self.model.weight.copy_(state["head"].to(self.device))
            self.model.scale.copy_(state["scale"].to(self.device))
            if self.model.bias is not None:
                self.model.bias.copy_(state["bias"].to(self.device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.shard_cursor = int(state["shard_cursor"])
        self.record_cursor = int(state["record_cursor"])
        torch.random.set_rng_state(state["torch_rng_state"])
        self._last_saved_path = Path(path)
        self._last_saved_step = self.step

    def _record_at_cursor(self) -> tuple[dict, dict | None]:
        if self.shard_cursor >= len(self.shards):
            self.epoch += 1
            self.shard_cursor = 0
            self.record_cursor = 0
        shard_path = self.shards[self.shard_cursor]
        if self._loaded_shard_index != self.shard_cursor:
            self._loaded_records = load_shard(shard_path)["records"]
            self._loaded_healed_records = []
            if self.cfg.unaligned_kl_weight and self.healed_target_dir:
                self._loaded_healed_records = load_shard(self.healed_target_dir / shard_path.name)["records"]
            self._loaded_shard_index = self.shard_cursor
        if self.record_cursor >= len(self._loaded_records):
            self.shard_cursor += 1
            self.record_cursor = 0
            self._loaded_shard_index = -1
            return self._record_at_cursor()
        record = self._loaded_records[self.record_cursor]
        healed = self._loaded_healed_records[self.record_cursor] if self._loaded_healed_records else None
        return record, healed

    def _loss(self, record: dict, healed: dict | None) -> tuple[torch.Tensor, dict]:
        ids = record["student_ids"].to(self.device).long()
        input_embeds = torch.cat((self.model.bos_embedding[None], self.model.embedding[ids[:-1]]), dim=0)
        hidden = self.adapter.hidden_from_embeddings(input_embeds.to(self.adapter.device)).to(self.device)
        if hidden.shape[0] != ids.numel():
            raise ValueError("input-gradient adapter returned an unexpected hidden row count")
        logits = self.model(hidden)
        aligned = record["aligned"].to(self.device).bool()
        p1 = record["p1_targets"].to(self.device)
        ce = F.cross_entropy(logits.float(), ids)
        p1_kl = _kl_from_probs(logits[aligned], p1) if aligned.any() else logits.new_zeros(())
        extra = logits.new_zeros(())
        if self.cfg.unaligned_kl_weight and healed is not None:
            unaligned = ~aligned
            if unaligned.any():
                targets = healed["unaligned_targets"].to(self.device)
                extra = _kl_from_probs(logits[unaligned], targets)
        loss = ce + self.cfg.p1_kl_weight * p1_kl + self.cfg.unaligned_kl_weight * extra
        return loss, {"ce": float(ce.detach()), "p1_kl": float(p1_kl.detach()),
                      "unaligned_kl": float(extra.detach()), "rows": len(ids),
                      "aligned_rows": int(aligned.sum())}

    def train(self, until_steps: int = 0) -> dict:
        target_steps = self.cfg.max_steps or until_steps
        if target_steps <= 0:
            target_steps = self.cfg.epochs * sum(len(load_shard(p)["records"]) for p in self.shards)
        stop_at = min(target_steps, self.step + until_steps) if until_steps else target_steps
        curve: list[dict] = []
        while self.step < stop_at:
            if self.stop_requested or (self.cfg.pause_file and Path(self.cfg.pause_file).exists()):
                path = self.save()
                return {"status": "paused", "step": self.step, "checkpoint": str(path), "curve": curve}
            record, healed = self._record_at_cursor()
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss, stats = self._loss(record, healed)
            if not torch.isfinite(loss):
                path = self.save()
                raise FloatingPointError(f"non-finite T2 loss at step {self.step}; checkpoint={path}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.cfg.grad_clip
            ).item())
            if not math.isfinite(grad_norm):
                path = self.save()
                raise FloatingPointError(f"non-finite T2 gradient at step {self.step}; checkpoint={path}")
            self.optimizer.step()
            self.step += 1
            self.record_cursor += 1
            if self.record_cursor >= len(self._loaded_records):
                self.shard_cursor += 1
                self.record_cursor = 0
                self._loaded_shard_index = -1
                self._loaded_records = []
                self._loaded_healed_records = []
            curve.append({"step": self.step, "loss": float(loss.detach()), **stats})
            if self.cfg.checkpoint_every and self.step % self.cfg.checkpoint_every == 0:
                self.save()
        path = self.save()
        return {"status": "complete", "step": self.step, "checkpoint": str(path), "curve": curve}


def write_healed_targets(
    cache_dir: str | Path,
    t1_checkpoint: str | Path,
    output_dir: str | Path,
    batch_rows: int = 128,
) -> dict:
    """Project the T1 head over T0 states and save targets only for unaligned rows."""
    cache_dir, output_dir = Path(cache_dir), Path(output_dir)
    provenance = cache_provenance(cache_dir)
    if provenance["split_label"] != "train":
        raise ValueError("healed targets may only be generated from a train-split cache")
    state = torch.load(t1_checkpoint, map_location="cpu", weights_only=True)
    assert_checkpoint_matches_cache(state, cache_dir)
    if state.get("mode") != "T1":
        raise ValueError("healed targets require a T1 checkpoint")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing healed targets: {output_dir}")
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    head = HeadOnly(state["head"], state["scale"], state.get("bias")).eval()
    records_total = rows_total = 0
    for shard_path in list_shards(cache_dir):
        payload = load_shard(shard_path)
        out_records = []
        for record in payload["records"]:
            hidden = record["hidden"].float()
            unaligned = ~record["aligned"].bool()
            targets = []
            with torch.inference_mode():
                for start in range(0, len(hidden), batch_rows):
                    stop = min(len(hidden), start + batch_rows)
                    mask = unaligned[start:stop]
                    if mask.any():
                        probs = torch.softmax(head(hidden[start:stop][mask]).float(), dim=-1)
                        targets.append(probs.to(torch.float16))
            probs = torch.cat(targets, dim=0) if targets else torch.zeros((0, head.weight.shape[0]), dtype=torch.float16)
            out_records.append(
                {
                    "record_id": int(record["record_id"]),
                    "unaligned_targets": probs,
                }
            )
            records_total += 1
            rows_total += int(unaligned.sum())
        target_path = output_dir / shard_path.name
        _torch_save_new({"schema": "t64-healed-target-shard-v1", "records": out_records}, target_path)
    summary = {
        "schema": "t64-healed-targets-v1",
        "records": records_total,
        "unaligned_rows": rows_total,
        "source_cache": str(cache_dir),
        "source_checkpoint": str(t1_checkpoint),
        "source_checkpoint_sha256": sha256_file(t1_checkpoint),
        **provenance,
    }
    write_json_new(output_dir / "summary.json", summary)
    return summary


@torch.inference_mode()
def evaluate_cache(
    cache_dir: str | Path,
    t1_checkpoint: str | Path,
    *,
    t2_checkpoint: str | Path | None = None,
    adapter: TeacherAdapter | None = None,
) -> dict:
    """Score native/T0/T1/T2 on the identical cached byte windows.

    Student-model NLL is split into aligned and unaligned target-row sums. The
    native teacher is reported on its own native-token sequence and is not
    artificially split across student-token classes.
    """
    root = Path(cache_dir)
    eval_provenance = cache_provenance(root)
    if eval_provenance["split_label"] != "eval":
        raise ValueError("healing evaluation requires an eval-split cache")
    initial = torch.load(root / "initial_tables.pt", map_location="cpu", weights_only=True)
    t1_state = torch.load(t1_checkpoint, map_location="cpu", weights_only=True)
    assert_checkpoint_eval_disjoint(t1_state, root)
    initial_bias = initial.get("head_bias")
    t0 = HeadOnly(initial["head"], initial["scale"], initial_bias).eval()
    t1 = HeadOnly(t1_state["head"], t1_state["scale"], t1_state.get("bias")).eval()
    t2 = None
    if t2_checkpoint is not None:
        if adapter is None:
            raise ValueError("T2 evaluation needs an adapter for the frozen backbone")
        t2_state = torch.load(t2_checkpoint, map_location="cpu", weights_only=True)
        assert_checkpoint_eval_disjoint(t2_state, root)
        if t2_state.get("mode") != "T2":
            raise ValueError("T2 evaluation checkpoint is not a T2 checkpoint")
        t2 = EmbeddingHead(
            t2_state["embedding"], t2_state["bos_embedding"], t2_state["head"],
            t2_state["scale"], train_head=False,
            bias=t2_state.get("bias"),
        ).to(adapter.device).eval()
    columns = {name: {"nll_nats": 0.0, "total_bytes": 0, "rows": 0,
                      "aligned_rows": 0, "unaligned_rows": 0,
                      "aligned_nll_nats": 0.0, "unaligned_nll_nats": 0.0}
               for name in ("native", "T0", "T1", "T2")}
    windows = []
    documents: dict[str, dict] = {}

    def add_summary(name: str, summary: dict) -> None:
        total = columns[name]
        for key in ("nll_nats", "total_bytes", "rows", "aligned_rows", "unaligned_rows",
                    "aligned_nll_nats", "unaligned_nll_nats"):
            total[key] += summary[key]

    for shard_path in list_shards(root):
        for record in load_shard(shard_path)["records"]:
            ids = record["student_ids"].long()
            aligned = record["aligned"].bool()
            nbytes = int(record["text_bytes"])
            native = {
                "nll_nats": float(record["native_nll_nats"]), "total_bytes": nbytes,
                "rows": int(record["teacher_tokens"]), "aligned_rows": 0, "unaligned_rows": 0,
                "aligned_nll_nats": 0.0, "unaligned_nll_nats": 0.0,
            }
            add_summary("native", native)
            document = documents.setdefault(str(record["doc_id"]), {
                name: {"nll_nats": 0.0, "total_bytes": 0, "rows": 0,
                       "aligned_nll_nats": 0.0, "unaligned_nll_nats": 0.0,
                       "aligned_rows": 0, "unaligned_rows": 0}
                for name in ("native", "T0", "T1", "T2")
            })
            for key in ("nll_nats", "total_bytes", "rows"):
                document["native"][key] += native[key]
            hidden = record["hidden"].float()
            row = {"record_id": int(record["record_id"]), "doc_id": str(record["doc_id"]),
                   "window_index": int(record["window_index"]), "text_bytes": nbytes,
                   "aligned_rows": int(aligned.sum()), "unaligned_rows": int((~aligned).sum()),
                   "columns": {"native": {"nll_nats": native["nll_nats"],
                                           "bits_per_byte": native["nll_nats"] / math.log(2.0) / nbytes}}}
            for name, head in (("T0", t0), ("T1", t1)):
                summary = row_nll_summary(head(hidden), ids, aligned, nbytes)
                add_summary(name, summary)
                for key in document[name]:
                    document[name][key] += summary.get(key, 0)
                row["columns"][name] = summary
            if t2 is not None:
                target_device = next(t2.parameters()).device
                ids_device = ids.to(target_device)
                embeds = torch.cat((t2.bos_embedding[None], t2.embedding[ids_device[:-1]]), dim=0)
                t2_hidden = adapter.hidden_from_embeddings(embeds.to(adapter.device)).to(target_device)
                summary = row_nll_summary(t2(t2_hidden), ids_device, aligned.to(target_device), nbytes)
                add_summary("T2", summary)
                for key in document["T2"]:
                    document["T2"][key] += summary.get(key, 0)
                row["columns"]["T2"] = summary
            windows.append(row)

    for name, total in columns.items():
        if total["total_bytes"]:
            total["bits_per_byte"] = total["nll_nats"] / math.log(2.0) / total["total_bytes"]
            total["aligned_bpb_contribution"] = (
                total["aligned_nll_nats"] / math.log(2.0) / total["total_bytes"]
            )
            total["unaligned_bpb_contribution"] = (
                total["unaligned_nll_nats"] / math.log(2.0) / total["total_bytes"]
            )
            total["aligned_bits_per_row"] = (
                total["aligned_nll_nats"] / math.log(2.0) / total["aligned_rows"]
                if total["aligned_rows"] else None
            )
            total["unaligned_bits_per_row"] = (
                total["unaligned_nll_nats"] / math.log(2.0) / total["unaligned_rows"]
                if total["unaligned_rows"] else None
            )
        else:
            total["bits_per_byte"] = None
    native_bpb = columns["native"]["bits_per_byte"]
    t1_bpb = columns["T1"]["bits_per_byte"]
    document_rows = []
    for doc_id, per_column in sorted(documents.items()):
        result_doc = {"doc_id": doc_id, "columns": {}}
        for name, values in per_column.items():
            denom = math.log(2.0) * max(values["total_bytes"], 1)
            result_doc["columns"][name] = {
                **values,
                "bits_per_byte": values["nll_nats"] / denom if values["total_bytes"] else None,
                "aligned_bpb_contribution": values["aligned_nll_nats"] / denom,
                "unaligned_bpb_contribution": values["unaligned_nll_nats"] / denom,
            }
        document_rows.append(result_doc)
    return {
        "schema": "t64-subset-healing-eval-v1",
        "split_label": eval_provenance["split_label"],
        "source_doc_ids": eval_provenance["source_doc_ids"],
        "source_doc_hashes": eval_provenance["source_doc_hashes"],
        "source_file_hashes": eval_provenance["source_file_hashes"],
        "source_file_names": eval_provenance["source_file_names"],
        "source_cache": str(root),
        "windows": windows,
        "documents": document_rows,
        "columns": columns,
        "t1_gap_to_native_bpb": t1_bpb - native_bpb if native_bpb is not None else None,
        "t1_passes_0_030_bpb_screen": (
            t1_bpb - native_bpb <= 0.030 if native_bpb is not None else None
        ),
    }


def run_paired_head_continuation(
    cache_dir: str | Path,
    t1_checkpoint: str | Path,
    output_dir: str | Path,
    config: HeadTrainConfig,
    device: str | torch.device = "cpu",
    eval_cache_dir: str | Path | None = None,
) -> dict:
    """Run paired head-only A/B arms; score only when an eval cache is supplied."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"paired output directory is not empty: {output_dir}")
    cache_dir = Path(cache_dir)
    eval_cache_dir = Path(eval_cache_dir) if eval_cache_dir is not None else None
    t1_state = torch.load(t1_checkpoint, map_location="cpu", weights_only=True)
    train_provenance = assert_checkpoint_matches_cache(t1_state, cache_dir)
    if train_provenance["split_label"] != "train":
        raise ValueError("paired continuation requires a train-split cache")
    eval_provenance = assert_checkpoint_eval_disjoint(t1_state, eval_cache_dir) if eval_cache_dir else None
    healed_dir = output_dir / "healed_targets"
    healed_summary = write_healed_targets(cache_dir, t1_checkpoint, healed_dir)
    results = {
        "train_cache": str(cache_dir),
        "eval_cache": str(eval_cache_dir) if eval_cache_dir else None,
        "evaluation_reuses_training_cache": False,
        "evaluation_doc_overlap": [],
        "train_provenance": train_provenance,
        "eval_provenance": eval_provenance,
        "healed_targets": healed_summary,
        "arms": {},
    }
    for mode in ("A", "B"):
        arm_cfg = dataclasses.replace(config, out_dir=str(output_dir / mode), mode=mode, resume="")
        trainer = HeadOnlyTrainer(
            cache_dir,
            arm_cfg,
            device=device,
            healed_target_dir=healed_dir if mode == "B" else None,
            head_init_checkpoint=t1_checkpoint,
        )
        arm = trainer.train()
        arm["evaluation"] = evaluate_cache(eval_cache_dir, arm["checkpoint"]) if eval_cache_dir else None
        results["arms"][mode] = arm
    if eval_cache_dir is None:
        results["paired_evaluation"] = {"status": "not_scored", "reason": "no held-out eval cache supplied"}
        return results
    arm_a = {x["doc_id"]: x["columns"]["T1"] for x in results["arms"]["A"]["evaluation"]["documents"]}
    arm_b = {x["doc_id"]: x["columns"]["T1"] for x in results["arms"]["B"]["evaluation"]["documents"]}
    if set(arm_a) != set(arm_b):
        raise ValueError("paired A/B evaluations do not cover the same documents")
    paired_rows = []
    for doc_id in sorted(arm_a):
        a_bpb, b_bpb = arm_a[doc_id]["bits_per_byte"], arm_b[doc_id]["bits_per_byte"]
        paired_rows.append({
            "doc_id": doc_id,
            "A_bits_per_byte": a_bpb,
            "B_bits_per_byte": b_bpb,
            "B_gain_bits_per_byte": a_bpb - b_bpb,
            "A_aligned_bpb_contribution": arm_a[doc_id]["aligned_bpb_contribution"],
            "A_unaligned_bpb_contribution": arm_a[doc_id]["unaligned_bpb_contribution"],
            "B_aligned_bpb_contribution": arm_b[doc_id]["aligned_bpb_contribution"],
            "B_unaligned_bpb_contribution": arm_b[doc_id]["unaligned_bpb_contribution"],
        })
    gains = np.asarray([x["B_gain_bits_per_byte"] for x in paired_rows], dtype=np.float64)
    if len(gains):
        rng = np.random.default_rng(config.seed)
        samples = rng.integers(0, len(gains), size=(2000, len(gains)))
        boot_means = gains[samples].mean(axis=1)
        ci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
    else:
        ci = None
    results["paired_evaluation"] = {
        "B_gain_bits_per_byte": (
            results["arms"]["A"]["evaluation"]["columns"]["T1"]["bits_per_byte"]
            - results["arms"]["B"]["evaluation"]["columns"]["T1"]["bits_per_byte"]
        ),
        "mean_document_B_gain_bits_per_byte": float(gains.mean()) if len(gains) else None,
        "document_bootstrap_95ci_mean_gain_bits_per_byte": ci,
        "documents": paired_rows,
    }
    return results


def handle_pause_signals(trainer: HeadOnlyTrainer) -> None:
    """Install bounded pause behavior for SIGINT/SIGTERM in CLI training programs."""
    def pause(_signum, _frame):
        trainer.stop_requested = True

    signal.signal(signal.SIGINT, pause)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, pause)
