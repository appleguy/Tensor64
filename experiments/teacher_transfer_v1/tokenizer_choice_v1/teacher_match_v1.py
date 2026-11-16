#!/usr/bin/env python3
"""Build/evaluate teacher-closed and hybrid tokenizers for t-train.20 (CPU only)."""

import argparse
import hashlib
import heapq
import json
import math
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import e2a_align as E
import small_vocab_v1 as small
from build_closure_fit import FIT_V3_PATH, build_teacher_closure, english_piece
from chat1m_tokenizer_table_fit import fit
from tokenizers import AddedToken, Tokenizer, models, trainers
from train import CONTROLS, byte_alphabet

P = Path("/Volumes/NVM/Tensor64-Private/working")
RECORDS = P / "chat-supply-20261114/pilot_records.jsonl"
PANEL = P / "b-tox-dsref/panel391.jsonl"
PANEL_SHA = "5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1"
TEACHERS = {
    "Nemotron": P
    / "teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json",
    "Ling": Path(
        "/Volumes/Vault/Tensor64/teacher_cache_ling_vs_nemotron_200_20261116/ling_tokenizer.json"
    ),
    "LFM3-1.7B": Path("/Volumes/NVM/AI_Agent_Runtime/tmp/lfm3/post_hf/tokenizer.json"),
}
OUT_DEFAULT = P / "tok-match"
MIX_FILES = {
    size: small.MIX_TMP.parent / "small_vocab_v1" / f"mix-{size}.json"
    for size in (4096, 8192)
}
SIZES = (2048, 4096, 8192)
BASE_TOKENS = set(byte_alphabet().values())
BASE_INVERSE = {value: key for key, value in byte_alphabet().items()}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
    if private:
        temp.chmod(0o600)
    os.replace(temp, path)
    if private:
        path.chmod(0o600)


def load_corpus() -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    train, heldout, all_answers = [], [], []
    with RECORDS.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            for role, answer in record["turns"]:
                if role != "assistant":
                    continue
                answer = small.norm(answer)
                all_answers.append(
                    (
                        hashlib.sha256(
                            (record["record_id"] + answer).encode()
                        ).hexdigest(),
                        answer,
                    )
                )
                (heldout if small.heldout(record["record_id"]) else train).append(
                    answer
                )
    sample = [answer for _, answer in sorted(all_answers)[:5000]]
    raw_panel = PANEL.read_bytes()
    if hashlib.sha256(raw_panel).hexdigest() != PANEL_SHA:
        raise ValueError(f"panel digest mismatch: {PANEL}")
    panel = [
        small.norm(json.loads(line)["answer"])
        for line in raw_panel.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(panel) != 391:
        raise ValueError(f"expected 391 panel answers, got {len(panel)}")
    fit_corpus = [
        small.norm(json.loads(line)["text"])
        for line in FIT_V3_PATH.open(encoding="utf-8")
        if line.strip()
    ]
    if any(
        not text.isascii() for text in train + heldout + sample + panel + fit_corpus
    ):
        raise ValueError("normalization left non-ASCII text in the target corpus")
    return train, heldout, sample, panel, fit_corpus


def source_parts(
    doc: dict,
) -> tuple[list[tuple[int, str, str, str]], dict[str, list[tuple[int, str, str]]]]:
    model = doc["model"]
    vocab = model["vocab"]
    specials = {
        item["content"] for item in doc.get("added_tokens", []) if item.get("special")
    }
    records, parents = [], defaultdict(list)
    for rank, merge in enumerate(model.get("merges", [])):
        left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
        output = left + right
        if output not in vocab or output in specials:
            continue
        if not all(english_piece(piece) for piece in (left, right, output)):
            continue
        records.append((rank, left, right, output))
        parents[output].append((rank, left, right))
    return records, parents


def token_frequency(
    tokenizer: Tokenizer, texts: list[str], specials: set[str]
) -> Counter:
    counts = Counter()
    for offset in range(0, len(texts), 256):
        encodings = tokenizer.encode_batch(
            texts[offset : offset + 256], add_special_tokens=False
        )
        for encoding in encodings:
            counts.update(token for token in encoding.tokens if token not in specials)
    return counts


def closures_and_order(
    vocab: dict,
    records: list[tuple[int, str, str, str]],
    parents: dict,
    frequencies: Counter,
) -> tuple[list[tuple[str, frozenset[str], float]], dict[str, frozenset[str]]]:
    memo: dict[tuple[str, int], frozenset[str] | None] = {}

    def closure(token: str, before_rank: int) -> frozenset[str] | None:
        if token in BASE_TOKENS:
            return frozenset()
        key = (token, before_rank)
        if key in memo:
            return memo[key]
        if not english_piece(token):
            memo[key] = None
            return None
        for rank, left, right in parents.get(token, []):
            if rank >= before_rank:
                continue
            left_closure = closure(left, rank)
            if left_closure is None:
                continue
            right_closure = closure(right, rank)
            if right_closure is None:
                continue
            result = left_closure | right_closure | {token}
            memo[key] = result
            return result
        memo[key] = None
        return None

    candidates: dict[str, frozenset[str]] = {}
    ranked = []
    last_rank = max((rank for rank, _, _, _ in records), default=-1) + 1
    for token, count in frequencies.items():
        if count <= 0 or token in BASE_TOKENS or token not in vocab:
            continue
        closure_set = closure(token, last_rank)
        if closure_set:
            candidates[token] = closure_set
            gain = sum(frequencies[piece] for piece in closure_set)
            ranked.append((token, closure_set, gain / len(closure_set)))
    ranked.sort(
        key=lambda item: (
            -item[2],
            -sum(frequencies[p] for p in item[1]),
            vocab[item[0]],
        )
    )
    return ranked, candidates


def fill_from_merges(
    selected: set[str],
    target: int,
    records: list[tuple[int, str, str, str]],
    frequencies: Counter,
) -> None:
    children: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    heap: list[tuple[int, int, str, str, str]] = []

    def offer(record: tuple[int, str, str, str]) -> None:
        rank, left, right, output = record
        if output not in selected and left in selected and right in selected:
            heapq.heappush(heap, (-frequencies[output], rank, output, left, right))

    for record in records:
        _, left, right, _ = record
        children[left].append(record)
        if right != left:
            children[right].append(record)
        offer(record)
    while len(selected) < target and heap:
        _, _, output, _, _ = heapq.heappop(heap)
        if output in selected:
            continue
        selected.add(output)
        for record in children.get(output, []):
            offer(record)
    if len(selected) != target:
        raise ValueError(
            f"could not fill closed vocabulary: {len(selected)} != {target}"
        )


def select_closed(
    vocab: dict,
    records: list[tuple[int, str, str, str]],
    parents: dict,
    frequencies: Counter,
    target: int,
) -> tuple[set[str], dict]:
    if not BASE_TOKENS <= vocab.keys():
        raise ValueError("teacher is missing byte alphabet")
    if set(CONTROLS) & vocab.keys():
        raise ValueError("teacher vocab collides with T64 controls")
    _, closures = closures_and_order(vocab, records, parents, frequencies)
    selected = set(BASE_TOKENS)
    ranked_tokens = sorted(
        closures, key=lambda token: (-frequencies[token], vocab[token])
    )
    accepted = 0
    coverage_gain = 0
    for token in ranked_tokens:
        if token in selected:
            continue
        delta = closures[token] - selected
        if not delta or len(selected) + len(delta) > target:
            continue
        # Gain is observed teacher-token occurrences; add its entire merge ancestry atomically.
        selected.update(delta)
        accepted += 1
        coverage_gain += frequencies[token]
        if len(selected) == target:
            break
    if len(selected) < target:
        before_fill = len(selected)
        fill_from_merges(selected, target, records, frequencies)
        fill_count = len(selected) - before_fill
    else:
        fill_count = 0
    return selected, {
        "observed_candidates": len(closures),
        "accepted_coverage_closures": accepted,
        "coverage_gain_teacher_token_occurrences": coverage_gain,
        "selected_piece_occurrences": sum(frequencies[piece] for piece in selected),
        "zero_or_unobserved_fill_tokens": fill_count,
        "selected_observed_piece_types": sum(
            frequencies[piece] > 0 for piece in selected - BASE_TOKENS
        ),
    }


def closure_doc(
    source_doc: dict,
    selected: set[str],
    records: list[tuple[int, str, str, str]],
    model_size: int,
    extra_records: list[tuple[int, str, str, str]] | None = None,
    teacher_core: set[str] | None = None,
) -> dict:
    doc = json.loads(json.dumps(source_doc))
    source_vocab = source_doc["model"]["vocab"]
    if teacher_core is None:
        ordered_tokens = sorted(selected, key=source_vocab.__getitem__)
        merges = [
            [left, right]
            for _, left, right, output in records
            if left in selected and right in selected and output in selected
        ]
    else:
        core_source_merges = [
            [left, right]
            for _, left, right, output in records
            if output in teacher_core and left in teacher_core and right in teacher_core
        ]
        corpus_merges = [
            [left, right]
            for _, left, right, output in (extra_records or [])
            if output in selected - teacher_core
            and left in selected
            and right in selected
        ]
        ordered_tokens = sorted(teacher_core, key=source_vocab.__getitem__)
        ordered_tokens.extend(
            sorted(selected - teacher_core, key=lambda token: token.encode("utf-8"))
        )
        merges = core_source_merges + corpus_merges
    if len(ordered_tokens) + len(CONTROLS) != model_size:
        raise ValueError(
            f"vocab has {len(ordered_tokens) + len(CONTROLS)} != {model_size}"
        )
    vocab = {token: index for index, token in enumerate(CONTROLS)}
    for token in ordered_tokens:
        vocab[token] = len(vocab)
    doc["normalizer"] = (
        None  # all evaluated inputs are NFKD-to-ASCII; NFC is identity here.
    )
    doc["post_processor"] = None
    doc["added_tokens"] = [
        {
            "id": index,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for index, token in enumerate(CONTROLS)
    ]
    model = doc["model"]
    model["vocab"] = vocab
    model["merges"] = merges
    model["unk_token"] = None
    for merge in merges:
        if (
            merge[0] not in vocab
            or merge[1] not in vocab
            or merge[0] + merge[1] not in vocab
        ):
            raise ValueError(f"merge not closed: {merge!r}")
    tokenizer = Tokenizer.from_str(json.dumps(doc, ensure_ascii=False))
    if tokenizer.get_vocab_size() != model_size:
        raise ValueError(
            f"tokenizers reports vocab {tokenizer.get_vocab_size()} != {model_size}"
        )
    return doc


def build_corpus_bpe(
    texts: list[str], source_tokenizer: Tokenizer
) -> tuple[dict, Tokenizer]:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = source_tokenizer.pre_tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=max(SIZES),
        min_frequency=2,
        show_progress=False,
        special_tokens=[
            AddedToken(token, special=True, normalized=False) for token in CONTROLS
        ],
        initial_alphabet=sorted(BASE_TOKENS),
    )
    tokenizer.train_from_iterator(texts, trainer)
    doc = json.loads(tokenizer.to_str())
    if len(doc["model"]["vocab"]) != max(SIZES):
        raise ValueError(
            f"corpus BPE trained {len(doc['model']['vocab'])} != {max(SIZES)}"
        )
    return doc, tokenizer


def hybrid_select(
    core: set[str],
    teacher_vocab: dict,
    corpus_doc: dict,
    corpus_freq: Counter,
    model_size: int,
    teacher_records: list[tuple[int, str, str, str]],
) -> tuple[set[str], dict]:
    target = model_size  # caller supplies model-vocab size, excluding added controls
    selected = set(core)
    remaining = target - len(selected)
    if remaining <= 0:
        return selected, {"corpus_bpe_extra_tokens": 0, "corpus_bpe_observed_gain": 0}
    corpus_records, corpus_parents = source_parts(corpus_doc)
    corpus_vocab = corpus_doc["model"]["vocab"]
    ranked, _ = closures_and_order(
        corpus_vocab, corpus_records, corpus_parents, corpus_freq
    )
    added, gain = 0, 0
    for token, closure_set, _ in ranked:
        delta = closure_set - selected
        if not delta or len(delta) > remaining:
            continue
        # The hybrid reserves its final 20% of merge slots for corpus-BPE candidates.
        selected.update(delta)
        remaining -= len(delta)
        added += len(delta)
        gain += sum(corpus_freq[piece] for piece in delta)
        if remaining == 0:
            break
    if remaining:
        before_fill = len(selected)
        fill_from_merges(selected, target, corpus_records, corpus_freq)
        added += len(selected) - before_fill
    return selected, {
        "corpus_bpe_extra_tokens": added,
        "corpus_bpe_observed_gain": gain,
    }


def write_tokenizer(doc: dict, path: Path) -> tuple[Tokenizer, str]:
    atomic_json(path, doc, private=True)
    tokenizer = Tokenizer.from_file(str(path))
    return tokenizer, sha256(path)


def encoding_spans(
    tokenizer: Tokenizer, texts: list[str]
) -> tuple[list[list[tuple[int, int]]], dict]:
    spans = small.spans(tokenizer, texts)
    if any(span is None for span in spans):
        raise ValueError("tokenizer was not byte-exact on normalized ASCII inputs")
    total_tokens = sum(len(span) for span in spans)
    total_bytes = sum(len(text.encode("utf-8")) for text in texts)
    if not texts:
        raise ValueError("empty text set")
    return spans, {
        "answers": len(texts),
        "tok_per_answer": total_tokens / len(texts),
        "bytes_per_token": total_bytes / total_tokens,
    }


def evaluate(
    label: str,
    kind: str,
    vocab_size: int,
    path: Path,
    digest: str,
    tokenizer: Tokenizer,
    teachers: dict[str, Tokenizer],
    teacher_spans: dict,
    textsets: dict[str, list[str]],
    heldout: list[str],
    metadata: dict | None = None,
) -> dict:
    row = {
        "student": label,
        "kind": kind,
        "vocab": vocab_size,
        "sha256": digest,
        "path": str(path),
        "text": {},
        "kd": {},
    }
    if metadata:
        row["build"] = metadata
    student_spans = {}
    for name, texts in textsets.items():
        spans, text_metrics = encoding_spans(tokenizer, texts)
        student_spans[name] = spans
        row["text"][name] = text_metrics
    row["tok_per_answer_heldout"] = sum(
        len(tokenizer.encode(answer, add_special_tokens=False).ids)
        for answer in heldout
    ) / len(heldout)
    for teacher_name in teachers:
        row["kd"][teacher_name] = {
            name: small.coverage(
                student_spans[name], teacher_spans[(teacher_name, name)]
            )
            for name in textsets
        }
    return row


def fit_mix_2k(
    train: list[str], fit_corpus: list[str], out_dir: Path
) -> tuple[Path, Tokenizer, str]:
    path = out_dir / "baseline/mix-2048/tokenizer.json"
    doc = fit(
        fit_corpus + train, 2048, json.loads(E.P1_PATH.read_text(encoding="utf-8"))
    )
    tokenizer, digest = write_tokenizer(doc, path)
    return path, tokenizer, digest


def make_markdown(report: dict) -> str:
    lines = [
        "# TOKENIZER_MATCH_V1",
        "",
        "CPU-only, normalized NFKD-to-ASCII assistant answers; no model training or GPU work.",
        "Primary = rank observed teacher tokens by corpus occurrence gain, then add each merge ancestry atomically (never truncate closure). Hybrid = 80% teacher-closed core plus 20% corpus-BPE merge candidates, then measure boundary effects.",
        "All 256 byte bases remain, so printable ASCII symbols and Markdown/HTML syntax are fully representable; recurring longer pieces are corpus-selected.",
        "Corpus/panel and KD spans reuse `small_vocab_v1.py`; mix-2K uses its `fit_v3 + train answers`, P1 envelope, `min_frequency=2`, byte-alphabet recipe.",
        "",
        "| Teacher | V | Best | Soft | Short | Boundary | tok/answer | Mix soft | Closed-teacher soft |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_key = {(row["teacher"], row["vocab"]): row for row in report["best"]}
    baseline = {
        (row["teacher"], row["vocab"], row["kind"]): row
        for row in report["baseline_comparisons"]
    }
    for teacher in TEACHERS:
        for size in SIZES:
            best = by_key[(teacher, size)]
            own = best["kd"][teacher]["chat1m5k"]
            mix = (
                baseline[(teacher, size, "mix")]["soft"]
                if (teacher, size, "mix") in baseline
                else None
            )
            legacy = baseline.get((teacher, size, "legacy-closure"), {}).get("soft")
            legacy_text = f"{legacy:.1%}" if legacy is not None else "—"
            lines.append(
                f"| {teacher} | {size} | {best['kind']} | {own['soft']:.1%} | {own['short_teacher']:.1%} | "
                f"{own['teacher_boundaries_in_student']:.1%} | {best['text']['chat1m5k']['tok_per_answer']:.2f} | "
                f"{mix:.1%}"
                if mix is not None
                else f"| {teacher} | {size} | {best['kind']} | {own['soft']:.1%} | {own['short_teacher']:.1%} | "
                f"{own['teacher_boundaries_in_student']:.1%} | {best['text']['chat1m5k']['tok_per_answer']:.2f} | —"
            )
            # Patch the row tail so the table has the legacy column as well.
            lines[-1] += f" | {legacy_text} |"
    old = report["historical_closure_reference"]
    historical_line = "; ".join(
        f"{teacher} T4/T8 {old[teacher][4096]['soft']:.1%}/{old[teacher][8192]['soft']:.1%} soft, "
        f"{old[teacher][4096]['tok_per_answer']:.2f}/{old[teacher][8192]['tok_per_answer']:.2f} tok/answer"
        for teacher in ("Nemotron", "Ling")
    )
    lines.extend(
        [
            "",
            "Baselines use fresh 2K mix, reused 4K/8K mix fits (8K SHA checked against frozen 27ac228a), and frequency-ordered closed teacher vocabularies at 2K/4K/8K; the 4K/8K rows are the T4/T8 comparison.",
            f"Earlier T4/T8 reference: {historical_line} (SMALL_VOCAB_V1.json); this run refits on the current 21,003-answer training split.",
            "Full panel391/chat1m5k soft, short-skip, boundary and token-count metrics, source/data hashes, and artifact paths are in `TOKENIZER_MATCH_V1.json`; tokenizer files are private under `/Volumes/NVM/Tensor64-Private/working/tok-match/`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(out_dir: Path) -> dict:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    train, heldout, sample, panel, fit_corpus = load_corpus()
    textsets = {"panel391": panel, "chat1m5k": sample}
    print(
        f"loaded train={len(train)} heldout={len(heldout)} panel={len(panel)} sample={len(sample)} fit={len(fit_corpus)}",
        flush=True,
    )

    teacher_docs, teacher_toks, teacher_spans, teacher_freqs, teacher_specs = (
        {},
        {},
        {},
        {},
        {},
    )
    for name, path in TEACHERS.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["model"]["type"] != "BPE":
            raise ValueError(f"{name} is not BPE")
        tok = Tokenizer.from_file(str(path))
        ascii_probe = "A\t\n\r !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        normalizer = tok.normalizer
        normalized = (
            normalizer.normalize_str(ascii_probe) if normalizer else ascii_probe
        )
        if normalized != ascii_probe:
            raise ValueError(f"{name} normalizer is not identity on target ASCII")
        special = {
            item["content"]
            for item in doc.get("added_tokens", [])
            if item.get("special")
        }
        records, parents = source_parts(doc)
        teacher_docs[name], teacher_toks[name] = doc, tok
        teacher_specs[name] = {
            "specials": special,
            "records": records,
            "parents": parents,
        }
        teacher_freqs[name] = token_frequency(tok, train, special)
        for split, texts in textsets.items():
            spans, _ = encoding_spans(tok, texts)
            teacher_spans[(name, split)] = spans
        print(
            f"loaded {name} vocab={len(doc['model']['vocab'])} merge={len(doc['model'].get('merges', []))} observed={len(teacher_freqs[name])}",
            flush=True,
        )

    rows = []
    mix_paths = dict(MIX_FILES)
    mix_paths[2048] = None
    for size in (4096, 8192):
        path = mix_paths[size]
        if path is None or not path.is_file():
            raise FileNotFoundError(f"missing reusable mix fit: {path}")
        if size == 8192 and sha256(path) != sha256(small.FROZEN8K):
            raise ValueError("reusable 8K mix does not reproduce frozen sha 27ac228a")
    mix_2k_path, mix_2k_tok, mix_2k_sha = fit_mix_2k(train, fit_corpus, out_dir)
    mix_2k_row = evaluate(
        "mix-2048",
        "mix",
        2048,
        mix_2k_path,
        mix_2k_sha,
        mix_2k_tok,
        teacher_toks,
        teacher_spans,
        textsets,
        heldout,
        {"recipe": "fit_v3 + train answers; P1; BPE min_frequency=2"},
    )
    rows.append(mix_2k_row)
    for size in (4096, 8192):
        path = mix_paths[size]
        tok = Tokenizer.from_file(str(path))
        row = evaluate(
            f"mix-{size}",
            "mix",
            size,
            path,
            sha256(path),
            tok,
            teacher_toks,
            teacher_spans,
            textsets,
            heldout,
            {
                "recipe": "reused small_vocab_v1 fit; 8K frozen sha verified"
                if size == 8192
                else "reused small_vocab_v1 fit"
            },
        )
        rows.append(row)
        print(
            f"mix {size} tokens/answer={row['text']['chat1m5k']['tok_per_answer']:.2f}",
            flush=True,
        )

    baseline_comparisons = []
    for row in rows:
        if row["kind"] == "mix":
            size = row["vocab"]
            for teacher in TEACHERS:
                if size == 2048 or size in (4096, 8192):
                    baseline_comparisons.append(
                        {
                            "teacher": teacher,
                            "vocab": size,
                            "kind": "mix",
                            "soft": row["kd"][teacher]["chat1m5k"]["soft"],
                            "short": row["kd"][teacher]["chat1m5k"]["short_teacher"],
                            "boundary": row["kd"][teacher]["chat1m5k"][
                                "teacher_boundaries_in_student"
                            ],
                            "tok_per_answer": row["text"]["chat1m5k"]["tok_per_answer"],
                        }
                    )

    for teacher, source_path in TEACHERS.items():
        doc, tok = teacher_docs[teacher], teacher_toks[teacher]
        records, parents = (
            teacher_specs[teacher]["records"],
            teacher_specs[teacher]["parents"],
        )
        freq = teacher_freqs[teacher]
        vocab = doc["model"]["vocab"]
        for size in SIZES:
            stats = {}
            legacy_doc, _ = build_teacher_closure(
                source_path, train, size, teacher_tok=tok, freq=freq, stats=stats
            )
            legacy_path = out_dir / f"baseline/legacy-{teacher}-{size}/tokenizer.json"
            legacy_tok, digest = write_tokenizer(legacy_doc, legacy_path)
            legacy_row = evaluate(
                f"legacy-{teacher}-{size}",
                "legacy-closure",
                size,
                legacy_path,
                digest,
                legacy_tok,
                teacher_toks,
                teacher_spans,
                textsets,
                heldout,
                stats,
            )
            rows.append(legacy_row)
            baseline_comparisons.append(
                {
                    "teacher": teacher,
                    "vocab": size,
                    "kind": "legacy-closure",
                    "soft": legacy_row["kd"][teacher]["chat1m5k"]["soft"],
                    "short": legacy_row["kd"][teacher]["chat1m5k"]["short_teacher"],
                    "boundary": legacy_row["kd"][teacher]["chat1m5k"][
                        "teacher_boundaries_in_student"
                    ],
                    "tok_per_answer": legacy_row["text"]["chat1m5k"]["tok_per_answer"],
                }
            )
            print(
                f"legacy {teacher} {size} soft={legacy_row['kd'][teacher]['chat1m5k']['soft']:.3%}",
                flush=True,
            )

        corpus_doc, corpus_tok = build_corpus_bpe(train, tok)
        corpus_specials = {
            item["content"]
            for item in corpus_doc.get("added_tokens", [])
            if item.get("special")
        }
        corpus_freq = token_frequency(corpus_tok, train, corpus_specials)
        for size in SIZES:
            target_model = size - len(CONTROLS)
            primary_selected, selection_stats = select_closed(
                vocab,
                records,
                parents,
                freq,
                target_model,
            )
            primary_doc = closure_doc(doc, primary_selected, records, size)
            primary_path = out_dir / f"primary/{teacher}/{size}/tokenizer.json"
            primary_tok, digest = write_tokenizer(primary_doc, primary_path)
            primary_row = evaluate(
                f"primary-{teacher}-{size}",
                "teacher-coverage",
                size,
                primary_path,
                digest,
                primary_tok,
                teacher_toks,
                teacher_spans,
                textsets,
                heldout,
                selection_stats,
            )
            rows.append(primary_row)

            core_extra_slots = target_model - len(BASE_TOKENS)
            core_size = len(BASE_TOKENS) + math.floor(core_extra_slots * 0.8)
            core_selected, core_stats = select_closed(
                vocab, records, parents, freq, core_size
            )
            hybrid_selected, hybrid_stats = hybrid_select(
                core_selected,
                vocab,
                corpus_doc,
                corpus_freq,
                target_model,
                records,
            )
            hybrid_doc = closure_doc(
                doc,
                hybrid_selected,
                records,
                size,
                extra_records=source_parts(corpus_doc)[0],
                teacher_core=core_selected,
            )
            hybrid_path = out_dir / f"hybrid/{teacher}/{size}/tokenizer.json"
            hybrid_tok, hybrid_sha = write_tokenizer(hybrid_doc, hybrid_path)
            hybrid_row = evaluate(
                f"hybrid-{teacher}-{size}",
                "teacher-plus-corpus-bpe",
                size,
                hybrid_path,
                hybrid_sha,
                hybrid_tok,
                teacher_toks,
                teacher_spans,
                textsets,
                heldout,
                {"teacher_core": core_stats, **hybrid_stats},
            )
            rows.append(hybrid_row)
            print(
                f"{teacher} {size}: teacher={primary_row['kd'][teacher]['chat1m5k']['soft']:.3%} "
                f"hybrid={hybrid_row['kd'][teacher]['chat1m5k']['soft']:.3%} "
                f"tokens={primary_row['text']['chat1m5k']['tok_per_answer']:.2f}/{hybrid_row['text']['chat1m5k']['tok_per_answer']:.2f}",
                flush=True,
            )

    best = []
    for teacher in TEACHERS:
        for size in SIZES:
            candidate_names = {
                f"primary-{teacher}-{size}",
                f"hybrid-{teacher}-{size}",
                f"legacy-{teacher}-{size}",
            }
            candidates = [row for row in rows if row["student"] in candidate_names]
            winner = max(
                candidates,
                key=lambda row: (
                    row["kd"][teacher]["chat1m5k"]["soft"],
                    -row["kd"][teacher]["chat1m5k"]["short_teacher"],
                    row["kd"][teacher]["chat1m5k"]["teacher_boundaries_in_student"],
                    -row["text"]["chat1m5k"]["tok_per_answer"],
                    row["kind"] == "teacher-coverage",
                ),
            )
            best_path = out_dir / f"best/{teacher}/{size}/tokenizer.json"
            best_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            winner_path = Path(winner["path"])
            with winner_path.open("rb") as src, best_path.open("wb") as dst:
                dst.write(src.read())
            best_path.chmod(0o600)
            winner["teacher"] = teacher
            winner["best_path"] = str(best_path)
            best.append(winner)

    historical_metrics = json.loads(
        Path(__file__).with_name("SMALL_VOCAB_V1.json").read_text(encoding="utf-8")
    )
    historical_closures = {}
    for teacher in ("Nemotron", "Ling"):
        historical_closures[teacher] = {}
        for suffix, size in (("T4", 4096), ("T8", 8192)):
            old_row = next(
                row
                for row in historical_metrics["rows"]
                if row["student"] == f"{teacher}-{suffix}"
            )
            historical_closures[teacher][size] = {
                "soft": old_row["kd"][teacher]["chat1m5k"]["soft"],
                "short": old_row["kd"][teacher]["chat1m5k"]["short_teacher"],
                "boundary": old_row["kd"][teacher]["chat1m5k"][
                    "teacher_boundaries_in_student"
                ],
                "tok_per_answer": old_row["text"]["chat1m5k"]["tok_per_answer"],
            }
    result = {
        "schema": "t64-tokenizer-match-v1",
        "cpu_only": True,
        "model_training": False,
        "tokenizer_fitting_cpu": True,
        "teachers": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in TEACHERS.items()
        },
        "data": {
            "records": str(RECORDS),
            "records_sha256": sha256(RECORDS),
            "train_answers": len(train),
            "heldout_answers": len(heldout),
            "chat1m5k_answers": len(sample),
            "panel_answers": len(panel),
            "panel_sha256": sha256(PANEL),
            "fit_v3": str(FIT_V3_PATH),
            "fit_v3_sha256": sha256(FIT_V3_PATH),
        },
        "method": {
            "primary": "teacher byte-level BPE vocabulary; rank teacher tokens by observed target-corpus occurrence gain; add complete merge ancestry atomically, never truncate; retain T64 controls and all 256 byte bases",
            "hybrid": "80% teacher-closed core; final 20% selected from corpus BPE trained on the normalized target answers with the teacher pre-tokenizer; appended corpus merges measured for boundary loss",
            "metrics": "small_vocab_v1.py spans/coverage: soft iff teacher starts at student start and ends >= student end; short iff teacher starts there and ends before student end; boundary=teacher boundaries also student boundaries",
            "symbol_coverage": "all 256 byte bases retained; ASCII symbols and Markdown/HTML remain representable",
            "sizes": list(SIZES),
        },
        "rows": rows,
        "best": best,
        "baseline_comparisons": baseline_comparisons,
        "historical_closure_reference": historical_closures,
        "historical_closure_source": "SMALL_VOCAB_V1.json (prior t-train.20 T4/T8 rows)",
        "historical_mix_reference": {
            "Nemotron": {"4K": 0.7801, "8K": 0.8797},
            "Ling": {"4K": 0.7677, "8K": 0.8680},
            "source": "SMALL_VOCAB_V1.json (chat1m5k; mix fit)",
        },
        "elapsed_seconds": round(time.time() - started, 2),
    }
    report_path = Path(__file__).with_name("TOKENIZER_MATCH_V1.json")
    atomic_json(report_path, result)
    md_path = Path(__file__).with_name("TOKENIZER_MATCH_V1.md")
    md_path.write_text(make_markdown(result), encoding="utf-8")
    print(
        f"wrote {report_path} and {md_path}; elapsed={result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result


def verify_best(out_dir: Path) -> None:
    report_path = Path(__file__).with_name("TOKENIZER_MATCH_V1.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "t64-tokenizer-match-v1" or not report.get("cpu_only"):
        raise ValueError("report schema/CPU-only assertion failed")
    if len(report.get("best", [])) != len(TEACHERS) * len(SIZES):
        raise ValueError("best tokenizer matrix is incomplete")
    _train, _heldout, sample, panel, _fit_corpus = load_corpus()
    textsets = {"panel391": panel, "chat1m5k": sample}
    teacher_toks = {
        name: Tokenizer.from_file(str(path)) for name, path in TEACHERS.items()
    }
    teacher_spans = {
        (name, split): small.spans(tok, texts)
        for name, tok in teacher_toks.items()
        for split, texts in textsets.items()
    }
    baselines = {
        (row["teacher"], row["vocab"], row["kind"]): row
        for row in report["baseline_comparisons"]
    }
    seen = set()
    for row in report["best"]:
        teacher, size = row["teacher"], row["vocab"]
        key = (teacher, size)
        if key in seen or teacher not in TEACHERS or size not in SIZES:
            raise ValueError(f"invalid/duplicate best row: {key}")
        seen.add(key)
        path = Path(row["best_path"])
        if not path.is_relative_to(out_dir / "best") or sha256(path) != row["sha256"]:
            raise ValueError(f"best artifact path/digest mismatch: {path}")
        tokenizer = Tokenizer.from_file(str(path))
        if tokenizer.get_vocab_size() != size:
            raise ValueError(f"{key} tokenizer vocab size mismatch")
        vocab = tokenizer.get_vocab()
        if not BASE_TOKENS <= vocab.keys():
            raise ValueError(f"{key} missing byte alphabet")
        if any(vocab.get(token) != index for index, token in enumerate(CONTROLS)):
            raise ValueError(f"{key} T64 control ids mismatch")
        doc = json.loads(path.read_text(encoding="utf-8"))
        model_vocab = doc["model"]["vocab"]
        for left, right in doc["model"]["merges"]:
            if (
                left not in model_vocab
                or right not in model_vocab
                or left + right not in model_vocab
            ):
                raise ValueError(f"{key} has a non-closed merge")
        if row["kind"] != "teacher-plus-corpus-bpe":
            teacher_vocab = set(
                json.loads(TEACHERS[teacher].read_text(encoding="utf-8"))["model"][
                    "vocab"
                ]
            )
            if set(model_vocab) - set(CONTROLS) - teacher_vocab:
                raise ValueError(f"{key} contains non-teacher model pieces")
        student_spans = {}
        for split, texts in textsets.items():
            spans, metrics = encoding_spans(tokenizer, texts)
            student_spans[split] = spans
            expected_text = row["text"][split]
            for field in ("tok_per_answer", "bytes_per_token"):
                if not math.isclose(
                    metrics[field], expected_text[field], rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"{key} {split} {field} mismatch")
            for target in TEACHERS:
                actual = small.coverage(spans, teacher_spans[(target, split)])
                expected = row["kd"][target][split]
                for field in (
                    "soft",
                    "short_teacher",
                    "inside_teacher_token",
                    "teacher_boundaries_in_student",
                ):
                    if not math.isclose(
                        actual[field], expected[field], rel_tol=0, abs_tol=1e-12
                    ):
                        raise ValueError(f"{key} {target}/{split} {field} mismatch")
                if not math.isclose(
                    actual["soft"]
                    + actual["short_teacher"]
                    + actual["inside_teacher_token"],
                    1.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        f"{key} {target}/{split} KD shares do not sum to 1"
                    )
        baseline = baselines[(teacher, size, "mix")]
        if row["kd"][teacher]["chat1m5k"]["soft"] + 1e-12 < baseline["soft"]:
            raise ValueError(f"{key} fails same-size mix soft-share baseline")
    print(
        f"PASS: best={len(seen)} spans={len(seen) * len(TEACHERS) * len(textsets)} mix_baselines_beaten={len(seen)}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_best(args.out_dir)
    else:
        run(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
