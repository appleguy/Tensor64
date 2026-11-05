#!/usr/bin/env python3
"""Train a provisional G2-B byte-level BPE from a pinned TRAIN JSONL view.

Input rows are {role: "TRAIN", text: ..., sha256: ...}; the adapter from
SCO-873's final manifest must verify membership and original bytes first.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import tokenizers
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

CONTROLS = [f"<|t64_{name}|>" for name in (
    "bos", "eos", "eot", "pad", "system", "user", "assistant", "think_start", "think_end")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("role") != "TRAIN" or not isinstance(row.get("text"), str):
                raise ValueError(f"row {number}: expected TRAIN text")
            raw = row["text"].encode("utf-8", "strict")
            if row.get("sha256") != sha(raw):
                raise ValueError(f"row {number}: original-byte SHA mismatch")
            yield row["text"]


def build_from_iterator(texts, out, input_provenance, vocab_size=16384):
    if out.exists():
        raise FileExistsError(out)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
        special_tokens=[AddedToken(x, special=True, normalized=False) for x in CONTROLS])
    start = time.perf_counter()
    tok.train_from_iterator(texts, trainer)
    elapsed = time.perf_counter() - start
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(f"corpus produced {tok.get_vocab_size()} IDs, expected {vocab_size}")
    for i, special in enumerate(CONTROLS):
        if tok.token_to_id(special) != i:
            raise ValueError("control ID mismatch")
    # Ordinary user text containing a control spelling must not inject a role.
    tok.encode_special_tokens = True
    out.mkdir(parents=True)
    tokenizer_path = out / "tokenizer.json"
    tok.save(str(tokenizer_path), pretty=True)
    vocab = tok.get_vocab()
    byte_to_glyph = byte_alphabet()
    byte_ids = [vocab[byte_to_glyph[b]] for b in range(256)]
    idmap = {"status": "PROVISIONAL; bind with prereg R8", "controls": {
        name: {"id": i, "text": token} for i, (name, token) in enumerate(zip(
            ("bos", "eos", "eot", "pad", "system", "user", "assistant", "think_start", "think_end"), CONTROLS))},
        "byte_ids_by_value": byte_ids,
        "ordinary_text_policy": "encode_special_tokens=true; append control IDs explicitly",
        "markdown": "ordinary byte-level BPE text; no privileged markdown controls"}
    (out / "id_map.json").write_text(json.dumps(idmap, indent=2) + "\n")
    receipt = {"status": "UNCLEAN PROVISIONAL; not tokenizer of record", "input": input_provenance,
        "tokenizer_sha256": sha(tokenizer_path.read_bytes()), "vocab_size": vocab_size,
        "tokenizers_version": tokenizers.__version__, "platform": platform.platform(),
        "training_seconds": elapsed, "input_role": "TRAIN", "script_sha256": sha(Path(__file__).read_bytes())}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def build(path, out, vocab_size=16384):
    # Detect a changing view before publishing any artifact.
    before = file_sha(path)
    def checked():
        yield from records(path)
        if file_sha(path) != before:
            raise ValueError("input changed during training")
    return build_from_iterator(checked(), out, {"file_sha256": before}, vocab_size)


def byte_alphabet():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    glyphs = values[:]
    for b in range(256):
        if b not in values:
            values.append(b)
            glyphs.append(256 + len(glyphs) - 188)
    return dict(zip(values, map(chr, glyphs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.train_jsonl, args.output), indent=2))
