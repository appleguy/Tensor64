#!/usr/bin/env python3
"""Score fixed byte windows in bits per UTF-8 byte for a T64-CS checkpoint."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import bf16_autocast, build_model

LN2 = math.log(2.0)
SCHEMA = "t64-tokenizer-cmp-bpb-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_checkpoint(path: Path, tokenizer, device):
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("arch") != "t64cs_hybrid" or not isinstance(ck.get("arch_config"), dict):
        raise ValueError("checkpoint is not a Tensor64 CS Hybrid model")
    config = ck["arch_config"]
    if config.get("vocab_size") != tokenizer.get_vocab_size(with_added_tokens=True):
        raise ValueError("checkpoint output vocabulary does not match tokenizer")
    apply_qat_bits(int(ck.get("qat_bits", 4)))
    model = build_model(config)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled", False)))
    model.to(device).eval()
    return model, {"step": ck.get("step"), "qat_enabled": bool(ck.get("qat_enabled", False)),
                   "qat_bits": int(ck.get("qat_bits", 4)), "arch_config": config}


def encode_pieces(tokenizer, pieces, special_suffix=()):
    ids = []
    for piece in pieces:
        # Pieces already use ByteLevel's visible byte alphabet. Calling encode
        # would apply the ByteLevel pre-tokenizer again and double-encode it.
        ids.extend(int(token.id) for token in tokenizer.model.tokenize(piece))
    for token in special_suffix:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"tokenizer lacks special token {token}")
        ids.append(token_id)
    return ids


def _device_tensor(values, device):
    return torch.tensor([values], dtype=torch.long, device=device)


@torch.inference_mode()
def _nll_for_batch(model, xs, ys, lefts, device):
    x = torch.as_tensor(xs, dtype=torch.long, device=device)
    y = torch.as_tensor(ys, dtype=torch.long, device=device)
    left = torch.as_tensor(lefts, dtype=torch.long, device=device)
    with bf16_autocast(device):
        result = model(x, left_ctx=left)
    logits = result[0] if isinstance(result, tuple) else result
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                           y.reshape(-1), ignore_index=-100, reduction="sum").item(), int((y != -100).sum())


def _score_val_family(model, rows, tokenizer, device, source_mode: bool, batch_size: int):
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    left_width = max(1, int(getattr(model, "config", None).engram_v2.get("orders", [2, 3])[-1] - 1)
                     if getattr(model, "config", None) and getattr(model.config, "engram_v2", None) else 2)
    max_len = int(model.cfg.max_seq_len if hasattr(model, "cfg") else 512)
    total_nll = total_tokens = total_bytes = total_windows = 0
    for first in range(0, len(rows), batch_size):
        chunk = rows[first:first + batch_size]
        xs, ys, lefts = [], [], []
        chunk_bytes = chunk_tokens = 0
        for row in chunk:
            if source_mode:
                x = [int(v) for v in row["source_x_ids"]]
                y = [int(v) for v in row["source_y_ids"]]
                left = [int(v) for v in row["source_left_context_ids"]]
                if len(x) != len(y):
                    raise ValueError("source x/y geometry mismatch")
                chunk_bytes += int(row["utf8_bytes"])
                chunk_tokens += sum(v != -100 for v in y)
            else:
                ctx_ids = encode_pieces(tokenizer, row["context_pieces"])
                target_ids = encode_pieces(tokenizer, row["content_pieces"], row.get("special_suffix", []))
                if not target_ids:
                    continue
                if len(target_ids) > max_len:
                    raise ValueError("re-encoded validation window exceeds checkpoint context length")
                if not ctx_ids:
                    ctx_ids = [tokenizer.token_to_id("<|endoftext|>")]
                x = [ctx_ids[-1]] + target_ids[:-1]
                left = [vocab] * left_width
                prior = ctx_ids[-(left_width + 1):-1]
                if prior:
                    left[-len(prior):] = prior
                y = target_ids
                chunk_bytes += int(row["utf8_bytes"])
                chunk_tokens += len(target_ids)
            if len(x) > max_len:
                raise ValueError("validation input exceeds checkpoint context length")
            xs.append(x); ys.append(y); lefts.append(left)
        if not xs:
            continue
        width = max(map(len, xs))
        x_pad, y_pad = [], []
        for x, y in zip(xs, ys):
            x_pad.append(x + [tokenizer.token_to_id("<|endoftext|>")] * (width - len(x)))
            y_pad.append(y + [-100] * (width - len(y)))
        nll, count = _nll_for_batch(model, x_pad, y_pad, lefts, device)
        total_nll += nll; total_tokens += count; total_bytes += chunk_bytes
        total_windows += len(xs)
    return {"windows": total_windows, "target_utf8_bytes": total_bytes,
            "target_tokens": total_tokens, "nll_nats": total_nll,
            "nll_nats_per_token": total_nll / max(1, total_tokens),
            "bits_per_byte": total_nll / max(1, total_bytes) / LN2,
            "bytes_per_target_token": total_bytes / max(1, total_tokens)}


@torch.inference_mode()
def _score_g1_documents(model, rows, tokenizer, device):
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    max_len = int(model.cfg.max_seq_len if hasattr(model, "cfg") else 512)
    left_width = 2
    total_nll = total_tokens = total_bytes = 0
    for row in rows:
        target = encode_pieces(tokenizer, row["content_pieces"], ["<|endoftext|>"])
        if not target:
            continue
        initial_context = [tokenizer.token_to_id("<|endoftext|>")]
        segment_width = min(max(1, max_len // 2), 256)
        for start in range(0, len(target), segment_width):
            seg = target[start:start + segment_width]
            history = initial_context + target[:start]
            context_count = min(len(history), max_len - len(seg) + 1)
            context = history[-context_count:]
            prior_stop = len(history) - context_count
            prior = history[max(0, prior_stop - left_width):prior_stop]
            left = [vocab] * left_width
            if prior:
                left[-len(prior):] = prior
            sequence = context + seg
            x = sequence[:-1]
            y = [-100] * (len(context) - 1) + seg
            nll, count = _nll_for_batch(model, [x], [y], [left], device)
            total_nll += nll; total_tokens += count
        total_bytes += int(row["utf8_bytes"])
    return {"documents": len(rows), "target_utf8_bytes": total_bytes,
            "target_tokens": total_tokens, "nll_nats": total_nll,
            "nll_nats_per_token": total_nll / max(1, total_tokens),
            "bits_per_byte": total_nll / max(1, total_bytes) / LN2,
            "bytes_per_target_token": total_bytes / max(1, total_tokens)}


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _piece_bytes(pieces):
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs); extra = 0
    for value in range(256):
        if value not in bs:
            bs.append(value); cs.append(256 + extra); extra += 1
    to_byte = {chr(char): byte for byte, char in zip(bs, cs)}
    try:
        return bytes(to_byte[ch] for piece in pieces for ch in piece)
    except KeyError as exc:
        raise ValueError("sample contains a non-ByteLevel symbol") from exc


def validate_sample_rows(rows, tokenizer, tokenizer_sha):
    name = ("frozen8k" if tokenizer_sha == "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
            else {8192: "08k", 12288: "12k", 16384: "16k"}.get(tokenizer.get_vocab_size(with_added_tokens=True)))
    if name is None:
        raise ValueError("sample does not describe the requested tokenizer vocabulary")
    for row in rows:
        raw = base64.b64decode(row["utf8_bytes_b64"], validate=True)
        if (len(raw) != int(row["utf8_bytes"])
                or hashlib.sha256(raw).hexdigest() != row["utf8_bytes_sha256"]
                or raw != _piece_bytes(row["content_pieces"])):
            raise ValueError("fixed evaluation sample byte identity check failed")
        if name == "frozen8k" and "source_y_ids" in row:
            n_tokens = sum(int(value) != -100 for value in row["source_y_ids"])
        else:
            suffix = list(row.get("special_suffix", []))
            if row.get("append_eos"):
                suffix.append("<|endoftext|>")
            n_tokens = len(encode_pieces(tokenizer, row["content_pieces"], suffix))
        expected = row.get("target_tokens_by_tokenizer", {}).get(name)
        if expected is None or int(expected) != n_tokens:
            raise ValueError("fixed evaluation sample token count differs from tokenizer")
    return name


def score(model, tokenizer, val_rows, g1_rows, device, batch_size=16, source_mode=False):
    val = {}
    for family in ("general", "simplewiki", "facts"):
        rows = [row for row in val_rows if row["family"] == family]
        val[family] = _score_val_family(model, rows, tokenizer, device, source_mode, batch_size)
    g1 = _score_g1_documents(model, g1_rows, tokenizer, device)
    return {"val_rescore": val, "g1_val": g1}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--val-windows", type=Path, required=True)
    ap.add_argument("--g1-windows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--val-rescore-reference", type=Path)
    args = ap.parse_args()
    if args.threads < 1 or args.threads > 8 or args.batch_size < 1:
        raise SystemExit("threads must be 1..8 and batch size must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, model_meta = _load_checkpoint(args.checkpoint, tokenizer, device)
    val_rows, g1_rows = _read_jsonl(args.val_windows), _read_jsonl(args.g1_windows)
    tokenizer_sha = sha256_file(args.tokenizer)
    tokenizer_sample_key = validate_sample_rows(val_rows + g1_rows, tokenizer, tokenizer_sha)
    source_mode = tokenizer_sample_key == "frozen8k"
    started = time.time()
    result = {"schema": SCHEMA, "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": sha256_file(args.checkpoint), "tokenizer": str(args.tokenizer),
              "tokenizer_sha256": sha256_file(args.tokenizer), "tokenizer_vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
              "evaluation_sample_tokenizer_key": tokenizer_sample_key,
              "model": model_meta, "source_window_ids_used_for_frozen8k": source_mode,
              "val_windows_sha256": sha256_file(args.val_windows), "g1_windows_sha256": sha256_file(args.g1_windows),
              "results": score(model, tokenizer, val_rows, g1_rows, device,
                               args.batch_size, source_mode), "seconds": round(time.time() - started, 2)}
    if args.val_rescore_reference:
        reference = json.loads(args.val_rescore_reference.read_text(encoding="utf-8"))
        if isinstance(reference, list):
            if len(reference) != 1:
                raise ValueError("val-rescore reference must contain exactly one run")
            reference = reference[0]
        diffs = {}
        for family, row in result["results"]["val_rescore"].items():
            key = "val_nll_" + family
            expected = reference.get(key)
            if expected is None:
                raise ValueError(f"val-rescore reference lacks {key}")
            diffs[family] = row["nll_nats_per_token"] - float(expected)
        result["val_rescore_reference"] = {"path": str(args.val_rescore_reference),
                                            "sha256": sha256_file(args.val_rescore_reference),
                                            "max_abs_nll_per_token_diff": max(map(abs, diffs.values())),
                                            "diff_by_family": diffs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    if args.out.exists() or tmp.exists():
        raise FileExistsError(args.out)
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
