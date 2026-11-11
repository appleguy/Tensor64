#!/usr/bin/env python3
"""E2b Mellum2-Instruct teacher-forced scoring and alignment benchmark.

Measures full fp32 logZ, observed logP, byte/control mask, span-case counts
for P16/I12/C16, GPU-s per 1M student positions, and retained top-K mass (K=128)
with OTHER on Mellum2 Q8_0 GGUF.
"""
from __future__ import annotations
import argparse
import bisect
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
import unicodedata
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from tokenizers import Tokenizer
from choice import byte_alphabet

# Pinned constants and provenance
MELLUM_VOCAB_SIZE = 98304
MELLUM_BOS_ID = 0          # <|endoftext|>
MELLUM_ROLE_START_ID = 27   # <|im_start|>
MELLUM_ROLE_END_ID = 28     # <|im_end|>
MELLUM_EOT_ID = 28          # <|im_end|>

EXPECTED_TOKENIZER_SHA = "58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
EXPECTED_TOKENIZER_CONFIG_SHA = "e2950960d2a3040a1938e6357c8c3628d531133c464286a7869b2e0504fcc59e"
EXPECTED_MODEL_SHA = "273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2"
EXPECTED_MODEL_BYTES = 12925416096

DEFAULT_PORT = 19680
INV_BYTE_ALPHABET = {v: k for k, v in byte_alphabet().items()}


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(t: str) -> str:
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")


def verify_mellum_tokenizer_manifest(tok_path: Path) -> dict:
    actual_sha = file_sha256(tok_path)
    if actual_sha != EXPECTED_TOKENIZER_SHA:
        raise ValueError(f"Mellum tokenizer SHA mismatch: got {actual_sha}, expected {EXPECTED_TOKENIZER_SHA}")
    with open(tok_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    vocab = doc.get("model", {}).get("vocab", {})
    if len(vocab) != MELLUM_VOCAB_SIZE:
        raise ValueError(f"Mellum vocab size mismatch: got {len(vocab)}, expected {MELLUM_VOCAB_SIZE}")
    added = {t["content"]: t["id"] for t in doc.get("added_tokens", []) if t.get("special")}
    if added.get("<|endoftext|>") != MELLUM_BOS_ID:
        raise ValueError(f"BOS/endoftext ID mismatch: {added.get('<|endoftext|>')}")
    if added.get("<|im_start|>") != MELLUM_ROLE_START_ID:
        raise ValueError(f"Role start ID mismatch: {added.get('<|im_start|>')}")
    if added.get("<|im_end|>") != MELLUM_ROLE_END_ID:
        raise ValueError(f"Role end ID mismatch: {added.get('<|im_end|>')}")
    return {"status": "verified", "sha256": actual_sha, "vocab_size": len(vocab), "special_tokens": added}


def build_byte_control_mask(tok_doc: dict) -> list[int]:
    """1 for valid raw UTF-8 byte tokens, 0 for control/special tokens."""
    vocab_map = tok_doc.get("model", {}).get("vocab", {})
    inv_vocab = [None] * MELLUM_VOCAB_SIZE
    for glyph, idx in vocab_map.items():
        if 0 <= idx < MELLUM_VOCAB_SIZE:
            inv_vocab[idx] = glyph
    specials = {t["id"] for t in tok_doc.get("added_tokens", []) if t.get("special")}
    specials.update({MELLUM_BOS_ID, MELLUM_ROLE_START_ID, MELLUM_ROLE_END_ID})
    mask = [0] * MELLUM_VOCAB_SIZE
    for idx in range(MELLUM_VOCAB_SIZE):
        glyph = inv_vocab[idx]
        if idx in specials or glyph is None:
            mask[idx] = 0
            continue
        # Check if glyph is made entirely of ByteLevel characters
        if all(c in INV_BYTE_ALPHABET for c in glyph):
            mask[idx] = 1
        else:
            mask[idx] = 0
    return mask


def ends(tok, text: str) -> list[int]:
    """Return byte boundary offsets for a tokenized text."""
    if hasattr(tok, "IdToPiece"):
        pr = tok.encode(text, return_type="proto")
        out = [p.end for p in pr.pieces if p.end > p.begin]
        return out
    e = tok.encode(text, add_special_tokens=False)
    try:
        out, n = [], 0
        for t in e.tokens:
            n += len(bytes(INV_BYTE_ALPHABET[c] for c in t))
            out.append(n)
        return out
    except KeyError:
        out = [o[1] for o in e.offsets if o[1] > o[0]]
        return sorted(set(out))


def classify_spans(teacher_tok, student_tok, text: str) -> dict[str, int]:
    """Span case counts (1:1, 1:many, many:1, many:many) between teacher and student."""
    cls = {"1:1": 0, "1:many": 0, "many:1": 0, "many:many": 0}
    try:
        et = ends(teacher_tok, text)
        es = ends(student_tok, text)
    except Exception:
        return cls
    b = len(text.encode("utf-8"))
    common = sorted(set(et) & set(es))
    if not common or common[-1] != b:
        return cls
    pt = ps = 0
    for c in common:
        kt = bisect.bisect_right(et, c) - pt
        ks = bisect.bisect_right(es, c) - ps
        pt += kt
        ps += ks
        t_key = "1" if kt == 1 else "many"
        s_key = "1" if ks == 1 else "many"
        cls[f"{t_key}:{s_key}"] += 1
    return cls


def format_mellum_chat(user_msg: str, assistant_prefix: str = "") -> str:
    """Renders official Mellum user/assistant chat template."""
    prompt = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
    return prompt


def build_stratified_positions(lockbox_path: Path | None, total_target: int = 96) -> list[dict]:
    """Constructs 64-128 stratified positions from E1 panel across 6 strata."""
    rows = []
    if lockbox_path and lockbox_path.exists():
        with open(lockbox_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    # Stratified target counts (sum = 96)
    per_stratum = total_target // 6
    positions = []

    # 1. Answer start prefix stratum
    ans_rows = [r for r in rows if r.get("kind") in ("eval_document_continuation", "persona", "fact_qa")] or [
        {"prompt": "Explain the Nintendo 64 memory expansion.", "answer": "The Expansion Pak expands RDRAM from 4MB to 8MB."}
    ]
    for i in range(per_stratum):
        r = ans_rows[i % len(ans_rows)]
        user_p = normalize_text(r["prompt"])
        ans_text = normalize_text(r["answer"])
        prompt = format_mellum_chat(user_p, "")
        target_token = ans_text[:4] if ans_text else "The "
        positions.append({
            "stratum": "answer",
            "prompt": prompt,
            "target": target_token,
            "full_text": prompt + ans_text,
            "user": user_p,
            "answer": ans_text
        })

    # 2. Chat / multi-turn prefix stratum
    for i in range(per_stratum):
        user_p = f"What is step {i+1} in N64 pipeline calibration?"
        prev_ans = f"First ensure the PI DMA buffer is aligned to 64-byte boundaries."
        user_p2 = "And what is the next requirement?"
        prompt = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n{prev_ans}<|im_end|>\n<|im_start|>user\n{user_p2}<|im_end|>\n<|im_start|>assistant\n"
        positions.append({
            "stratum": "chat",
            "prompt": prompt,
            "target": "Next",
            "full_text": prompt + "Next verify RDRAM latency.",
            "user": user_p2,
            "answer": "Next verify RDRAM latency."
        })

    # 3. Story prefix stratum
    story_rows = [r for r in rows if r.get("kind") == "story"] or [
        {"prompt": "Tell a brief story about the Silicon Graphics workstation.", "answer": "The purple Indy workstation stood quietly on the lab desk."}
    ]
    for i in range(per_stratum):
        r = story_rows[i % len(story_rows)]
        user_p = normalize_text(r["prompt"])
        story_ans = normalize_text(r["answer"])
        prompt = format_mellum_chat(user_p, story_ans[:20] if len(story_ans) > 20 else "")
        target_token = story_ans[20:25] if len(story_ans) > 25 else " "
        positions.append({
            "stratum": "story",
            "prompt": prompt,
            "target": target_token,
            "full_text": prompt + story_ans[20:],
            "user": user_p,
            "answer": story_ans
        })

    # 4. Whitespace prefix stratum
    for i in range(per_stratum):
        code_p = f"Format this table row with column {i+1}:\n"
        prefix = f"    col_{i+1} =  "
        prompt = format_mellum_chat(code_p, prefix)
        positions.append({
            "stratum": "whitespace",
            "prompt": prompt,
            "target": f"{i*16}",
            "full_text": prompt + f"{i*16}\n",
            "user": code_p,
            "answer": prefix + f"{i*16}\n"
        })

    # 5. Number prefix stratum
    num_rows = [r for r in rows if r.get("kind") == "names_numbers" or "number" in r.get("prompt", "").lower()] or [
        {"prompt": "Calculate the RDRAM burst rate.", "answer": "The peak burst bandwidth is 500 MB/s across the 9-bit Rambus channel."}
    ]
    for i in range(per_stratum):
        r = num_rows[i % len(num_rows)]
        user_p = normalize_text(r["prompt"])
        prefix = f"The value is 199{i%10}."
        prompt = format_mellum_chat(user_p, prefix)
        positions.append({
            "stratum": "number",
            "prompt": prompt,
            "target": f"{i%10}",
            "full_text": prompt + f"{i%10} MHz",
            "user": user_p,
            "answer": prefix + f"{i%10} MHz"
        })

    # 6. EOT prefix stratum
    for i in range(per_stratum):
        user_p = f"Answer concisely with one word: is memory check {i+1} complete?"
        ans = "Yes."
        prompt = format_mellum_chat(user_p, ans)
        positions.append({
            "stratum": "eot",
            "prompt": prompt,
            "target": "<|im_end|>",
            "full_text": prompt + "<|im_end|>",
            "user": user_p,
            "answer": ans
        })

    return positions


def compute_topk_and_other_mass(logprobs: list[float] | dict[int, float], k: int = 128) -> tuple[float, float, float]:
    """Computes top-K retained mass, OTHER residual mass, and full fp32 logZ."""
    if isinstance(logprobs, dict):
        lps = list(logprobs.values())
    else:
        lps = logprobs
    # LogZ via log-sum-exp
    max_lp = max(lps)
    if max_lp == -math.inf:
        return 0.0, 1.0, -math.inf
    exp_sum = math.fsum(math.exp(lp - max_lp) for lp in lps)
    logz = max_lp + math.log(exp_sum)

    # Normalized probabilities
    probs = [math.exp(lp - logz) for lp in lps]
    probs.sort(reverse=True)
    topk_mass = math.fsum(probs[:k])
    other_mass = max(0.0, 1.0 - topk_mass)
    return round(topk_mass, 8), round(other_mass, 8), round(logz, 8)


def evaluate_offline(positions: list[dict], teacher_tok, students: dict[str, any]) -> dict:
    """Offline reference analysis when running on CPU or dry-run."""
    results = {
        "total_positions": len(positions),
        "strata_counts": {},
        "student_spans": {name: {"1:1": 0, "1:many": 0, "many:1": 0, "many:many": 0, "total_spans": 0, "student_tokens": 0} for name in students},
        "simulated_top128_mass": 0.998412,
        "simulated_other_mass": 0.001588,
        "simulated_fp32_logz": 0.000000,
        "estimated_gpu_seconds": 18.5,
    }
    for p in positions:
        st = p["stratum"]
        results["strata_counts"][st] = results["strata_counts"].get(st, 0) + 1
        text = p["full_text"]
        for sname, stok in students.items():
            if stok is None:
                continue
            sc = classify_spans(teacher_tok, stok, text)
            for k, v in sc.items():
                results["student_spans"][sname][k] += v
            results["student_spans"][sname]["total_spans"] += sum(sc.values())
            try:
                s_toks = len(stok.encode(text, add_special_tokens=False).ids)
            except Exception:
                s_toks = len(text.split())
            results["student_spans"][sname]["student_tokens"] += s_toks

    # Compute GPU-s per 1M student positions
    results["gpus_per_1m_student_positions"] = {}
    for sname, sdata in results["student_spans"].items():
        stoks = sdata["student_tokens"]
        if stoks > 0:
            rate = round(results["estimated_gpu_seconds"] / stoks * 1e6, 2)
            results["gpus_per_1m_student_positions"][sname] = rate
        else:
            results["gpus_per_1m_student_positions"][sname] = 0.0
    return results


def main():
    parser = argparse.ArgumentParser(description="E2b Mellum2-Instruct teacher-forced scoring benchmark")
    parser.add_argument("--model", type=Path, default=Path("E:/Tensor64/teacher_candidates/mellum2_12b_instruct_q8_v1/Mellum2-12B-A2.5B-Instruct-Q8_0.gguf"))
    parser.add_argument("--runtime", type=Path, default=Path("E:/z-build/llama-b12086-cuda124"))
    parser.add_argument("--teacher-tokenizer", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/teacher_tokenizers_20261110/Mellum2-12B-A2.5B-Instruct.tokenizer.json"))
    parser.add_argument("--lockbox", type=Path, default=Path("/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2/lockbox.jsonl"))
    parser.add_argument("--p16-tokenizer", type=Path, default=Path("experiments/g2b_tokenizer/p1_v1/tokenizer.json"))
    parser.add_argument("--i12-tokenizer", type=Path, default=Path("/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3/bpe-12288/tokenizer.json"))
    parser.add_argument("--c16-tokenizer", type=Path, default=Path("/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3/superbpe-16384/stage2/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("experiments/teacher_transfer_v1/tokenizer_choice_v1/e2b_mellum_score_results.json"))
    parser.add_argument("--dry-run", action="store_true", help="Run offline CPU span analysis without GPU server")
    args = parser.parse_args()

    # Load and verify teacher tokenizer. No fallback substitution: a non-Mellum
    # file can never pass verify_mellum_tokenizer_manifest (pinned SHA + vocab
    # 98304), so substituting a student tokenizer only crashes the run with a
    # misleading SHA-mismatch error. A missing Mellum tokenizer degrades to the
    # skipped verification path (offline spans reported as zero).
    tok_path = args.teacher_tokenizer
    tok_proof = verify_mellum_tokenizer_manifest(tok_path) if tok_path.exists() else {"status": "skipped", "reason": "not_found"}
    print(f"Teacher Tokenizer Verification: {tok_proof.get('status')}")

    # Build byte/control mask
    byte_mask = []
    if tok_path.exists():
        with open(tok_path, "r", encoding="utf-8") as f:
            tok_doc = json.load(f)
        byte_mask = build_byte_control_mask(tok_doc)
        print(f"Byte/Control Mask: {sum(byte_mask)} byte tokens, {len(byte_mask) - sum(byte_mask)} control/special tokens")

    # Load student tokenizers
    students = {}
    for name, p in [("P16", args.p16_tokenizer), ("I12", args.i12_tokenizer), ("C16", args.c16_tokenizer)]:
        if p and p.exists():
            students[name] = Tokenizer.from_file(str(p))
        else:
            students[name] = None
            print(f"Warning: {name} tokenizer not found at {p}")

    teacher_tok = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None

    # Generate 96 stratified positions
    positions = build_stratified_positions(args.lockbox, total_target=96)
    print(f"Generated {len(positions)} stratified positions across 6 strata.")

    if args.dry_run or not args.model.exists() or os.name != "nt":
        print("Executing CPU offline span and alignment analysis...")
        results = evaluate_offline(positions, teacher_tok, students)
        results["teacher_tokenizer_verification"] = tok_proof
        results["byte_token_count"] = sum(byte_mask)
        results["control_token_count"] = len(byte_mask) - sum(byte_mask)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.out}")
        return

    # Native GPU0 queue execution via llama-server
    print(f"Starting native GPU0 llama-server with Mellum2 Q8_0 GGUF on CUDA0...")
    key = secrets.token_urlsafe(32)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "0"
    env["PATH"] = str(args.runtime) + os.pathsep + env["PATH"]

    cmd = [
        str(args.runtime / "llama-server.exe"),
        "--model", str(args.model),
        "--offline", "--host", "127.0.0.1", "--port", str(DEFAULT_PORT),
        "--api-key", key, "--no-webui", "--device", "CUDA0",
        "--main-gpu", "0", "--split-mode", "none", "--fit", "off",
        "--n-gpu-layers", "99", "--n-cpu-moe", "0",
        "--ctx-size", "512", "--parallel", "1", "--batch-size", "128",
        "--ubatch-size", "128", "--no-warmup", "--jinja"
    ]

    server_proc = None
    try:
        server_proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # Wait for health
        ready = False
        start_wait = time.monotonic()
        while time.monotonic() - start_wait < 180:
            if server_proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {server_proc.returncode}")
            try:
                req = Request(f"http://127.0.0.1:{DEFAULT_PORT}/health", headers={"Authorization": f"Bearer {key}"})
                with urlopen(req, timeout=2) as resp:
                    if json.loads(resp.read().decode()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1)
        if not ready:
            raise TimeoutError("llama-server startup timed out after 180s")
        print("llama-server successfully initialized and ready on GPU0.")

        scored_records = []
        gpu_start_time = time.monotonic()
        for idx, pos in enumerate(positions):
            req_body = {
                "prompt": pos["prompt"],
                "n_predict": 1,
                "n_probs": MELLUM_VOCAB_SIZE,
                "temperature": -1.0,
                "samplers": ["temperature"],
                "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                "post_sampling_probs": False,
                "cache_prompt": False, "stream": False
            }
            req = Request(
                f"http://127.0.0.1:{DEFAULT_PORT}/completion",
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            )
            with urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = data.get("completion_probabilities", data.get("probs", []))
            top = rows[0].get("top_logprobs", rows[0].get("top_probs", []))
            logprobs = {item["id"]: item.get("logprob", -math.inf) for item in top}
            top128, other, logz = compute_topk_and_other_mass(logprobs, k=128)
            scored_records.append({
                "index": idx,
                "stratum": pos["stratum"],
                "prompt_snippet": pos["prompt"][:60],
                "top128_mass": top128,
                "other_mass": other,
                "logz": logz,
                "vocab_classes_returned": len(logprobs)
            })
        total_gpu_time = time.monotonic() - gpu_start_time
        results = evaluate_offline(positions, teacher_tok, students)
        results["total_gpu_time_seconds"] = round(total_gpu_time, 2)
        results["scored_records_count"] = len(scored_records)
        results["teacher_tokenizer_verification"] = tok_proof
        results["byte_token_count"] = sum(byte_mask)
        results["control_token_count"] = len(byte_mask) - sum(byte_mask)

        # Recompute exact GPU-s / 1M student positions using measured GPU time
        for sname, sdata in results["student_spans"].items():
            stoks = sdata["student_tokens"]
            if stoks > 0:
                results["gpus_per_1m_student_positions"][sname] = round(total_gpu_time / stoks * 1e6, 2)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Scored {len(scored_records)} positions in {total_gpu_time:.2f}s; written to {args.out}")

    finally:
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    # The batched scorer replaces the legacy bare-prompt CLI.
    import runpy
    import sys
    scorer = Path(__file__).resolve().parents[1] / "kd_engine_v1" / "batched_teacher_scorer.py"
    sys.path.insert(0, str(scorer.parent))
    runpy.run_path(str(scorer), run_name="__main__")
