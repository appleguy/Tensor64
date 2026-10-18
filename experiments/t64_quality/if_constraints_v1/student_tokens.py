"""Pinned student-token counting for response budgets and DPO length matching."""
from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULT_STUDENT_TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer.json"
STUDENT_TOKENIZER_SHA256 = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
PREFERRED_MAX_NEW_TOKENS = 96
MAX_NEW_TOKENS = 128


def load_student_tokenizer(path: Path = DEFAULT_STUDENT_TOKENIZER):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("Install the repository's tokenizers dependency to count student tokens.") from exc
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != STUDENT_TOKENIZER_SHA256:
        raise ValueError(f"student tokenizer hash mismatch: expected {STUDENT_TOKENIZER_SHA256}, got {digest}")
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size(with_added_tokens=True) < 8192:
        raise ValueError("student tokenizer does not contain the frozen 8K vocabulary")
    if tokenizer.token_to_id("<|endoftext|>") is None or tokenizer.token_to_id("<|pad|>") is None:
        raise ValueError("student tokenizer is missing its frozen end-of-text or padding token")
    return tokenizer, digest


def student_token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def length_delta(tokenizer, chosen: str, rejected: str) -> float:
    chosen_tokens = student_token_count(tokenizer, chosen)
    rejected_tokens = student_token_count(tokenizer, rejected)
    return abs(chosen_tokens - rejected_tokens) / max(chosen_tokens, rejected_tokens, 1)


def eighty_word_budget_probe(tokenizer) -> tuple[int, int]:
    """Return (word_count, student_tokens) for a plain five-sentence 80-word answer."""
    sentence = "the small garden gives neighbors a calm place to share ideas and tools with care today"
    words = sentence.split()
    text = " ".join(words) + ". "
    text = text * 4 + " ".join(words) + "."
    return len(text.split()), student_token_count(tokenizer, text)
