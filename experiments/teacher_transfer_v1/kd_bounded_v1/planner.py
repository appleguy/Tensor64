"""Window-local teacher prompt and healing planner; no model execution."""
from __future__ import annotations
import bisect
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_common import token_bytes


def pieces_of(tokenizer):
    added = set(tokenizer.get_added_tokens_decoder())
    return [None if i in added else token_bytes(tokenizer.id_to_token(i))
            for i in range(tokenizer.get_vocab_size(with_added_tokens=True))]


def plan_window(x, y, student_pieces, teacher, teacher_pieces, bos):
    """Yield per-label context, healing suffix and bytes for proxy checking.

    BOS and every other student control reset the text segment; all control
    labels are CE-only. A final label provides right context, never prompt
    lookahead to the teacher. Ill-formed UTF-8 segments remain CE-only.
    """
    n = len(x)
    if len(y) != n:
        raise ValueError('x/y length mismatch')
    out = [None] * n
    if not n:
        return out
    seq = [int(v) for v in x] + [int(y[-1])]
    start = 0
    while start < len(seq):
        if seq[start] >= len(student_pieces) or student_pieces[seq[start]] is None:
            start += 1
            continue
        end = start
        chunks = []
        while end < len(seq) and seq[end] < len(student_pieces) and student_pieces[seq[end]] is not None:
            chunks.append(student_pieces[seq[end]])
            end += 1
        raw = b''.join(chunks)
        try:
            enc = teacher.encode(raw.decode('utf-8', errors='strict'), add_special_tokens=False).ids
            tp = [teacher_pieces[i] for i in enc]
            if any(v is None or not v for v in tp) or b''.join(tp) != raw:
                raise ValueError('teacher byte roundtrip failed')
        except (UnicodeError, ValueError):
            start = end
            continue
        ends = [0]
        for p in tp:
            ends.append(ends[-1] + len(p))
        pos = 0
        for k, chunk in enumerate(chunks):
            j = start + k - 1
            if 0 <= j < n and int(y[j]) == seq[start+k]:
                boundary = bisect.bisect_right(ends, pos) - 1
                # The student label must be determined by observed bytes;
                # absence of right context is represented by trie.longest's flag.
                out[j] = (tuple([bos] + enc[:boundary]), raw[ends[boundary]:pos], raw[pos:])
            pos += len(chunk)
        start = end
    return out
