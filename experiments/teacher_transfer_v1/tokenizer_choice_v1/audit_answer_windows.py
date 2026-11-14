#!/usr/bin/env python3
"""Compare reconstructed scoring contexts at common answer-token boundaries.

Outputs counts only, never panel text or model scores. This is a reconstruction
of score_answer_bpb.py, not proof of the historical scoring invocation.
"""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from experiments.teacher_transfer_v1.tokenizer_choice_v1.audit_prompt_windows import PINS


def contexts(tokenizer, row, context=256):
    prompt = tokenizer.encode(row['prompt'], add_special_tokens=False).ids
    answer = tokenizer.encode(row['answer'], add_special_tokens=False).ids
    if not answer or any(t < 9 for t in prompt + answer):
        raise ValueError('empty answer or control injection')
    if (tokenizer.decode(prompt, skip_special_tokens=False) != row['prompt'] or
            tokenizer.decode(answer, skip_special_tokens=False) != row['answer']):
        raise ValueError('input does not round-trip')
    ids = [0, 5, *prompt, 2, 6, *answer, 1]
    first, last = 4 + len(prompt), 4 + len(prompt) + len(answer)
    # A valid decoded prefix identifies a shared UTF-8 answer boundary. Byte
    # token fragments may decode to replacement characters: exclude them.
    result = {}
    starts = {}
    t = first
    while t < last:
        start = max(0, t-context)
        end = min(len(ids)-1, start+context)
        stop = min(last, end+1)
        starts.update((position, start) for position in range(t, stop))
        t = stop
    for t in range(first, last):
        prefix = tokenizer.decode(answer[:t-first], skip_special_tokens=False)
        if not row['answer'].startswith(prefix):
            continue
        boundary = len(prefix.encode('utf-8'))
        start = starts[t]
        left = [3] * max(0, 2-start) + ids[max(0, start-2):start]
        # Preserve token roles and distinguish the two left-context tokens
        # from the transformer's input; decoded bytes alone conflate them.
        def render(tokens):
            out, run = [], []
            def flush():
                if run:
                    out.append(('text', tokenizer.decode(run, skip_special_tokens=False)))
                    run.clear()
            for token in tokens:
                if token < 9:
                    flush()
                    out.append(('control', token))
                else:
                    run.append(token)
            flush()
            return tuple(out)
        rendered = (render(left), render(ids[start:t]))
        # Decoding a partial UTF-8 byte token can create a replacement glyph;
        # do not turn that lossy representation into a context comparison.
        if any('\ufffd' in value for part in rendered for kind, value in part if kind == 'text'):
            continue
        if boundary in result:
            raise ValueError('ambiguous answer byte boundary')
        result[boundary] = rendered
    return result


def audit(panel, tokenizer_paths):
    paths = (panel, *tokenizer_paths)
    if tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths) != PINS:
        raise ValueError('input digest mismatch')
    tokenizers = [Tokenizer.from_file(str(p)) for p in tokenizer_paths]
    for tokenizer in tokenizers:
        # Match templates.load_tokenizer: literal control spellings in panel
        # text must be encoded as ordinary text rather than as control IDs.
        tokenizer.encode_special_tokens = True
    rows = [json.loads(line) for line in panel.read_text(encoding='utf-8').splitlines() if line.strip()]
    common = later = mismatches = later_mismatches = 0
    mismatch_rows = []
    for index, row in enumerate(rows):
        a, b = (contexts(tok, row) for tok in tokenizers)
        shared = a.keys() & b.keys()
        unequal = {pos for pos in shared if a[pos] != b[pos]}
        common += len(shared)
        later += sum(pos > 0 for pos in shared)
        mismatches += len(unequal)
        later_mismatches += sum(pos > 0 for pos in unequal)
        if unequal:
            mismatch_rows.append(index)
    return {'input_sha256': list(PINS), 'rows': len(rows),
            'common_answer_boundaries': common, 'later_common_boundaries': later,
            'different_context_boundaries': mismatches,
            'later_different_context_boundaries': later_mismatches,
            'different_context_row_indices': mismatch_rows,
            'scope': 'Current tokenizer reconstruction; common decodable answer boundaries only; left_ctx and input compared separately. Not model execution or quality.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('panel', type=Path)
    p.add_argument('p1_16k', type=Path)
    p.add_argument('refit_12k', type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.panel, [a.p1_16k, a.refit_12k]), indent=2))


if __name__ == '__main__':
    main()
