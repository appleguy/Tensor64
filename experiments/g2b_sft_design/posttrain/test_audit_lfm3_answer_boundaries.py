from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_answer_boundaries import EOS, score


def fixture(answer='éx'):
    # Teacher can split an UTF-8 codepoint despite valid final text.
    teacher = {0: b'\xc3', 1: b'\xa9', 2: b'x'}
    student = {0: b'\xc3\xa9', 2: b'x'}
    tok = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[0, 2]))
    tail_ids = list(range(3, 34))
    ids = [[x] + tail_ids for x in (0, 1, 2, EOS)]
    lp = [list(np.log([.5] + [.01]*31)) for _ in ids]
    out = {'eos': {'source': Counter(), 'toy': Counter()}}
    return dict(finish='eos', answer_mode='span', ids=[0, 1, 2, EOS],
                top=[ids, lp], answer=answer), teacher, {'toy': (tok, student)}, out


def test_bidirectional_starts_and_terminal_denominator():
    args = fixture()
    score(*args)
    actual = args[-1]['eos']
    assert actual['source']['bound_text_rows'] == 3
    assert actual['source']['eos_top1'] == 1
    assert actual['toy']['teacher_only_starts'] == 1
    assert actual['toy']['student_only_starts'] == 0
    assert actual['toy']['first_byte_listed'] == 2
    assert actual['toy']['equal_piece_listed'] == 1


def test_mismatched_byte_surface_fails_closed():
    args = fixture(answer='éz')
    score(*args)
    assert args[-1]['eos']['source']['answer_bytes_mismatch'] == 1
    assert not args[-1]['eos']['toy']


def test_finished_label_requires_eos_and_distinct_candidates():
    args = fixture()
    args[0]['ids'][-1] = 2
    with pytest.raises(ValueError, match='malformed'):
        score(*args)
    args = fixture()
    args[0]['top'][0][0][0] = 3
    with pytest.raises(ValueError, match='malformed'):
        score(*args)
