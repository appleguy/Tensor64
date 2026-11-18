import numpy as np
import pytest

from experiments.t64_quality.replay_d640_instruction_panel import validate_trace


def row(index, inp, token):
    return f'{index} {inp} {token} deadbeef 00000000 00112233 50403020 01234567 0\n'


def test_rank_respects_prompt_and_committed_history(tmp_path):
    p = tmp_path/'q6'
    scores = np.zeros((2,8192),dtype='>i4')
    scores[0,7],scores[0,9],scores[0,10] = 12,10,10
    scores[1,9],scores[1,1] = 12,10
    scores.tofile(p)
    prompt = [0, 7, 6]
    assert validate_trace(row(0,6,9)+row(1,9,1),p,prompt,2,0) == [9,1]
    assert validate_trace(row(0,6,7)+row(1,7,9),p,prompt,2,1) == [7,9]
    with pytest.raises(ValueError, match='ranking'):
        validate_trace(row(0,6,10)+row(1,10,1),p,prompt,2,0)
    with pytest.raises(ValueError, match='ranking'):
        validate_trace(row(0,6,9)+row(1,6,1),p,prompt,2,0)


def test_eos_is_terminal_and_cap_trace_must_be_complete(tmp_path):
    p = tmp_path/'q6'
    np.zeros((2,8192),dtype='>i4').tofile(p)
    with pytest.raises(ValueError, match='invalid stop'):
        validate_trace(row(0,6,1)+row(1,1,3),p,[0,6],2,0)
    with pytest.raises(ValueError, match='invalid stop'):
        validate_trace(row(0,6,3),p,[0,6],2,0)


def test_reject_invalid_crc_and_trailing_q6_bytes(tmp_path):
    p = tmp_path/'q6'
    p.write_bytes(bytes(8192*4+1))
    with pytest.raises(ValueError, match='incomplete'):
        validate_trace(row(0,6,3).replace('deadbeef','ffff'),p,[0,6],1,0)
    with pytest.raises(ValueError, match='size mismatch'):
        validate_trace(row(0,6,3),p,[0,6],1,0)


def test_common_state_checked_up_to_and_including_branch():
    from experiments.t64_quality.verify_d640_instruction_panel import FRAME, common_state

    a = row(0,6,9)+row(1,9,1)
    b = row(0,6,7)+row(1,7,9)
    q = bytes(FRAME)
    assert common_state((a,q*2),(b,q+b'x'*FRAME)) == 1
    with pytest.raises(ValueError, match='diverged'):
        common_state((a,q*2),(b,b'x'*FRAME+q))
