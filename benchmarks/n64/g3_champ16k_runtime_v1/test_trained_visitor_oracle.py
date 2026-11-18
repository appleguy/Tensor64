import struct
from types import SimpleNamespace

import pytest

from run_trained_visitor_oracle import verify_result


@pytest.fixture
def capture():
    # ID 1 is EOS, and ID 0 is already in the prompt. Same raw logit on
    # 0 and 1; their scores separate only after the repetition penalty.
    return SimpleNamespace(stdout=b'P 0 2\nL 1 2 a1b2c3d4\nT 1\nD EOS\n',
                           stderr=struct.pack('=3i', 90, 90, 0))


def test_valid_eos(capture):
    res = verify_result(capture, [0, 2], 2, 1, 3)
    assert res['stop'] == 'EOS' and res['steps'][0]['output_id'] == 1


@pytest.mark.parametrize('old,new,diagnostic', [
    (b'P 0 2', b'P 1 2', 'template'),
    (b'L 1 2', b'L 2 2', 'position'),
    (b'T 1', b'T 0', 'T75'),
    (b'D EOS', b'D CAP', 'terminal'),
])
def test_bad_candidate_records(capture, old, new, diagnostic):
    capture.stdout = capture.stdout.replace(old, new)
    with pytest.raises(ValueError, match=diagnostic):
        verify_result(capture, [0, 2], 2, 1, 3)


def test_extra_q6(capture):
    capture.stderr += b'\x00'
    with pytest.raises(ValueError, match='Q6 capture'):
        verify_result(capture, [0, 2], 2, 1, 3)
