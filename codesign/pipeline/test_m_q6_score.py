"""HOST synthetic failure checks; no physical acquisition."""
import json
import pytest
from . import score_m_q6 as s


def synthetic():
    oracle = {'by_m': {str(m): {'zero': '00', 'fixtures': ['aa'] * 4} for m in (1, 2, 4, 8)}}
    lines = ['T64MPQ,START,rows=32,columns=512,k_groups=8,commands_per_sample=8,scope=first_rspq_write_through_rspq_wait_after_output_dma']
    for f in range(4):
        for m in (1, 2, 4, 8):
            for t, a in enumerate('ASSA'):
                for mode in (a, 'N'):
                    lines.append(f'T64MPQ,SAMPLE,fixture={f},m={m},schedule={mode},trial={t},commands=8,ticks=100,errors=0,hash={"00" if mode == "N" else "aa"}')
    lines += ['T64MPQ,DONE,ok=1,samples=128,mailbox=1', 'T64BENCH,SAVE_DMA_COMPLETE,DONE']
    return ('\n'.join(lines) + '\n').encode(), oracle


def test_valid_synthetic():
    raw, oracle = synthetic()
    assert len(s.validate_samples(raw, oracle)[1]) == 128


@pytest.mark.parametrize('old,new', [(b'errors=0', b'errors=1'), (b'hash=aa', b'hash=ab'),
    (b'commands=8', b'commands=7'), (b'columns=512', b'columns=64'),
    (b'samples=128', b'samples=127'), (b'trial=0', b'trial=1')])
def test_corruption_rejected(old, new):
    raw, oracle = synthetic()
    with pytest.raises(ValueError):
        s.validate_samples(raw.replace(old, new, 1), oracle)


def test_freeze_fails_before_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'ROOT', tmp_path)
    monkeypatch.setattr(s, 'FREEZE', 'freeze.json')
    (tmp_path / 'freeze.json').write_text('{}')
    monkeypatch.setattr(s.subprocess, 'check_output', lambda *a, **k: b'original')
    with pytest.raises(ValueError, match='capture not opened'):
        s.build_score()


def test_refuse_overwrite(tmp_path, monkeypatch):
    p = tmp_path / 'score.json'
    p.write_text('preserve')
    monkeypatch.setattr('sys.argv', ['score', '--output', str(p)])
    with pytest.raises(SystemExit, match='overwrite'):
        s.main()
    assert p.read_text() == 'preserve'
