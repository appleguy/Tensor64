import json
import stat

import pytest

from experiments.t64_quality.prepare_d640_native_review import stop_labels, write_blind


def test_last_timestep_is_not_early_eos():
    assert stop_labels(dict(stop='eos',n_tokens=64,cap=64)) == ('eos',False)
    assert stop_labels(dict(stop='eos',n_tokens=63,cap=64)) == ('eos',True)
    assert stop_labels(dict(stop='eot',n_tokens=1,cap=64)) == ('eot',False)
    with pytest.raises(ValueError,match='incomplete'):
        stop_labels(dict(stop='cap',n_tokens=63,cap=64))


def test_blinding_seals_origin_and_declines_replacement(tmp_path):
    p=tmp_path/'packet'
    entries=[('a','p1','prompt','ref','answer 1'),('b','p1','prompt','ref','answer 2')]
    receipt=write_blind(p,entries)
    assert 'sealed/mapping.jsonl' in receipt
    items=[json.loads(line) for line in (p/'review/items.jsonl').read_text().splitlines()]
    keys=[json.loads(line) for line in (p/'sealed/mapping.jsonl').read_text().splitlines()]
    assert len({r['item_id'] for r in items})==2
    assert {r['item_id'] for r in items}=={r['item_id'] for r in keys}
    assert all(r.keys()=={'item_id','question','reference','response'} for r in items)
    assert stat.S_IMODE((p/'sealed/mapping.jsonl').stat().st_mode)==0o600
    with pytest.raises(FileExistsError):
        write_blind(p,entries)
    with pytest.raises(ValueError,match='duplicate'):
        write_blind(tmp_path/'new',entries[:1]*2)
