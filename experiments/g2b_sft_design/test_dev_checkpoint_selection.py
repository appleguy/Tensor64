import json
import pytest
from experiments.g2b_sft_design import dev_checkpoint_selection as s


def record(b, step=None):
    x={'checkpoint_sha256':'a'*64, 'bpb':{**{k:b for k in s.WEIGHTS},'global':b}}
    if step is not None: x['sft_update']=step
    return x


def test_dev_only_ranking_and_holds(tmp_path):
    cov={k:1 for k in s.WEIGHTS}
    data={'schema':'g2b-dev-bpb-v1','role':'DEV','dev_manifest_sha256':s.DEV_SHA,'seed':1996,'arm':'A',
          'pre_sft':record(2), 'candidates':[record(v,n) for n,v in zip(s.ALLOWED,[1.8,1.6,1.6,1.9])]}
    assert s.rank(data,cov)['selected']['sft_update']==640
    data['candidates'].pop()
    with pytest.raises(ValueError,match='all four'): s.rank(data,cov)
    data['candidates'].append(record(1.9,1280)); data['role']='EVAL'
    with pytest.raises(ValueError,match='identity'): s.rank(data,cov)
    data['role']='DEV';data['candidates'][0]['bpb']['global']=float('nan')
    with pytest.raises(ValueError,match='invalid BPB'): s.rank(data,cov)
    m=tmp_path/'dev.jsonl';m.write_text(json.dumps({'role':'dev','split':'DEV','topic_class':'retro_games_hardware','byte_len':3})+'\n')
    with pytest.raises(ValueError,match='persona'): s.dev_coverage(m)
