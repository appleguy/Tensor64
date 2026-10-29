import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lfm25_distillation_quant_panel_v1 import compare


def inputs(tmp):
    panel=tmp/'panel.json';ref=tmp/'ref.jsonl';candidate=tmp/'candidate.jsonl'
    panel.write_text(json.dumps({'role':'train','documents':[{'sample_id':'a','teacher_tokens':1,'utf8_bytes':10}]}))
    row={'window_id':'a','token_index':0,'gold_teacher_id':7,'gold_nll_nats':math.log(2)*10}
    ref.write_text(json.dumps(row)+'\n')
    row['gold_nll_nats']+=math.log(2)*0.05
    candidate.write_text(json.dumps(row)+'\n')
    return panel,ref,candidate


def test_shared_byte_delta_and_threshold(tmp_path):
    p,r,c=inputs(tmp_path);result=compare(p,r,c,tmp_path/'out.json')
    assert result['reference_bpb']==pytest.approx(1)
    assert result['delta_bpb']==pytest.approx(0.005)
    assert result['passes_0_01_bpb_on_this_panel']


def test_mismatched_target_fails(tmp_path):
    p,r,c=inputs(tmp_path);row=json.loads(c.read_text());row['gold_teacher_id']=9;c.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='gold target mismatch'):compare(p,r,c,tmp_path/'out.json')


def test_incomplete_score_panel_fails(tmp_path):
    p,r,c=inputs(tmp_path);c.write_text('')
    with pytest.raises(ValueError,match='exactly cover panel'):compare(p,r,c,tmp_path/'out.json')
