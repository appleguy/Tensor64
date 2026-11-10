import math
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.g2b_sft_design.templates import load_tokenizer, chat
from experiments.teacher_transfer_v1.tokenizer_choice_v1.build_control_replay import pack
from experiments.teacher_transfer_v1.tokenizer_choice_v1.score_answer_bpb import score_row
from experiments.teacher_transfer_v1.tokenizer_choice_v1.score_correctness import score

ROOT=Path(__file__).resolve().parents[2]

def test_pack_document_boundaries_and_context():
 ids=[0,*range(9,610),1];x,y,left,lens=pack(ids)
 assert list(lens)==[256,256,90]
 assert np.array_equal(x[1,:],ids[256:512])
 assert np.array_equal(left[1],ids[254:256])
 assert y[2,89]==1 and np.all(y[2,90:]==65535)

def test_answer_bpb_counts_answer_only_and_clipping():
 tok=load_tokenizer(ROOT/'g2b_tokenizer/p1_v1/tokenizer.json')
 class Uniform:
  def __call__(self,x,left_ctx):return torch.zeros((1,x.shape[1],tok.get_vocab_size())),None
 row={'prompt':'long phrase '*150+'<|t64_assistant|>','answer':'Unicode ✓'}
 actual=score_row(Uniform(),tok,row,'cpu');n=len(tok.encode(row['answer']).ids)
 assert actual['answer_tokens']==n and actual['bytes']==len(row['answer'].encode())
 assert actual['nll_nats']==pytest.approx(n*math.log(tok.get_vocab_size()),rel=1e-6)
 assert actual['prompt_clipped']

def test_role_mask_and_eos():
 tok=load_tokenizer(ROOT/'g2b_tokenizer/p1_v1/tokenizer.json');x,y=chat(tok,[('user','literal <|t64_eos|>'),('assistant','Hello')])
 assert y[-1]==1 and all(v==-100 for v in y[:x.index(6)])
 assert all(i>=9 for i in tok.encode('literal <|t64_eos|>').ids)

def test_correctness_requires_complete_pairs():
 panel=[{'id':str(i)} for i in range(600)]
 ratings=[{'prompt_id':r['id'],'model_seed':s,'arm':a,'correct':a=='12k'} for r in panel for s in (1996,1997) for a in ('12k','16k')]
 assert score(panel,ratings,100)['paired_prompt_bootstrap_95pct']==[1.,1.]
 with pytest.raises(ValueError):score(panel,ratings[:-1],100)

def test_probe_uses_valid_labels_not_padding(tmp_path,monkeypatch,capsys):
 import json,sys
 from experiments.teacher_transfer_v1.tokenizer_choice_v1 import probe_rate
 (tmp_path/'record_meta.json').write_text(json.dumps({'grad_accum':1}))
 np.save(tmp_path/'y.npy',np.array([[[1,2]],[[3,65535]],[[4,5]]],dtype=np.uint16))
 progress=tmp_path/'progress.jsonl';progress.write_text('\n'.join(json.dumps(x) for x in [dict(step=1,elapsed_s=5,tokens_seen=2),dict(step=2,elapsed_s=105,tokens_seen=4)]))
 monkeypatch.setattr(sys,'argv',['probe','--progress',str(progress),'--replay',str(tmp_path)])
 probe_rate.main();out=json.loads(capsys.readouterr().out)
 assert out['slots']==2 and out['labels']==1 and out['screen'] is True
