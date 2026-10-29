"""HOST contracts: roles, byte boundaries, and projection fidelity; no weights."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lfm25_distillation_host_v1 as host


def role(tmp_path,monkeypatch,text,source_path='items/0.source'):
    raw=text.encode();root=tmp_path/'roles';p=root/'train'/source_path
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    receipt=root/'train.receipt.json'
    receipt.write_text(json.dumps({'role':'train','items':[{'source_path':source_path,'source_sha256':hashlib.sha256(raw).hexdigest()}]}))
    monkeypatch.setitem(host.ROLE_SHA,'train',hashlib.sha256(receipt.read_bytes()).hexdigest())
    return root


def tokenizer(merge):
    tok=Tokenizer(models.BPE(vocab={'a':0,'b':1,**({'ab':2} if merge else {})},merges=[('a','b')] if merge else []))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    return tok


def test_terminal_boundary_is_not_a_valid_next_token(tmp_path,monkeypatch):
    root=role(tmp_path,monkeypatch,'ab')
    result=host.metrics(root,'train',tokenizer(True),{'student':tokenizer(False)})['student']
    assert result['boundary_coverage']==0.5
    assert result['attempted_next_token_positions']==1
    assert result['structurally_valid_next_token_positions']==0
    assert result['structural_valid_target_rate']==0
    assert result['probability_valid_target_rate'] is None


def test_receipt_rejects_changed_source(tmp_path,monkeypatch):
    root=role(tmp_path,monkeypatch,'ab')
    (root/'train/items/0.source').write_text('ba')
    with pytest.raises(ValueError,match='source bytes mismatch'):list(host.role_items(root,'train'))


def test_never_opens_lockbox(tmp_path):
    with pytest.raises(ValueError,match='Only train'):list(host.role_items(tmp_path,'lockbox'))


def test_role_cannot_escape_directory(tmp_path,monkeypatch):
    root=role(tmp_path,monkeypatch,'ab',source_path='../outside.source')
    with pytest.raises(ValueError,match='outside role'):list(host.role_items(root,'train'))


def test_gpu_projector_matches_independent_fp64():
    torch=pytest.importorskip('torch')
    from lfm25_distillation_cache_v1 import FastProjector
    from t64_cache_hf import ChunkCollector
    rng=np.random.default_rng(1996)
    projection=np.r_[np.arange(125)%64,[-1,-1,-1]].astype(np.int64)
    pj=FastProjector(projection,64,'cpu')
    logits=torch.tensor(rng.normal(size=(9,128)).astype(np.float32))
    ids,cond,mass=pj.rows(logits)
    col=ChunkCollector({'verify_stride':1},pj)
    for i in range(len(logits)):
        col.add('0:0',i,i,ids[i],cond[i],float(mass[i]),logits[i].numpy())
    assert col.checked==9 and col.top1_mismatch==0 and col.id_set_mismatch==0
    np.testing.assert_allclose(np.asarray(col.vals).sum(-1)+col.tail,1,atol=1e-6)


def test_large_many_to_one_projection_keeps_frozen_tolerance():
    torch=pytest.importorskip('torch')
    from lfm25_distillation_cache_v1 import FastProjector
    from t64_cache_hf import ChunkCollector
    rng=np.random.default_rng(1996)
    projection=np.zeros(128000,dtype=np.int64)
    projection[-2048:]=np.arange(2048)%64
    logits=torch.tensor(rng.normal(size=(2,128000)).astype(np.float32))
    pj=FastProjector(projection,64,'cpu');ids,vals,mass=pj.rows(logits)
    col=ChunkCollector({'verify_stride':1},pj)
    for i in range(len(logits)):
        col.add('0:0',i,i,ids[i],vals[i],float(mass[i]),logits[i].numpy())
    assert col.checked==2 and col.max_value_diff<=4.2e-7
