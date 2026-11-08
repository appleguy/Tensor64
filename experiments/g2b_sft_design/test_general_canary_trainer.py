"""Tiny CPU exercise of the isolated real-trainer canary, not admission."""
import hashlib
import json
import sys
from pathlib import Path
import pytest
import torch
from experiments.g2b_sft_design.p2_general_store import build, P2GeneralStore
from experiments.g2b_sft_design import production_p2_binding as binding
from experiments.t64_quality import train_t64cs as trainer


def test_actual_trainer_general_canary_resume(tmp_path, monkeypatch):
    p2 = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
    tok = Path('experiments/g2b_tokenizer/p1_v1/tokenizer.json').resolve()
    if not p2.is_dir() or not tok.exists():
        pytest.skip('original P2 test data unavailable')
    storepath = tmp_path / 'p2.sqlite'
    result = build(p2, binding.P2_RECEIPT, tok, binding.TOKENIZER, storepath, limit=4)
    store = P2GeneralStore(storepath, result['store_sha256'])
    monkeypatch.setattr(binding, 'open_production_p2', lambda **kw: store)
    arch = {'d_model':16,'n_heads':2,'n_kv_heads':1,'head_dim':8,'n_physical_layers':1,
            'loops':1,'shared_ffn_hidden':16,'num_experts':2,'expert_ffn_hidden':8,'top_k':1,
            'use_moe':False,'use_engram':False}
    archpath = tmp_path / 'arch.json'; archpath.write_text(json.dumps(arch))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    bundlepath = tmp_path / 'pending.json'
    bundlepath.write_text(json.dumps({'schema':'t64-g2b-production-bundle-v1','status':'UNCLEAN',
        'stable_chat':{'shard':1,'pending':True}, 'architecture':{'path':str(archpath),'sha256':sha(archpath)},
        'p2':{'root':str(p2),'store':{'path':str(storepath),'sha256':result['store_sha256']},
              'audit':{'path':'unused','sha256':'0'*64}}}))
    common = ['--data-dir', str(tmp_path), '--tokenizer', str(tok), '--device','cpu','--no-persona-eval',
        '--mix','general=1','--steps','3','--batch-size','2','--seq-len','32','--grad-accum','1',
        '--warmup','1','--arch-file',str(archpath),'--log-every','1','--val-every','3','--val-seqs','2',
        '--ckpt-every','3','--finite-guard','abort','--lr','0.002','--qat-scale','q15',
        '--g2b-general-canary-bundle',str(bundlepath),'--g2b-general-canary-bundle-sha',sha(bundlepath)]
    def run(directory, extra=()):
        monkeypatch.setattr(sys, 'argv', ['train', *common, '--save-dir',str(directory),*extra])
        trainer.main()
    full, partial = tmp_path/'full', tmp_path/'partial'
    run(full); run(partial,['--g2b-general-canary-stop-at','1']); run(partial)
    a = torch.load(full/'latest.pt',map_location='cpu',weights_only=False)
    b = torch.load(partial/'latest.pt',map_location='cpu',weights_only=False)
    assert a['step'] == b['step'] == 3
    assert a['sampler_state'] == b['sampler_state']
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    from experiments.g2b_sft_design.run_wrx80_canary import compare
    losses = lambda p: [(r['step'],r['g2b_general_canary_nll']) for r in map(json.loads,(p/'progress.jsonl').read_text().splitlines())]
    assert len(losses(full)) == len(losses(partial)) == 3
    compare(losses(full), losses(partial), 'losses')
    with pytest.raises(AssertionError):
        compare(torch.tensor([1.0]), torch.tensor([2.0]), 'negative-control')
    assert all(torch.equal(v,b['model_state_dict'][k]) for k,v in a['model_state_dict'].items())
    for key in a['optimizer']['state']:
        for name, v in a['optimizer']['state'][key].items():
            other = b['optimizer']['state'][key][name]
            assert torch.equal(v,other) if isinstance(v,torch.Tensor) else v == other
    with pytest.raises(SystemExit):
        run(tmp_path/'bad',['--steps','201'])
