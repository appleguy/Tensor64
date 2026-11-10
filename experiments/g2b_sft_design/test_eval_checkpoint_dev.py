"""Tiny synthetic P2 input checks the real checkpoint and trainer validation path."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import torch
from experiments.g2b_sft_design.eval_checkpoint_dev import score
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def test_cpu_checkpoint_and_dev(tmp_path):
    tokenizer = Path(os.environ['G2B_TEST_TOKENIZER'])
    digest = lambda b: hashlib.sha256(b).hexdigest()
    tok_sha = digest(tokenizer.read_bytes())
    raw = b'A small synthetic DEV document.'
    (tmp_path / 'DEV.utf8.bin').write_bytes(raw)
    row = {'schema':'t64-p1-original-utf8-v2', 'role':'dev', 'split':'DEV', 'exclusion':None,
           'rights':{'private_research_only_release_unreviewed':False}, 'byte_len':len(raw),
           'sha256':digest(raw), 'original_utf8':{'path':'DEV.utf8.bin','offset':0,'length':len(raw)}}
    manifest = (json.dumps(row)+'\n').encode()
    (tmp_path / 'DEV.jsonl').write_bytes(manifest)
    receipt = {'schema':'t64-p2-original-utf8-admission-v1', 'status':'UNCLEAN', 'admission_verdict':'PASS',
               'tokenizer_sha256':tok_sha, 'output_files':{'DEV.jsonl':{'bytes':len(manifest),'sha256':digest(manifest)},
               'DEV.utf8.bin':{'bytes':len(raw),'sha256':digest(raw)}}}
    rb = json.dumps(receipt).encode(); (tmp_path / 'receipt.json').write_bytes(rb)
    cfg = T64CSConfig(vocab_size=16384, max_seq_len=512, d_model=16, n_heads=2, n_kv_heads=1,
                      head_dim=8, n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                      num_experts=2, expert_ffn_hidden=8, top_k=1, use_moe=False, use_engram=False)
    model = T64CSHybrid(cfg)
    ck = tmp_path / 'tiny.pt'
    torch.save({'arch':'t64cs_hybrid', 'arch_config':asdict(cfg), 'step':7, 'qat_scale':'fp32',
                'model_state_dict':model.state_dict()}, ck)
    result = score(ck, digest(ck.read_bytes()), 7, tmp_path, digest(rb), tokenizer, tok_sha,
                   tmp_path/'profile', torch.device('cpu'), 1, compile_model=False)
    assert result['scored_utf8_bytes'] == len(raw)
    assert result['metrics']['val_nll_general'] > 0 and result['metrics']['val_bpb_general'] > 0
    assert (tmp_path/'profile'/'trace.json').is_file()
