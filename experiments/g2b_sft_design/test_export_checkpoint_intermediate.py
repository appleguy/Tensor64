import json
import sys
import numpy as np
import pytest
import torch

from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.t64_quality.model import fake_quantize_tile_int4
from experiments.t64_quality.engram_v2 import fake_quant_rows
from scripts.export_cdb3_x5v6_v1 import dequantize_matrix


def test_checkpoint_extract_and_reference(tmp_path, monkeypatch):
    torch.manual_seed(123)
    cfg = dict(vocab_size=64, d_model=64, n_heads=1, n_kv_heads=1, head_dim=64,
               max_seq_len=16, n_groups=1, n_physical_layers=1, loops=2,
               shared_ffn_hidden=64, expert_ffn_hidden=64, num_experts=2,
               top_k=1, use_moe=True, use_engram=False, kv_share_loops=True,
               head_rank=64, engram_v2=dict(orders=[2, 3], heads=1, d_head=64,
                                           rows=[17, 29], table_bits=4, seed=0))
    m = build_model(cfg); m.enable_qat(True); m.set_qat_scale('q15')
    opt = torch.optim.AdamW(m.parameters(), lr=0.0001)
    loss = m(torch.tensor([[2, 3, 4]]))[0].square().mean(); loss.backward(); opt.step()
    # Include zero rows: they produce a legitimate subnormal FP16 row scale.
    with torch.no_grad(): m.engram.tables[0][0].zero_()
    ck = tmp_path / 'tiny.pt'
    torch.save(dict(arch='t64cs_hybrid', arch_config=cfg, qat_enabled=True, qat_scale='q15',
                    model_state_dict=m.state_dict(), optimizer=opt.state_dict()), ck)
    arch = tmp_path / 'arch.json'; arch.write_text(json.dumps(cfg))
    tok = tmp_path / 'tokenizer.json'; tok.write_text('{}')
    monkeypatch.setattr(exp, 'TOKENIZER', exp.sha(tok))
    monkeypatch.setattr(exp, 'load_tokenizer', lambda _: type('TinyTokenizer', (), {'get_vocab_size': lambda self: 64})())
    seq = tmp_path / 'tokens.json'; seq.write_text('[2, 3, 4]')
    monkeypatch.setattr(exp, 'ARCH_SHA', exp.sha(arch))
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['export', '--checkpoint', str(ck), '--checkpoint-sha', exp.sha(ck),
        '--architecture', str(arch), '--tokenizer', str(tok), '--tokenizer-sha', exp.sha(tok),
        '--tokens', str(seq), '--out', str(out)])
    exp.main()
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['checkpoint_sha256'] == exp.sha(ck)
    entries = {e['name']: e for e in manifest['tensors']}
    for name in ('head_a', 'head_b', 'embedding.weight', 'blocks.0.experts.w_gate_up.expert0'):
        e = entries[name]; c, s = [(out / f['path']).read_bytes() for f in e['files']]
        actual = dequantize_matrix(c, s, e['shape'])
        source = m.state_dict()[name.rsplit('.expert', 1)[0]][0].t() if '.expert' in name else m.state_dict()[name]
        if name in ('head_a', 'head_b'): source = source.t()
        assert torch.equal(actual, fake_quantize_tile_int4(source.contiguous(), scale_mode='q15'))
    e = entries['engram.tables.0']; raw = np.frombuffer((out / e['files'][0]['path']).read_bytes(), dtype=np.uint8).reshape(-1, 34)
    assert raw.shape[0] == m.engram.rows[0] and bytes(raw[0, 32:]) == b'\x00\x01'
    codes = np.empty((len(raw), 64), np.int16); codes[:, ::2] = (raw[:, :32] >> 4).astype(np.int16)-8; codes[:, 1::2] = (raw[:, :32] & 15).astype(np.int16)-8
    scales = raw[:, 32:34].copy().view('>f2').astype(np.float32)
    assert torch.equal(torch.from_numpy(codes.astype(np.float32) * scales), fake_quant_rows(m.engram.tables[0].detach(), 4, stored_scale=True))
    m.eval()
    with torch.inference_mode(): logits = m(torch.tensor([[2, 3, 4]]))[0]
    trace = np.load(out / 'pytorch_reference.npz')
    np.testing.assert_array_equal(trace['logits'], logits.numpy())
    assert any('attn_norm' in c['module'] for c in manifest['trace']['calls'])
    with pytest.raises(ValueError, match='SHA mismatch'): exp.read_checkpoint(ck, '0' * 64, cfg)
    bad = dict(cfg, vocab_size=128)
    with pytest.raises(ValueError, match='architecture mismatch'): exp.read_checkpoint(ck, exp.sha(ck), bad)
    ckdata = torch.load(ck, weights_only=False); ckdata['qat_scale'] = 'fp32'; torch.save(ckdata, ck)
    with pytest.raises(ValueError, match='INT4 QAT'): exp.read_checkpoint(ck, exp.sha(ck), cfg)
