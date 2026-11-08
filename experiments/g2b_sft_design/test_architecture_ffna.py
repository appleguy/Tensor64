import json
import hashlib
from pathlib import Path
import torch
from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.t64_quality.train_t64cs import validate_g2b_production_arch


def test_ffna_geometry_and_accounting():
    path = Path(__file__).with_name('architecture_ffnA.json')
    from experiments.g2b_sft_design.export_checkpoint_intermediate import FFNA_SHA
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FFNA_SHA
    candidate = json.loads(path.read_text())
    assert (candidate['shared_ffn_hidden'], candidate['expert_ffn_hidden']) == (448, 384)
    assert all(candidate[k] % 64 == 0 for k in ('shared_ffn_hidden', 'expert_ffn_hidden'))
    validate_g2b_production_arch(candidate, 16384)
    original = dict(candidate, shared_ffn_hidden=704, expert_ffn_hidden=640)
    canonical = json.dumps(original, sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(canonical).hexdigest() == 'bb1211e1a70f28919c7d41cd112ee5712144860f2d8b36b6e3c8ee39dd7bbd2e'
    counts = []
    for cfg in (original, candidate):
        with torch.device('meta'):
            model = build_model(cfg)
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts == [932138496, 888884736]
    def streamed(shared, expert):
        return 5 * (660480 + 2*3*512*shared*258//512 + 2*3*512*expert*258//512 + 16384)
    assert streamed(704, 640) == 13786880
    assert streamed(448, 384) == 9824000


def test_ffna_int4_q15_forward_backward():
    cfg = dict(vocab_size=64, d_model=64, n_heads=1, n_kv_heads=1, head_dim=64,
               max_seq_len=8, n_groups=1, n_physical_layers=1, loops=2,
               shared_ffn_hidden=448, expert_ffn_hidden=384, num_experts=2,
               top_k=1, use_moe=True, use_engram=False, kv_share_loops=True,
               head_rank=64)
    model = build_model(cfg)
    model.enable_qat(True); model.set_qat_scale('q15')
    logits, aux = model(torch.tensor([[2, 3, 4]]))
    (logits.square().mean() + aux).backward()
    block = model.blocks[0]
    assert torch.isfinite(logits).all()
    assert block.shared_ffn.gate_proj.weight.grad is not None
    assert block.experts.w_gate_up.grad is not None
    assert torch.isfinite(block.experts.w_gate_up.grad).all()
