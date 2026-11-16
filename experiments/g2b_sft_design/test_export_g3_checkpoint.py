import struct
import numpy as np
import torch
import pytest
from experiments.g2b_sft_design import export_g3_checkpoint as ex
from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.t64_quality.model import fake_quantize_tile_int4
from scripts import x5v6_moe as moe
from scripts.export_cdb3_x5v6_v1 import dequantize_matrix


@pytest.mark.parametrize("shared,expert", [(448,384), (704,640)])
def test_trained_group_and_resident(shared, expert):
    torch.manual_seed(17)
    cfg = dict(vocab_size=64, d_model=512, n_heads=8, n_kv_heads=2, head_dim=64,
        max_seq_len=256, n_groups=1, n_physical_layers=2, loops=2,
        shared_ffn_hidden=shared, expert_ffn_hidden=expert, num_experts=2, top_k=1,
        use_moe=True, use_engram=False)
    m = build_model(cfg)
    b = ex.layer_group(m, 0); layout = moe.validate_group(b, 2, expert)
    assert len(layout) == 2
    e = layout[0]['expert_off']; code = b[e:e+expert*512//2]
    scale_off = e + expert*512//2; scale = b[scale_off:scale_off+expert*512//256]
    actual = dequantize_matrix(code, scale, (expert, 512))
    original = m.blocks[0].experts.w_gate_up[0, :, :expert].t().contiguous()
    assert torch.equal(actual, fake_quantize_tile_int4(original, scale_mode='q15'))
    b = ex.resident(m, 256)
    assert b[:8] == b'T64X5R01'
    assert struct.unpack_from('>II', b, 32)[1] == 2048
    assert struct.unpack_from('>II', b, 40)[1] == 256*128
    with pytest.raises(ValueError, match='context'): ex.resident(m, 512)


def test_raw_rows_to_trained_bank_with_subnormal(tmp_path):
    from codesign.tools.sol11_sd_bank import build
    from experiments.g2b_sft_design.export_checkpoint_intermediate import _raw_rows
    ck = tmp_path/'checkpoint'; ck.write_bytes(b'test checkpoint')
    rows=[]
    for i in range(8):
        p=tmp_path/f'{i}.rows34'
        _raw_rows(torch.zeros((17+i,64)), p); rows.append(p)
    geometry=dict(rows=[17+i for i in range(8)], slots=15, stride=34,
                  exact_fp16=True, architecture_sha256='a'*64)
    output=tmp_path/'bank'
    meta=build(ck, rows, output, synthetic=False, geometry=geometry)
    assert meta['rows_per_sector'] == 15 and meta['tables'][7]['rows'] == 24
    data=output.read_bytes(); assert data[32:34] == b'\x00\x01'
    assert data[510:512] == b'\0\0'


def test_common_assets_shapes_and_trained_head():
    from types import SimpleNamespace as N
    class P:
        def __init__(self, t): self.weight = t
    z = torch.zeros
    model = N(cfg=N(vocab_size=16384, d_model=512, head_rank=128, head_tied_input=False,
                    max_seq_len=256, rope_base=10000.),
              embedding=P(z(16384,512)), head_a=z(512,128), head_b=z(128,16384),
              final_norm=P(torch.ones(512)),
              engram=N(k_proj=P(z(512,512)), v_proj=P(z(512,512)),
                       h_norm=P(torch.ones(512)), k_norm=P(torch.ones(512))),
              lookahead=N(default_h=z(512), early_norm=P(torch.ones(512))),
              routers=[P(z(10,512)) for _ in range(10)])
    model.head_a[0,0] = 0.5
    assets = ex.common_assets(model, 256)
    assert len(assets['g3_rows.bin']) == 4456448
    assert len(assets['z3_head.bin']) == 1089792
    assert len(assets['engram_kv_fused.bin']) == 264192
    assert len(assets['g3_router.bin']) == 208896
    assert len(assets['engram_norms.bin']) == 4096
    head = assets['z3_head.bin']
    a = dequantize_matrix(head[:32768], head[32768:33024], (128,512))
    assert torch.equal(a, fake_quantize_tile_int4(model.head_a.t().contiguous(), scale_mode='q15'))


def test_tiny_checkpoint_geometry_is_not_accepted_as_production(tmp_path):
    from pathlib import Path
    cfg = dict(vocab_size=64, d_model=64, n_heads=1, n_kv_heads=1, head_dim=64,
               n_groups=1, n_physical_layers=1, loops=1, shared_ffn_hidden=64,
               expert_ffn_hidden=64, num_experts=2, top_k=1, use_moe=True, use_engram=False,
               engram_v2=dict(orders=[2,3], heads=1, d_head=64, rows=[17,29], table_bits=4))
    m = build_model(cfg); ck = tmp_path/'tiny'; ck.write_bytes(b'tiny')
    arch = Path(__file__).with_name('architecture_ffnA.json')
    with pytest.raises(ValueError, match='FFN widths'):
        ex.export(m, ck, arch, ck, '0'*64, 256, tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_d640_e10_8k_assets_and_group():
    from types import SimpleNamespace as N
    from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import sizes
    from scripts import build_heldout_x5_pingpong_v3 as base

    class P:
        def __init__(self, t): self.weight = t

    torch.manual_seed(23)
    cfg = dict(vocab_size=64, d_model=640, n_heads=8, n_kv_heads=2, head_dim=64,
               max_seq_len=256, n_groups=1, n_physical_layers=2, loops=2,
               shared_ffn_hidden=576, expert_ffn_hidden=512, num_experts=10, top_k=1,
               use_moe=True, use_engram=False)
    m = build_model(cfg)
    try:
        b = ex.layer_group(m, 0)
        layout = moe.validate_group(b, 10, 512)
        assert len(layout) == 2
        e = layout[0]['expert_off']
        code = b[e:e + 512 * 640 // 2]
        scale_off = e + 512 * 640 // 2
        scale = b[scale_off:scale_off + (512 // 8) * (640 // 64) * 2]
        actual = dequantize_matrix(code, scale, (512, 640))
        original = m.blocks[0].experts.w_gate_up[0, :, :512].t().contiguous()
        assert torch.equal(actual, fake_quantize_tile_int4(original, scale_mode='q15'))
    finally:
        base.set_d_model(512)

    z = torch.zeros
    model = N(cfg=N(vocab_size=8192, d_model=640, head_rank=128, head_tied_input=False,
                    max_seq_len=256, rope_base=10000.),
              embedding=P(z(8192, 640)), head_a=z(640, 128), head_b=z(128, 8192),
              final_norm=P(torch.ones(640)),
              engram=N(k_proj=P(z(640, 512)), v_proj=P(z(640, 512)),
                       h_norm=P(torch.ones(640)), k_norm=P(torch.ones(640))),
              lookahead=N(default_h=z(640), early_norm=P(torch.ones(640))),
              routers=[P(z(10, 640)) for _ in range(10)])
    assets = ex.common_assets(model, 256)
    expected = sizes(640, 10, 8192)
    for name in ('g3_rows.bin', 'z3_head.bin', 'engram_kv_fused.bin', 'engram_norms.bin', 'g3_router.bin'):
        assert len(assets[name]) == expected[name]
    assert len(assets['x5_resident.bin']) == 68160
    assert (ex.D640_ARCH_SHA, ex.D640_TOKENIZER_SHA) in ex.ALLOWED_ARCH_TOKENIZER
