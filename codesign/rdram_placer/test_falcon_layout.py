"""Tests for the Falcon layout mode: geometry, three plans, fail-closed tiers."""
import json
import struct
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import falcon_fixed_costs  # noqa: E402
import falcon_layout as fl  # noqa: E402
from check_ledger import check_ledger  # noqa: E402
from optimize import InfeasiblePlacement  # noqa: E402

HF = Path('/Volumes/NVM/models/huggingface/hub/models--tiiuae--Falcon-H1-Tiny-90M-Instruct')
CONFIG = {'num_hidden_layers': 2, 'num_key_value_heads': 1, 'head_dim': 2,
          'mamba_d_ssm': 4, 'mamba_n_heads': 1, 'mamba_d_head': 2,
          'mamba_d_state': 2, 'mamba_d_conv': 4, 'mamba_n_groups': 1,
          'max_position_embeddings': 128}
TENSORS = {
    'model.embed_tokens.weight': [100, 4],
    'model.final_layernorm.weight': [4],
    'model.layers.0.mamba.A_log': [2],
    'model.layers.0.mamba.conv1d.weight': [6, 1, 4],
    'model.layers.0.mamba.in_proj.weight': [64, 4],
    'model.layers.0.self_attn.q_proj.weight': [4, 4],
}
W4 = {'bits': 4, 'group_size': 64, 'scale_bytes': 2}
V16 = {'bits': 16, 'group_size': 0, 'scale_bytes': 0}


def make_snapshot(tmp_path, tensors=TENSORS, config=CONFIG):
    offset, header = 0, {'__metadata__': {'format': 'pt'}}
    for name, shape in tensors.items():
        n = 1
        for d in shape:
            n *= d
        header[name] = {'dtype': 'BF16', 'shape': shape,
                        'data_offsets': [offset, offset + 2 * n]}
        offset += 2 * n
    blob = json.dumps(header).encode()
    path = tmp_path / 'model.safetensors'
    path.write_bytes(struct.pack('<Q', len(blob)) + blob + b'\0' * offset)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    (tmp_path / 'tokenizer.json').write_bytes(b'tok' * 5)
    return path


def make_plan(tmp_path, sc64=1 << 20, activations=4096, plans=None):
    plan = {'schema_version': 'falcon-format-plan-v1',
            'tiers': {'rdram_bytes': 8 * 1024 * 1024, 'sc64_sdram_bytes': sc64},
            'runtime': {'context_length': 4, 'activations_bytes': activations,
                        'staging_slots': 2, 'staging_slot_bytes': 512},
            'tokenizer': {'path': str(tmp_path / 'tokenizer.json')},
            'plans': plans or [
                {'id': 'a', 'classes': {'matrix': W4, 'embed': W4, 'vector': V16}},
                {'id': 'b', 'classes': {'matrix': W4, 'embed': W4, 'vector': V16},
                 'upgrade': {'classes': ['matrix', 'embed'], 'bits': 8,
                             'group_size': 64, 'scale_bytes': 2}},
                {'id': 'c', 'classes': {'matrix': {'bits': 8, 'group_size': 64,
                                                   'scale_bytes': 2},
                                        'embed': {'bits': 8, 'group_size': 64,
                                                  'scale_bytes': 2},
                                        'vector': V16}, 'overflow': 'sd'}]}
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    return path


def run(tmp_path, snapshot, plan_path, fixed=None):
    plan, costs, runtime, capacities, tokenizer = fl.load_inputs(plan_path, fixed)
    config = fl.read_config(snapshot)
    geometry = fl.read_geometry(snapshot)
    return [fl.plan_layout(spec, geometry, config, costs, capacities, runtime, tokenizer)
            for spec in plan['plans']]


def test_geometry_and_known_byte_totals():
    if not HF.exists():
        pytest.skip('HF snapshot absent')
    geom = fl.read_geometry(HF)
    assert geom['total_elements'] == 91_131_072
    assert next(t['elements'] for t in geom['tensors']
                if t['name'] == 'model.embed_tokens.weight') == 16_777_216
    assert sum(t['elements'] for t in geom['tensors'] if t['class'] == 'vector') == 134_336
    # Recheck the lead's arithmetic on the full parameter count (all bytes counted).
    assert fl.format_bytes(91_131_072, {'bits': 8, 'group_size': 64, 'scale_bytes': 2}) == 93_978_918
    assert fl.format_bytes(91_131_072, {'bits': 6, 'group_size': 64, 'scale_bytes': 2}) == 71_196_150
    assert fl.format_bytes(91_131_072, {'bits': 4, 'group_size': 64, 'scale_bytes': 2}) == 48_413_382
    matrix = geom['total_elements'] - 134_336
    assert fl.format_bytes(matrix, {'bits': 8, 'group_size': 64, 'scale_bytes': 2}) == 93_840_384


def test_three_plans_manifest_ledger_and_tokenizer():
    if not HF.exists():
        pytest.skip('HF snapshot absent')
    plan_path = HERE / 'falcon_format_plan.json'
    outs = run(Path('/tmp'), HF, plan_path)
    assert [p['id'] for p in outs] == ['a-all-w4-g64', 'b-mixed-w8-w4-g64',
                                       'c-w8-g64-sd-overflow']
    by_id = {p['id']: p for p in outs}
    assert by_id['a-all-w4-g64']['tier_totals']['sd']['used_bytes'] == 0
    assert by_id['b-mixed-w8-w4-g64']['tier_totals']['sd']['used_bytes'] == 0
    assert by_id['c-w8-g64-sd-overflow']['tier_totals']['sd']['used_bytes'] > 0
    for p in outs:
        assert p['check_ledger'] == 'PASS_PARTITION_ONLY'
        assert p['ssm_fp32_fits'] is True
        rows = p['rdram_ledger']['rows']
        assert rows[0]['start'] == fl.RDRAM_BASE
        assert rows[-1]['end'] == fl.RDRAM_BASE + fl.RDRAM_BYTES
        assert rows[-1]['name'] == 'HEAP'
        assert check_ledger(p['rdram_ledger'])['verdict'] == 'PASS_PARTITION_ONLY'
        assert all(t['tier'] != 'sd' or t['offset_bytes'] % fl.SD_ALIGN == 0
                   for t in p['tensors'])
        assert p['tier_totals']['sc64_sdram']['used_bytes'] <= 64 * 1024 * 1024


def test_deterministic_output(tmp_path):
    snap = make_snapshot(tmp_path)
    plan = make_plan(tmp_path)
    first = json.dumps(run(tmp_path, snap, plan))
    second = json.dumps(run(tmp_path, snap, plan))
    assert first == second
    assert json.loads(first)[0]['tensors'] == json.loads(first)[0]['tensors']


def test_tokenizer_first_in_sc64_and_weights_fill(tmp_path):
    snap = make_snapshot(tmp_path)
    outs = run(tmp_path, snap, make_plan(tmp_path, sc64=700))
    a = next(p for p in outs if p['id'] == 'a')
    assert a['tokenizer']['tier'] == 'sc64_sdram'
    assert a['tokenizer']['offset_bytes'] == 0
    assert a['tier_totals']['sc64_sdram']['tokenizer_bytes'] == 15
    # 200 B cannot hold the tokenizer plus every W8 tensor, so plan c spills.
    c = next(p for p in outs if p['id'] == 'c')
    assert c['tier_totals']['sd']['used_bytes'] > 0
    assert all(t['offset_bytes'] % fl.SD_ALIGN == 0
               for t in c['tensors'] if t['tier'] == 'sd')


def test_mixed_upgrade_largest_first(tmp_path):
    snap = make_snapshot(tmp_path)
    mixed = {'id': 'b', 'classes': {'matrix': W4, 'embed': W4, 'vector': V16},
             'upgrade': {'classes': ['matrix', 'embed'], 'bits': 8,
                         'group_size': 64, 'scale_bytes': 2}}
    outs = run(tmp_path, snap, make_plan(tmp_path, sc64=700, plans=[mixed]))
    b = next(p for p in outs if p['id'] == 'b')
    embed = next(t for t in b['tensors'] if t['name'] == 'model.embed_tokens.weight')
    inp = next(t for t in b['tensors']
               if t['name'] == 'model.layers.0.mamba.in_proj.weight')
    assert embed['format']['bits'] == 8
    assert inp['format']['bits'] == 4
    assert b['upgraded_tensors'] == 1


def test_fail_closed_sdram_overflow(tmp_path):
    snap = make_snapshot(tmp_path)
    plan = make_plan(tmp_path, sc64=40, plans=[
        {'id': 'x', 'classes': {'matrix': W4, 'embed': W4, 'vector': V16}}])
    with pytest.raises(InfeasiblePlacement):
        run(tmp_path, snap, plan)


def test_fail_closed_rdram_even_fp16(tmp_path):
    snap = make_snapshot(tmp_path)
    plan = make_plan(tmp_path, activations=9 * 1024 * 1024 - 512 * 1024)
    with pytest.raises(InfeasiblePlacement):
        run(tmp_path, snap, plan)


def test_fixed_costs_snapshot_and_elf_parser(tmp_path):
    costs = falcon_fixed_costs.load()
    assert costs['components']['code'] > 0
    assert falcon_fixed_costs.total_bytes(costs) > 0
    elf = tmp_path / 'mini.elf'
    elf.write_bytes(build_elf())
    parsed, alloc = falcon_fixed_costs.read_elf(elf)
    assert parsed['code'] == 0x200
    assert parsed['data'] == 0x100
    assert parsed['bss'] == 0x300
    assert parsed['image_end'] == 0x80000600
    assert {s['name'] for s in alloc} == {'.text', '.data', '.sbss', '.bss'}


def build_elf():
    """Minimal big-endian 32-bit ELF carrying four allocated sections."""
    sections = [('.text', 0x80000000, 0x200), ('', 0, 0),
                ('.shstrtab', 0, 0), ('.data', 0x80000200, 0x100),
                ('.sbss', 0x80000300, 0x100), ('.bss', 0x80000400, 0x200)]
    names = b'\0.text\0.shstrtab\0.data\0.sbss\0.bss\0'
    name_off = {name: names.index(name.encode() + b'\0') if name else 0
                for name, _, _ in sections}
    body = 0x200
    shoff = body + len(names)
    headers = b''
    for name, addr, size in sections:
        flags = 0x6 if name == '.text' else (0x2 if name == '.shstrtab' else 0x3)
        payload = body if name == '.shstrtab' else 0
        headers += struct.pack('>10I', name_off[name], 1, flags, addr,
                               payload, len(names) if name == '.shstrtab' else size,
                               0, 0, 0, 0)
    ident = b'\x7fELF\x01\x02\x01' + b'\0' * 9
    elf = ident + struct.pack('>HHIIIIIHHHHHH', 2, 8, 1, 0x80000000, 0, shoff,
                              0x20002001, 52, 0, 0, 40, len(sections), 2)
    return elf + b'\0' * (body - len(elf)) + names + headers
