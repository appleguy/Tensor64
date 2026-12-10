"""HOST checks for C2K-v2 launch plans, routing, observation and binary rows."""
import hashlib
import itertools
import json
import struct

import numpy as np
import pytest
import torch

from experiments.t64_quality.engram_v2 import (
    EngramV2, engram_v2_indices, engram_v2_layout, fake_quant_rows, hash_multipliers,
)
from experiments.t64_quality.moe_lookahead import sticky_routing
from experiments.t64_quality.t64cs_hybrid import T64CSConfig
from scripts import export_c2k_engram as packed
from scripts import train_c2k_canonical as train
from scripts.export_cdb3_x5v6_v1 import pack_table


V = 8
SPEC = dict(orders=[2, 3, 4], heads=[1, 2, 1], rows=[V * (V + 1), 17, 29],
            d_head=8, exact_bigram=True, table_bits=8, seed=3, stored_scale=True)


def test_default_c2k_config_is_byte_identical():
    # ARCH byte digest from retained canonical trainer, landed verbatim as
    # 73361471a. Insertion order and float representation are included.
    expected = "fa4c5bca6c581573db9490bef580f81ca8b55bce9e5877598f0c61a3a8e931a9"
    cfg = train.resolve_arch()
    assert hashlib.sha256(json.dumps(cfg, separators=(",", ":")).encode()).hexdigest() == expected
    _, overrides = train.read_proxy("baseline")
    assert train.resolve_arch(overrides) == cfg
    assert "loops_per_group" not in cfg


def _oracle(ts, order, head, rows, seed):
    m = hash_multipliers(order, head, seed)
    h = 0
    for x, a in zip(ts, m):
        h ^= (x * a) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * m[-1]) & 0xFFFFFFFF
    return (h ^ (h >> 13)) % rows


def test_exact_bigram_is_injective_including_bos_and_pad():
    t = list(itertools.product(range(V + 1), range(V)))
    x = torch.tensor([[cur] for _, cur in t])
    left = torch.tensor([[prev] for prev, _ in t])
    ids = engram_v2_indices(x, [2], [1], [V * (V + 1)], V, left, exact_bigram=True)
    assert ids[0][0].flatten().tolist() == list(range(V * (V + 1)))
    with pytest.raises(ValueError, match="one head"):
        engram_v2_layout({**SPEC, "heads": [2, 2, 1]}, V)


def test_mixed_head_indices_follow_scalar_oracle_and_chunk_continuation():
    orders, counts, rows = engram_v2_layout(SPEC, V)
    x = torch.tensor([[1, 2, 3, 4, 0, 5, 6, 7]])
    args = (orders, counts, rows, V)
    kw = dict(seed=3, doc_bos=0, exact_bigram=True)
    y, fp, keys = engram_v2_indices(x, *args, **kw, with_keys=True, with_fp=True)
    assert [len(h) for h in y] == [1, 2, 1]
    assert not fp[0][0].any()
    for pos in range(x.numel()):
        for i, n in enumerate(orders):
            prev = ([V] * (n - 1) + x[0, :pos + 1].tolist())[-n:]
            if 0 in prev:
                for k in range(len(prev) - 1 - prev[::-1].index(0)):
                    prev[k] = V
            assert keys[i][0, pos].item() == sum(t * (V + 1)**j for j, t in enumerate(reversed(prev)))
            for h in range(counts[i]):
                want = prev[0] * V + prev[-1] if n == 2 else _oracle(prev, n, h, rows[i], 3)
                assert y[i][h][0, pos].item() == want
    z = engram_v2_indices(x[:, 6:], *args, left_ctx=x[:, 3:6], **kw)
    for a, b in zip(y, z):
        assert all(torch.equal(c[:, 6:], d) for c, d in zip(a, b))


def test_variable_layout_device_reference_and_sparse_host_agree():
    host = train.EngramHost(16, V, SPEC).eval()
    dev = EngramV2(16, V, SPEC).eval()
    torch.nn.init.normal_(host.v_proj.weight, std=0.02)
    missing, unexpected = dev.load_state_dict(host.state_dict(), strict=False)
    assert set(missing) == {f"touched{k}" for k in range(4)} and not unexpected
    x = torch.randn(2, 6, 16)
    tokens = torch.randint(V, (2, 6))
    out, gate = host(x, tokens)
    dev_out, dev_gate = dev(x, tokens)
    # RMS multiplication order differs by a rounding operation between modules.
    torch.testing.assert_close(out, dev_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gate, dev_gate)
    dev.train()(x, tokens)
    assert "engram_v2_collision_all_heads_o4" in dev.read_device_stats()


def test_sparse_observation_counts_coalesced_updates_and_collisions(tmp_path):
    host = train.EngramHost(16, V, SPEC).train()
    host.observation = o = train.EngramObservation(host.tables, row_sample=1)
    opt = train.SparseTableAdam(host.tables, observation=o)
    torch.nn.init.normal_(host.v_proj.weight, std=0.10)
    x = torch.randn(2, 8, 16)
    ids = torch.arange(8).repeat(2, 1)
    o.sample_gate = True
    for _ in range(2):
        y, _ = host(x, ids)
        y.square().mean().backward()
    opt.step(1e-2)
    rec = o.report(host)
    t = rec["tables"][0]
    assert t["cumulative_update_count_hist"] == {0: V * (V + 1) - 8, 1: 8}
    counts = tmp_path / "engram-row-updates.npz"
    o.save_update_counts(counts, 5, 4)
    with np.load(counts) as arrays:
        assert arrays["step"] == 5 and arrays["segment_start_step"] == 4
        assert arrays["table_0"].tolist() == o.updates[0].tolist()
    assert t["window_sampled_lookups"] == 32 and t["window_mean_top1_share"] == 1
    assert t["norm_from_start_abs_mean"] > 0
    assert set(rec["gate"]) >= {"gate_mean", "o4_gate_mean_without", "o4_gate_abs_change"}
    # A controlled hash-row collision, 3 lookups for one key, 1 for another.
    o.observe_lookup(1, torch.tensor([2, 2, 2, 2]), torch.tensor([7, 8, 7, 7]))
    t = o.report(host)["tables"][1]
    assert t["window_mean_top1_share"] == t["window_dominant_token_share"] == 0.75


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_packed_rows_and_projection_roundtrip(bits, tmp_path):
    host = train.EngramHost(16, V, {**SPEC, "d_head": 64})
    state = {f"engram.{k}": v.detach() for k, v in host.state_dict().items()}
    out = tmp_path / "pack"
    spec = {**SPEC, "d_head": 64}
    m = packed.write_pack(state, spec, V, out, bits=bits)
    ref = packed.PackedEngramRows(out)
    assert m["table_bits"] == bits and m["tables"][0]["index"] == "previous*vocab+current"
    assert m["tables"][1]["offset"] == m["tables"][0]["byte_length"]
    for k in m["aux"]:
        assert torch.equal(ref.read_aux(k), state[f"engram.{k}.weight"])
    for i, t in enumerate(host.tables):
        ids = torch.tensor([0, 2, len(t) - 1])
        expected = fake_quant_rows(t[ids], bits, stored_scale=True) if bits < 16 else t[ids].half().float()
        assert torch.equal(ref.read_rows(i, ids), expected)
    assert ref.indices(torch.tensor([[1, 4]]))[0][0].tolist() == [[V + 1 + V * (V - 1), V + 4]]


def test_4bit_sector_encoding_legacy_abi():
    # Row codes [-7,+7,+1,-1] with exact scale 2^-10. Top nibble is even index.
    a = torch.tensor([[-7, 7, 1, -1] + [0] * 60]).float() / 1024
    payload = packed.encode_rows(a, 4).tobytes()
    assert payload[:2] == b"\x1f\x97"
    assert payload[2:32] == b"\x88" * 30
    assert payload[32:34] == struct.pack(">e", 1 / 1024)
    assert payload[34:] == b"\0" * (512 - 34)


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_pack_row_bytes_match_fixed_cdb3(bits):
    w = torch.randn(32, 64, generator=torch.Generator().manual_seed(8)) * 0.025
    w[0].zero_()
    w[-1].mul_(1e-8)
    assert packed.encode_rows(w, bits).tobytes() == pack_table(w, bits)[0]


def test_proxy_checks_physical_slot_before_cuda(monkeypatch):
    def query(args, **kw):
        assert args[:3] == ["nvidia-smi", "-i", "1"]
        return "GPU-slot1uuid, NVIDIA GeForce RTX 3070\n"
    monkeypatch.setattr(train.subprocess, "check_output", query)
    train.validate_proxy_gpu("GPU-slot1uuid", 2464)
    with pytest.raises(ValueError, match="physical slot 1"):
        train.validate_proxy_gpu("GPU-other", 2464)
    with pytest.raises(ValueError, match="allocator cap"):
        train.validate_proxy_gpu("GPU-slot1uuid", 2465)


def test_proxy_evaluation_keeps_the_same_validation_window(tmp_path):
    arch = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, n_groups=2,
                num_experts=3, expert_ffn_hidden=16, shared_ffn_hidden=24,
                loops_per_group=[1, 3], max_seq_len=8)
    spec = {**SPEC, "exact_bigram": False, "rows": [37, 41, 47]}
    model = train.make_model({**arch, "engram_v2": spec}, proxy=True)
    path = tmp_path / "val.bin"
    np.arange(256, dtype=np.uint16).tofile(path)
    loader = train.BinLoader(path, 8, 1, seed=1)
    start = loader.pos
    first = train.evaluate(model, loader, n_tokens=8, proxy=True)
    assert loader.pos == start
    assert first == train.evaluate(model, loader, n_tokens=8, proxy=True)


def test_sticky_gradient_is_causal_masked_and_improves_reuse_score():
    logits = torch.tensor([[[3., 0.], [0., 3.], [2., 0.]], [[0., 3.], [2., 0.], [0., 3.]]],
                          requires_grad=True)
    probs = logits.softmax(-1)
    chosen = probs.argmax(-1, keepdim=True)
    pairs = torch.tensor([[1, 0], [0, 0]], dtype=torch.bool)
    loss, reuse = sticky_routing(probs, chosen, pairs)
    assert reuse == 0
    loss.backward()
    assert logits.grad[0, 1, 0] < 0 < logits.grad[0, 1, 1]
    assert (logits.grad[0, [0, 2]] == 0).all() and (logits.grad[1] == 0).all()
    better = (logits.detach() - logits.grad).softmax(-1)
    after, _ = sticky_routing(better, chosen, pairs)
    assert after < loss


def test_sticky_training_forward_preserves_logits_and_adds_aux():
    arch = dict(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, n_groups=2,
                num_experts=3, expert_ffn_hidden=16, shared_ffn_hidden=24,
                loops_per_group=[1, 3], max_seq_len=8, engram_v2=SPEC)
    m = train.make_model(arch, vocab=V, proxy=True).train()
    tokens = torch.tensor([[1, 2, 3, 0, 4, 5, 6, 7]])
    base, aux = m(tokens)
    m.moe_sticky_aux_weight = 2.0
    out, sticky_aux = m(tokens)
    assert torch.equal(base, out) and sticky_aux > aux
    assert m.last_stats["effective_steps_executed"] == 8
    assert m.last_stats["router_sticky_loss"] > 0
    sticky_aux.backward()
    assert m.routers[0].weight.grad.abs().sum() > 0


def test_shipped_proxy_geometry_budget():
    def cfg(name):
        opts, arch = train.read_proxy(name)
        assert 500_000_000 <= opts["tokens"] <= 1_000_000_000
        assert opts["cuda_cap_mib"] * 2**20 < 3_000_000_000
        return T64CSConfig(vocab_size=train.VOCAB, **train.resolve_arch(arch))

    def layer_cost(c, k):
        d = c.d_model
        return d * (2*d + 2*c.n_kv_heads*c.head_dim + 3*c.shared_ffn_hidden + 3*k*c.expert_ffn_hidden)

    def compute(c):
        # Worst-case dense (not triangle-discounted) attention MACs per token.
        score = 2 * c.max_seq_len * c.n_heads * c.head_dim
        return c.n_steps * (layer_cost(c, c.top_k) + score)

    base = cfg("baseline")
    for name, loops in {"loops-22223": (2, 2, 2, 2, 3), "loops-12223": (1, 2, 2, 2, 3),
                        "loops-11223": (1, 1, 2, 2, 3)}.items():
        arm = cfg(name)
        assert arm.group_loop_counts == loops
        assert compute(arm) <= compute(base)
        assert train.loops_for_training(arm, "loops", 0.0, 0.4) == 3
    fine = cfg("top2-e20-f320")
    assert fine.top_k == 2 and fine.num_experts == 20 and fine.expert_ffn_hidden == 320
    assert layer_cost(fine, fine.num_experts) == layer_cost(base, base.num_experts)
    assert layer_cost(fine, fine.top_k) == layer_cost(base, base.top_k)
    six = cfg("groups-6x2")
    assert six.group_loop_counts == (2,) * 6
    def trunk(c):
        d = c.d_model
        return (c.n_groups * c.n_physical_layers * (layer_cost(c, c.num_experts) + 2*d + d*c.num_experts)
                + d * (c.n_steps + c.vocab_size + 3))
    assert abs(trunk(six) - trunk(base)) == 2048
