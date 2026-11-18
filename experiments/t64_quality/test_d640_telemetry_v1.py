"""CPU coverage for the D640 telemetry added for b-913l.9.1.

MoE: per-layer x per-pass expert count vectors, routed probability mass and dead-expert fraction from the
progress record; Engram: per-log-window touched-row fraction and measured collision rates; plus a two-step
CPU run of the trainer that writes those fields into progress.jsonl. No parameters or state_dict keys change.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.engram_v2 import EngramV2, engram_v2_indices
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.test_t64cs_hybrid import TINY

MOE = dict(TINY, use_moe=True, use_engram=False, moe_telemetry=True, route_mode="per_layer", loops=2)
ENGRAM_SPEC = dict(orders=[2], heads=2, d_head=8, rows=[211], table_bits=8, seed=0)


def _moe_model():
    torch.manual_seed(17)
    model = T64CSHybrid(T64CSConfig(**MOE)).train()
    model.collect_stats = True
    return model


def test_moe_per_pass_counts_mass_and_dead_experts():
    model = _moe_model()
    b, s = 2, 8
    ids = torch.randint(0, 256, (b, s))
    logits, aux = model(ids)
    (logits.square().mean() + 0.01 * aux).backward()
    stats = model.stats_for_log()
    cfg = model.cfg
    passes = cfg.n_groups * cfg.n_physical_layers * cfg.loops
    counts, mass, dead = (stats["moe_expert_counts"], stats["moe_expert_mass"],
                          stats["moe_dead_expert_frac"])
    assert len(counts) == passes == len(mass) == len(dead)
    for label, vec in counts.items():
        assert len(vec) == cfg.num_experts, label
        assert sum(vec) == b * s * cfg.top_k, label          # every routed token counted once per pass
    for label, vec in mass.items():
        assert len(vec) == cfg.num_experts, label
        assert abs(sum(vec) - 1.0) < 1e-4, label              # routed probability mass sums to one
    for label, frac in dead.items():
        assert 0.0 <= frac <= 1.0, label
    assert 0.0 <= stats["moe_dead_expert_frac_window"] <= 1.0
    # per_layer routing reuses the loop-0 experts, so every later pass has the same counts, logged per pass.
    for layer_label in ("g0_l0", "g0_l1"):
        assert counts[f"{layer_label}_p0"] == counts[f"{layer_label}_p1"]
    # stats stay JSON-serializable for progress.jsonl
    json.dumps(stats)


def test_engram_window_fraction_and_measured_collisions():
    eng = EngramV2(d_model=16, vocab_size=64, spec=dict(ENGRAM_SPEC))
    eng.train()
    eng.collect_stats = True
    ids = torch.randint(0, 64, (2, 8))
    x = torch.randn(2, 8, 16)
    eng(x, ids)
    first = eng.read_device_stats()
    assert 0.0 < first["engram_v2_touched_frac_o2"] < 1.0       # window, not cumulative saturation
    assert first["engram_v2_touched_frac_cum_o2"] == first["engram_v2_touched_frac_o2"]
    assert 0.0 <= first["engram_v2_collision_single_head_o2"] <= 1.0
    assert 0.0 <= first["engram_v2_collision_all_heads_o2"] <= 1.0
    # the identical batch is a same-key repeat: no new rows. Collisions are measured against each row's
    # last-written fingerprint, so a repeat can only flag lookups whose row is shared by two distinct
    # n-grams inside this batch (a real collision the first window missed while rows were still empty).
    eng(x, ids)
    second = eng.read_device_stats()
    assert second["engram_v2_touched_frac_o2"] == 0.0
    idx, fp = engram_v2_indices(ids, eng.orders, eng.heads, eng.rows, eng.sentinel, None, eng.seed, with_fp=True)
    shared = total = 0
    for r, f in zip(idx[0], fp[0]):
        keys = {}
        for row, fpv in zip(r.flatten().tolist(), f.flatten().tolist()):
            keys.setdefault(row, set()).add(fpv)
        shared += sum(1 for row in r.flatten().tolist() if len(keys[row]) > 1)
        total += r.numel()
    assert second["engram_v2_collision_single_head_o2"] <= shared / total + 1e-9
    if shared == 0:
        assert second["engram_v2_collision_single_head_o2"] == 0.0
    assert second["engram_v2_touched_frac_cum_o2"] >= first["engram_v2_touched_frac_cum_o2"]
    # a different batch touches rows again; all-head collisions cannot exceed single-head collisions
    eng(x, torch.randint(0, 64, (2, 8)))
    third = eng.read_device_stats()
    assert third["engram_v2_collision_all_heads_o2"] <= third["engram_v2_collision_single_head_o2"] + 1e-9


def test_engram_indices_fingerprint_is_hash_derived():
    ids = torch.tensor([[1, 2, 3, 4]])
    idx, fp = engram_v2_indices(ids, (2,), 2, [211], 304, with_fp=True)
    assert idx[0][0].shape == fp[0][0].shape == (1, 4)
    assert int(fp[0][0].min()) >= 0 and int(fp[0][0].max()) < 32768
    plain = engram_v2_indices(ids, (2,), 2, [211], 304)
    assert all(torch.equal(a, b) for pa, pb in zip(idx, plain) for a, b in zip(pa, pb))


@pytest.mark.parametrize("vector_hash", [False, True])
def test_fast_engram_matches_reference_sampled_collisions_after_resume(vector_hash):
    from experiments.t64_quality.triton_kernels_v1 import engram_v2_forward_fast

    spec = dict(ENGRAM_SPEC, orders=[2, 3], rows=[71, 89])
    ref = EngramV2(d_model=16, vocab_size=64, spec=spec).train()
    fast = EngramV2(d_model=16, vocab_size=64, spec=spec).train()
    # Simulate an already saturated checkpoint without checkpointing fingerprints.
    for t in range(len(ref.tables)):
        getattr(ref, f"touched{t}").fill_(True)
    fast.load_state_dict(ref.state_dict(), strict=True)
    rng = torch.Generator().manual_seed(13)
    for collect in (False, True, True):
        ids = torch.randint(0, 64, (2, 32), generator=rng)
        left = torch.randint(0, 64, (2, 1), generator=rng)
        x = torch.randn(2, 32, 16, generator=rng)
        ref.collect_stats = fast.collect_stats = collect
        expected, _ = ref(x, ids, left)
        result, _ = engram_v2_forward_fast(
            fast, x, ids, left, use_inplace_grad=False, use_fast_ops=False,
            use_vector_hash=vector_hash, defer_touched=False,
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        stats = fast.read_device_stats(reset=False)
        assert stats == fast.read_device_stats() == ref.read_device_stats()
        for n in spec["orders"]:
            assert stats[f"engram_v2_touched_frac_o{n}"] == 0
            assert stats[f"engram_v2_touched_frac_cum_o{n}"] == 1
            assert stats[f"engram_v2_collision_positions_o{n}"] == (ids.numel() if collect else 0)
            assert stats[f"engram_v2_collision_lookups_o{n}"] == (ids.numel() * ref.heads if collect else 0)
    for n in spec["orders"]:
        assert 0 < stats[f"engram_v2_collision_single_head_o{n}"] < 1
        assert 0 < stats[f"engram_v2_collision_all_heads_o{n}"] < 1
        assert fast.read_device_stats(reset=False)[f"engram_v2_collision_positions_o{n}"] == 0


def test_telemetry_buffers_leave_state_dict_unchanged():
    eng = EngramV2(d_model=16, vocab_size=64, spec=dict(ENGRAM_SPEC))
    keys = set(eng.state_dict())
    assert not [k for k in keys if k.startswith("window_touched") or k.startswith("fp")]
    clone = EngramV2(d_model=16, vocab_size=64, spec=dict(ENGRAM_SPEC))
    clone.load_state_dict(eng.state_dict(), strict=True)      # live checkpoint format still loads
    assert keys == set(clone.state_dict())


# --- tiny CPU run of the trainer that writes the new fields ------------------------------------------------
TRAIN_ARCH = dict(d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                  n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                  num_experts=2, expert_ffn_hidden=8, top_k=1, capacity_factor=2.0,
                  use_moe=True, use_engram=False, engram_v2=dict(ENGRAM_SPEC), moe_telemetry=True)


def _write_tiny_export(root: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    data_dir = root / "data"
    (data_dir / "tokenizer").mkdir(parents=True)
    vocab = {"<|endoftext|>": 0}
    vocab.update({f"w{i}": i for i in range(1, 16384)})
    Tokenizer(WordLevel(vocab, unk_token="w1")).save(str(data_dir / "tokenizer" / "tokenizer.json"))
    train = np.tile(np.arange(1, 32, dtype=np.uint16), 8)
    train[0] = 0
    train.tofile(data_dir / "train_0000.bin")
    train.tofile(data_dir / "val.bin")
    (data_dir / "export_manifest.json").write_text(json.dumps({
        "tokenizer": {"vocab_size": 16384, "dtype": "uint16"},
        "training_sharding": {"tokens_per_shard": 25_000_000},
    }), encoding="utf-8")
    return data_dir


@pytest.mark.parametrize("optimized_d640", [False, True])
def test_tiny_cpu_trainer_run_writes_new_fields(optimized_d640):
    if optimized_d640:
        from experiments.t64_quality import train_t64cs_d640 as trainer
    else:
        from experiments.t64_quality import train_t64cs as trainer
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = _write_tiny_export(root)
        save = root / "run"
        argv = ["train_t64cs.py", "--data-dir", str(data_dir), "--save-dir", str(save),
                "--batch-size", "2", "--seq-len", "8", "--mix", "fineweb=1.0", "--device", "cpu",
                "--no-persona-eval", "--log-every", "1", "--val-every", "100", "--val-seqs", "1",
                "--ckpt-every", "100", "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
                "--arch", json.dumps(TRAIN_ARCH), "--steps", "2",
                "--moe-telemetry-log-only", "--device-telemetry"]
        if optimized_d640:
            argv += ["--engram-vector-hash", "--defer-telemetry", "--s2-no-sync"]
        previous, old_threads = sys.argv, torch.get_num_threads()
        sys.argv = argv
        torch.set_num_threads(1)
        try:
            trainer.main()
        finally:
            torch.set_num_threads(old_threads)
            sys.argv = previous
        lines = [json.loads(ln) for ln in (save / "progress.jsonl").read_text().splitlines() if ln.strip()]
    assert lines
    rec = lines[-1]
    assert "moe_expert_counts" in rec and "moe_expert_mass" in rec and "moe_dead_expert_frac" in rec
    assert "moe_dead_expert_frac_window" in rec
    assert "engram_v2_touched_frac" in rec and "engram_v2_touched_frac_cum" in rec
    assert "engram_v2_collision_all_heads_o2" in rec and "engram_v2_collision_single_head_o2" in rec
    for vec in rec["moe_expert_counts"].values():
        assert sum(vec) == 2 * 8 * TRAIN_ARCH["top_k"]
    assert 0.0 < rec["engram_v2_touched_frac_o2"] < 1.0
    assert rec["engram_v2_collision_positions_o2"] == 16
    assert rec["engram_v2_collision_lookups_o2"] == 16 * ENGRAM_SPEC["heads"]
    assert 0.0 <= rec["engram_v2_collision_single_head_o2"] < 1.0
    assert 0.0 <= rec["engram_v2_collision_all_heads_o2"] < 1.0
