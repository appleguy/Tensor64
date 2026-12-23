"""Reference-decoder equivalence tests (numpy only; real pack optional)."""
import os

import numpy as np
import pytest

from trainer_core.l1 import decoder

REFINEMENT = 64


class _Rows:
    """Zero Engram rows with the real bank count and a cheap slice/index."""

    shape = (8388608, 32)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return np.zeros((item.stop - item.start, 32), dtype=np.float16)
        return np.zeros((len(item), 32), dtype=np.float16)


def _state():
    rng = np.random.default_rng(51)

    def weight(*shape, scale=0.02):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    model = {"embedding.weight": weight(2048, 512)}
    for index in range(3):
        for name in "qo":
            model[f"dense.{index}.attention.{name}.weight"] = weight(512, 512)
        for name in "kv":
            model[f"dense.{index}.attention.{name}.weight"] = weight(256, 512)
        model[f"dense.{index}.ffn.gate.weight"] = weight(1152, 512)
        model[f"dense.{index}.ffn.up.weight"] = weight(1152, 512)
        model[f"dense.{index}.ffn.down.weight"] = weight(512, 1152, scale=0.0004)
    for index in range(5):
        for name in "qo":
            model[f"core.{index}.attention.{name}.weight"] = weight(512, 512)
        for name in "kv":
            model[f"core.{index}.attention.{name}.weight"] = weight(256, 512)
        model[f"core.{index}.router.weight"] = weight(29, 512, scale=0.05)
        for name in "gate", "up":
            model[f"core.{index}.{name}"] = weight(29, 512, 512)
        model[f"core.{index}.down"] = weight(29, 512, 512, scale=0.0004)
        for adapter in range(2):
            model[f"core.{index}.adapters.{adapter}.0.weight"] = weight(64, 512)
            model[f"core.{index}.adapters.{adapter}.1.weight"] = weight(512, 64, scale=0.001)
    model["wide.gate.weight"] = weight(REFINEMENT, 512)
    model["wide.up.weight"] = weight(REFINEMENT, 512)
    model["wide.down.weight"] = weight(512, REFINEMENT, scale=0.003)
    model["engram.key.weight"] = weight(512, 256)
    model["engram.value.weight"] = weight(512, 256, scale=0.003)
    model["engram.rows.weight"] = _Rows()
    model["engram.filter"] = np.zeros((4, 256), np.float32)
    model["attention_gain"] = np.ones((18, 512), np.float32)
    model["ffn_gain"] = np.ones((18, 512), np.float32)
    model["reread_gain"] = np.ones((3, 512), np.float32)
    model["final_gain"] = np.ones(512, np.float32)
    model["route_offset"] = np.zeros((15, 29), np.float32)
    return model


@pytest.fixture(scope="module")
def toy():
    state = _state()
    weights = decoder.Weights(None, state, REFINEMENT)
    ids = np.random.default_rng(52).integers(0, 2048, 6).astype(np.int64)
    pos = np.array([0, 1, 0, 1, 2, -1], dtype=np.int64)
    segment = np.array([0, 0, 1, 1, 1, -1], dtype=np.int64)
    return weights, ids, pos, segment


def test_float_incremental_matches_prefix(toy):
    weights, ids, pos, segment = toy
    engine = decoder.Decoder(weights, decoder.BASE_VARIANTS["float"])
    logits, routes = engine.run(ids, pos=pos, segment=segment)
    step_logits, step_routes = engine.run_incremental(ids, pos=pos, segment=segment)
    # FP32 BLAS uses a different blocking for a 1-row matmul, so the last bits
    # differ; the integer variants are compared exactly in the real-pack test.
    assert np.allclose(logits, step_logits, rtol=0.0, atol=2e-5)
    assert np.array_equal(routes, step_routes)


@pytest.mark.parametrize("width", [29, 128, 512])
def test_weight_only_projection_rotating_batch_size(width):
    rng = np.random.default_rng(7451 + width)
    engine = decoder.Decoder(decoder.Weights(None, {}, 128), decoder.BASE_VARIANTS["w4"])
    inputs = rng.standard_normal((17, 512), dtype=np.float32)
    weight = rng.standard_normal((width, 512), dtype=np.float32)
    whole = engine._project(inputs, weight)
    single = np.concatenate([engine._project(row[None], weight) for row in inputs])
    np.testing.assert_array_equal(whole, single)
    np.testing.assert_allclose(whole, inputs.astype(np.float64) @ weight.T, atol=5e-5, rtol=5e-6)


def test_weight_only_attention_prefix_and_segment_boundaries():
    rng = np.random.default_rng(7452)
    n = 45
    segment = np.repeat([0, 1, 2, -1], [17, 1, 25, 2])
    visible = np.tril(segment[:, None] == segment) & (segment[:, None] >= 0)
    np.fill_diagonal(visible, True)
    q = rng.standard_normal((n, 8, 64), dtype=np.float32)
    k, v = rng.standard_normal((2, n, 4, 64), dtype=np.float32)
    attention = decoder.attention_float_batched
    whole = attention(q, k, v, visible, prefix_exact=True)
    steps = np.concatenate([attention(q[i:i+1], k[:i+1], v[:i+1], visible[i:i+1, :i+1],
                                      prefix_exact=True) for i in range(n)])
    np.testing.assert_array_equal(whole, steps)
    np.testing.assert_allclose(whole, attention(q, k, v, visible), rtol=1e-5, atol=1e-6)


def test_derive_positions_before_hashing_or_reject_mixed_history(toy):
    weights, ids, pos, segment = toy
    engine = decoder.Decoder(weights, decoder.BASE_VARIANTS["float"])
    _, actual, _ = decoder._row(ids, None, segment)
    np.testing.assert_array_equal(actual, pos)
    _, valid = engine.engram_keys(ids, actual)
    assert valid.sum(1).tolist() == [0, 1, 0, 1, 4, 0]
    for run in (engine.run, engine.run_incremental):
        with pytest.raises(ValueError, match="positions"):
            run(ids, pos=np.arange(len(ids)), segment=segment)
        with pytest.raises(ValueError, match="resume"):
            run(ids, segment=[0, 1, 0, 1, 2, -1])


def test_engram_rows_refuses_a_table_of_other_bank_sizes():
    class Bigger(_Rows):
        shape = (_Rows.shape[0] * 2, 32)

    keys = np.array([0, 1])
    fits = decoder.Weights(None, {"engram.rows.weight": _Rows()}, REFINEMENT)
    assert fits.engram_rows(keys, False).shape == (2, 32)
    other = decoder.Weights(None, {"engram.rows.weight": Bigger()}, REFINEMENT)
    with pytest.raises(ValueError, match="memory table"):
        other.engram_rows(keys, False)


def test_fp16_and_ideal_kv_stay_finite(toy):
    weights, ids, pos, segment = toy
    for name in ("fp16", "ideal_kv"):
        engine = decoder.Decoder(weights, decoder.BASE_VARIANTS[name])
        logits, routes = engine.run(ids, pos=pos, segment=segment)
        assert np.isfinite(logits).all(), name
        assert routes.shape == (15, len(ids), 2)
        assert ((routes >= 0) & (routes < 29)).all(), name


def test_forced_routes_are_used(toy):
    weights, ids, pos, segment = toy
    engine = decoder.Decoder(weights, decoder.BASE_VARIANTS["float"])
    _, proposed = engine.run(ids, pos=pos, segment=segment)
    forced = np.zeros_like(proposed)
    forced[:] = np.array([0, 1])
    _, selected = engine.run(ids, pos=pos, segment=segment, forced=forced)
    assert np.array_equal(selected, forced)


@pytest.mark.skipif(not os.environ.get("T64_L1_PACK"),
                    reason="set T64_L1_PACK/T64_L1_STATE for a real checkpoint pack")
def test_real_pack_matches_float_prefix():
    import torch

    from trainer_core.l1 import export

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(os.environ["T64_L1_STATE"], map_location="cpu",
                           weights_only=True, mmap=True)
    pack = export.Pack(os.environ["T64_L1_PACK"])
    model = state["model"]
    refinement = int(state.get("identity", {}).get("refinement", 64))
    rows = np.load(os.environ["T64_L1_TUNE"], allow_pickle=False)
    ids, _, segment, pos, _ = rows[0]
    ids = np.asarray(ids[:4], dtype=np.int64)
    segment = np.asarray(segment[:4], dtype=np.int64)
    pos = np.asarray(pos[:4], dtype=np.int64)
    weights = decoder.Weights(pack, model, refinement)
    variants = ["full"]
    variants += [name for name in ("w4",) if name in decoder.BASE_VARIANTS]
    for name in variants:
        engine = decoder.Decoder(weights, decoder.BASE_VARIANTS[name])
        logits, routes = engine.run(ids, pos=pos, segment=segment)
        step_logits, step_routes = engine.run_incremental(ids, pos=pos, segment=segment)
        assert np.isfinite(logits).all(), name
        assert np.array_equal(logits, step_logits), name
        assert np.array_equal(routes, step_routes), name
