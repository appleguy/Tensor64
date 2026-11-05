import json

import numpy as np
import pytest

from experiments.g2b_sft_design.compact_general_windows import CompactGeneralWindows
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.t64_quality.document_masked_sampler_v2 import BinarySpanIndex


def spans(lengths):
    lengths = np.asarray(lengths, dtype=np.int64)
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths[:-1])))
    return BinarySpanIndex(starts, lengths)


def make(index, seq_len=20, binding="a" * 64):
    return CompactGeneralWindows(index, int(np.sum(index.lengths)), seq_len, binding=binding)


def test_disjoint_windows_complete_cap_and_resume():
    index = spans([1, 41, 40, 22, 20])
    pool = make(index)
    # 40, 39 and 19 targets each contribute a 95%-valid window where applicable;
    # the one-token tail of the 22-token document is dropped.
    expected = {(1, 0, 20), (1, 20, 40), (2, 0, 20),
                (2, 20, 39), (3, 0, 20), (4, 0, 19)}
    assert {pool.locate(i) for i in range(len(pool.exposures))} == expected
    for _ in range(11):
        pool.draw()
    state = pool.state()
    restored = make(index)
    restored.set_state(state)
    draws = []
    while pool.remaining:
        draw = pool.draw()
        assert draw == restored.draw()
        draws.append(draw)
    assert np.all(pool.exposures == 4)
    assert np.array_equal(pool.exposures, restored.exposures)
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.draw()
    assert len(draws) == 4 * len(expected) - 11


def test_rejects_bad_span_and_tampered_state():
    with pytest.raises(ValueError, match="boundaries"):
        make(BinarySpanIndex(np.array([0, 8], dtype=np.int64), np.array([4, 4], dtype=np.int64)))
    pool = make(spans([41, 41]))
    pool.draw()
    state = pool.state()
    state["active"][0] = state["active"][1]
    with pytest.raises(ValueError, match="invalid compact exposure"):
        pool.set_state(state)
    state = pool.state()
    state["binding"] = "b" * 64
    with pytest.raises(ValueError, match="binding changed"):
        pool.set_state(state)
    changed_geometry = make(spans([21, 61]))
    with pytest.raises(ValueError, match="binding changed"):
        changed_geometry.set_state(pool.state())


def test_mapped_million_window_index_has_compact_resident_arrays(tmp_path):
    lengths_path = tmp_path / "length.npy"
    starts_path = tmp_path / "start.npy"
    lengths = np.lib.format.open_memmap(lengths_path, mode="w+", dtype=np.int64, shape=(1,))
    starts = np.lib.format.open_memmap(starts_path, mode="w+", dtype=np.int64, shape=(1,))
    lengths[0], starts[0] = 20_000_001, 0
    lengths.flush()
    starts.flush()
    index = BinarySpanIndex(np.load(starts_path, mmap_mode="r"), np.load(lengths_path, mmap_mode="r"))
    pool = make(index)
    assert isinstance(pool.spans.lengths, np.memmap)
    assert len(pool.exposures) == 1_000_000
    assert pool.exposures.nbytes + pool.active.nbytes + pool.cumulative.nbytes == 5_000_008
    assert pool.locate(999_999) == (0, 19_999_980, 20_000_000)
    for _ in range(100):
        ordinal, doc, start, stop = pool.draw()
        assert (doc, start, stop) == pool.locate(ordinal)


def test_phase_views_preserve_exposures_and_resume_order():
    index = spans([81])
    pool = make(index)
    pool.set_view(np.array([0, 1], dtype=np.uint32), binding="b" * 64)
    while pool.remaining:
        pool.draw()
    pool.set_view(np.array([1, 2, 3], dtype=np.uint32), binding="c" * 64)
    assert pool.remaining == 2
    pool.draw()
    restored = make(index)
    restored.set_view(np.array([1, 2, 3], dtype=np.uint32), binding="c" * 64)
    restored.set_state(pool.state())
    wrong_view = make(index)
    wrong_view.set_view(np.array([0, 2, 3], dtype=np.uint32), binding="c" * 64)
    with pytest.raises(ValueError, match="binding changed"):
        wrong_view.set_state(pool.state())
    while pool.remaining:
        draw = pool.draw()
        assert draw[0] in {2, 3}
        assert draw == restored.draw()
    assert pool.exposures.tolist() == [4, 4, 4, 4]
    with pytest.raises(ValueError, match="invalid sorted"):
        pool.set_view(np.array([2, 2], dtype=np.uint32), binding="d" * 64)


def test_compact_draws_agree_with_position_ledger_across_phases():
    index = spans([41, 40])
    pool = make(index)
    ledger = ReplayLedger("a" * 64)
    indexed = ReplayLedger("a" * 64)
    ledger.bind_phase("stable", "b" * 64)
    ledger.bind_phase("decay", "c" * 64)
    indexed.bind_phase("stable", "b" * 64)
    indexed.bind_phase("decay", "c" * 64)
    for phase, view, sha in (("stable", [0, 1], "b"), ("decay", [0, 1, 2, 3], "c")):
        pool.set_view(np.array(view, dtype=np.uint32), binding=sha * 64)
        while pool.remaining:
            ordinal, doc, start, stop = pool.draw()
            ledger.consume_general(phase=phase, record_id=f"doc-{doc}", source_id="synthetic",
                                   role="TRAIN", start=start, stop=stop,
                                   record_length=int(index.lengths[doc]) - 1,
                                   content_sha256="d" * 64, slots=20)
            indexed.consume_indexed_general(phase=phase, record_id=f"doc-{doc}", source_id="synthetic",
                                            role="TRAIN", content_sha256="d" * 64,
                                            pool=pool, ordinal=ordinal, document=doc)
    assert pool.exposures.tolist() == [4, 4, 4, 4]
    assert ledger.counts["stable"]["general"] == 160
    assert ledger.counts["decay"]["general"] == 156
    assert indexed.counts == ledger.counts
    assert all("intervals" not in entry for entry in indexed.records.values())
    with pytest.raises(ValueError, match="bound TRAIN"):
        indexed.consume_indexed_general(phase="stable", record_id="doc-0", source_id="synthetic",
                                        role="TRAIN", content_sha256="d" * 64,
                                        pool=pool, ordinal=0, document=0)


def test_append_after_phase_hold_preserves_counts_and_resume():
    original = spans([41])
    extended = spans([41, 41])
    pool = make(original)
    pool.set_view(np.array([0, 1], dtype=np.uint32), binding="b" * 64)
    while pool.remaining:
        pool.draw()
    with pytest.raises(ValueError, match="changed prior"):
        pool.extend(spans([21, 61]), 82, binding="c" * 64)
    pool.extend(extended, 82, binding="c" * 64)
    assert pool.exposures.tolist() == [4, 4, 0, 0]
    assert pool.remaining == 0
    with pytest.raises(ValueError, match="requires a new phase view"):
        pool.state()
    pool.set_view(np.array([1, 2, 3], dtype=np.uint32), binding="d" * 64)
    pool.draw()
    resumed = make(extended, binding="c" * 64)
    resumed.set_view(np.array([1, 2, 3], dtype=np.uint32), binding="d" * 64)
    resumed.set_state(pool.state())
    while pool.remaining:
        assert pool.draw() == resumed.draw()
    assert pool.exposures.tolist() == [4, 4, 4, 4]


def test_extension_cannot_draw_or_resume_old_view_before_rebinding():
    pool = make(spans([41]))
    pool.set_view(np.array([0, 1], dtype=np.uint32), binding="b" * 64)
    pool.draw()
    previous = pool.state()
    pool.extend(spans([41, 41]), 82, binding="c" * 64)
    assert pool.remaining > 0
    with pytest.raises(RuntimeError, match="requires a new phase view"):
        pool.draw()
    with pytest.raises(ValueError, match="requires a new phase view"):
        pool.set_state(previous)
    with pytest.raises(ValueError, match="requires an explicit view"):
        pool.extend(spans([41, 41, 41]), 123, binding="d" * 64)
    pool.set_view(np.array([0, 1, 2, 3], dtype=np.uint32), binding="d" * 64)
    assert pool.exposures[:2].tolist() == previous["exposures"].tolist()
    pool.draw()
    resumed = make(spans([41, 41]), binding="c" * 64)
    resumed.set_view(np.array([0, 1, 2, 3], dtype=np.uint32), binding="d" * 64)
    resumed.set_state(pool.state())
    while pool.remaining:
        assert pool.draw() == resumed.draw()


def test_indexed_ledger_retains_no_per_draw_intervals():
    pool = make(spans([20_001]))
    pool.set_view(np.arange(1000, dtype=np.uint32), binding="b" * 64)
    ledger = ReplayLedger("a" * 64)
    ledger.bind_phase("stable", "b" * 64)
    for _ in range(2000):
        ordinal, doc, _, _ = pool.draw()
        ledger.consume_indexed_general(phase="stable", record_id="one-document", source_id="source",
                                       role="TRAIN", content_sha256="d" * 64,
                                       pool=pool, ordinal=ordinal, document=doc)
    assert ledger.counts["stable"]["general"] == 40_000
    assert len(ledger.records) == 1
    assert len(json.dumps(ledger.records)) < 250
    assert int(pool.exposures.max()) <= 4


def test_read_mapped_windows_preserves_shift_padding_and_document_boundary(tmp_path):
    token_path = tmp_path / "tokens.bin"
    tokens = np.memmap(token_path, mode="w+", dtype=np.uint16, shape=(61,))
    tokens[:41] = np.arange(41, dtype=np.uint16)
    tokens[41:] = np.arange(100, 120, dtype=np.uint16)
    tokens.flush()
    tokens = np.memmap(token_path, mode="r", dtype=np.uint16)
    pool = make(spans([41, 20]))
    inputs, labels, left = pool.read_window(1, tokens, left_len=2)
    assert inputs.tolist() == list(range(20, 40))
    assert labels.tolist() == list(range(21, 41))
    assert left.tolist() == [18, 19]
    inputs, labels, left = pool.read_window(2, tokens, left_len=2)
    assert inputs.tolist() == list(range(100, 119)) + [3]
    assert labels.tolist() == list(range(101, 120)) + [-100]
    assert left.tolist() == [3, 3]
    with pytest.raises(ValueError, match="invalid token"):
        pool.read_window(2, tokens[:-1], left_len=2)
