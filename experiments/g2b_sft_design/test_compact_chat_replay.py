import copy

import numpy as np
import pytest

from experiments.g2b_sft_design.chat_token_store import ChatTokenStore, build_chat_token_store
from experiments.g2b_sft_design.compact_chat_replay import CompactChatReplay
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_catalog import build_catalog
from experiments.g2b_sft_design.test_verified_replay import TOKENIZER, TOKENIZER_SHA, inputs


@pytest.fixture
def store(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    train, dev = inputs(tmp_path, "TRAIN"), inputs(tmp_path, "DEV")
    catalog = tmp_path / "catalog.sqlite"
    receipt = build_catalog(tmp_path / "TRAIN.json", train["manifest_sha256"],
                            tmp_path / "DEV.json", dev["manifest_sha256"], catalog)
    output = tmp_path / "tokens.sqlite"
    result = build_chat_token_store(catalog, receipt["catalog_sha256"], TOKENIZER, TOKENIZER_SHA, 32, output)
    with ChatTokenStore(output, result["store_sha256"]) as token_store:
        yield token_store


def test_phase_caps_unique_counts_and_resume_match_reference_ledger(store):
    replay = CompactChatReplay(store, seed=7)
    replay.set_phase("stable", np.array([0, 1], dtype=np.uint32), "a" * 64)
    ledger = ReplayLedger("c" * 64)
    ledger.bind_phase("stable", "a" * 64)
    ledger.bind_phase("decay", "b" * 64)

    def consume(phase, row):
        ledger.consume_chat(phase=phase, record_id=row["record_id"], source_id=row["source_id"],
                            role="TRAIN", inputs=row["inputs"], labels=row["labels"])
        ledger.counts[phase]["masked"] += store.seq_len - len(row["labels"])

    for _ in range(5):
        consume("stable", replay.draw())
    saved = replay.state()
    expected = [replay.draw() for _ in range(3)]
    resumed = CompactChatReplay(store, seed=999)
    resumed.set_phase("stable", np.array([0, 1], dtype=np.uint32), "a" * 64)
    resumed.set_state(saved)
    assert [resumed.draw() for _ in range(3)] == expected
    for row in expected:
        consume("stable", row)
    with pytest.raises(RuntimeError, match="exhausted"):
        replay.draw()
    replay.set_phase("decay", np.array([0, 1, 2], dtype=np.uint32), "b" * 64)
    for _ in range(2):
        consume("decay", replay.draw())
    decay_state = replay.state()
    resumed_decay = CompactChatReplay(store, seed=999)
    resumed_decay.set_phase("stable", np.array([0, 1], dtype=np.uint32), "a" * 64)
    resumed_decay.set_phase("decay", np.array([0, 1, 2], dtype=np.uint32), "b" * 64)
    resumed_decay.set_state(decay_state)
    wrong_prior = CompactChatReplay(store)
    wrong_prior.set_phase("stable", np.array([0, 1], dtype=np.uint32), "f" * 64)
    wrong_prior.set_phase("decay", np.array([0, 1, 2], dtype=np.uint32), "b" * 64)
    with pytest.raises(ValueError, match="phase bindings"):
        wrong_prior.set_state(decay_state)
    for _ in range(2):
        row = replay.draw()
        assert resumed_decay.draw() == row
        consume("decay", row)
    with pytest.raises(RuntimeError, match="exhausted"):
        replay.draw()
    assert replay.exposures.tolist() == [4, 4, 4]
    assert replay.unique_labels == ledger.unique_chat_labels
    for phase in ("stable", "decay"):
        for metric, reference in (("labels", "chat"), ("masked", "masked"), ("eos", "eos")):
            assert replay.counts[phase][metric] == ledger.counts[phase][reference]
    replay.set_phase("sft", np.array([1, 2], dtype=np.uint32), "d" * 64)
    assert replay.remaining == 0


def test_replay_rejects_changed_bindings_and_corrupt_exposures(store):
    replay = CompactChatReplay(store)
    view = np.array([0, 1, 2], dtype=np.uint32)
    replay.set_phase("stable", view, "a" * 64)
    replay.draw()
    state = replay.state()
    changed = copy.deepcopy(state)
    changed["store_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="binding changed"):
        replay.set_state(changed)
    changed = copy.deepcopy(state)
    changed["phase_bindings"]["stable"] = "b" * 64
    with pytest.raises(ValueError, match="phase bindings"):
        replay.set_state(changed)
    changed = copy.deepcopy(state)
    changed["exposures"][0] = 5
    with pytest.raises(ValueError, match="exposure state"):
        replay.set_state(changed)
    changed = copy.deepcopy(state)
    changed["active"] = changed["active"][:-1]
    with pytest.raises(ValueError, match="exposure state"):
        replay.set_state(changed)
    with pytest.raises(ValueError, match="phase transition"):
        replay.set_phase("sft", view, "b" * 64)
    replay.blocks["stable"]["completed"].append({"labels": 250_000, "eos": 2499})
    with pytest.raises(ValueError, match="EOS rate"):
        replay.require_eos_floor("stable")
