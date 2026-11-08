import copy
import sqlite3

import numpy as np
import pytest

from experiments.g2b_sft_design.chat_token_store import ChatTokenStore, build_chat_token_store
from experiments.g2b_sft_design.compact_chat_replay import CompactChatReplay
from experiments.g2b_sft_design.stored_chat_fixture_replay import StoredChatFixtureReplay
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_catalog import build_catalog
from experiments.g2b_sft_design.source_catalog import _sha256
from experiments.g2b_sft_design.test_source_catalog import pair
from experiments.g2b_sft_design.test_source_manifest import chat, fixture
from experiments.g2b_sft_design.templates import chat as encode_chat, load_tokenizer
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


def test_fixture_bridge_rejects_manifest_record_not_matching_store(store, tmp_path):
    train, dev = inputs(tmp_path, "TRAIN"), inputs(tmp_path, "DEV")
    changed = copy.deepcopy(train)
    next(r for r in changed["records"] if r["kind"] == "chat")["note"] = "changed"
    with pytest.raises(ValueError, match="store record differs"):
        StoredChatFixtureReplay(changed, dev, load_tokenizer(TOKENIZER), 32,
                                store=store, tokenizer_sha=TOKENIZER_SHA)


def test_store_extension_preserves_exposures_and_resume(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    train, dev = pair(tmp_path)
    first_catalog = tmp_path / "first.sqlite"
    first = build_catalog(*train, *dev, first_catalog)
    first_path = tmp_path / "first-tokens.sqlite"
    first_tokens = build_chat_token_store(first_catalog, first["catalog_sha256"], TOKENIZER, TOKENIZER_SHA, 128, first_path)
    new_train = fixture(tmp_path, "TRAIN", chat(record_id="new", turns=[["user", "new question"], ["assistant", "new answer"]]), "new")
    second_catalog = tmp_path / "second.sqlite"
    second = build_catalog(*new_train, *dev, second_catalog)
    second_path = tmp_path / "second-tokens.sqlite"
    with ChatTokenStore(first_path, first_tokens["store_sha256"]) as first_store:
        same = build_chat_token_store(first_catalog, first["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                      128, tmp_path / "same-tokens.sqlite", base_store=first_store)
        assert same["records"] == 1
        with pytest.raises(ValueError, match="configuration differs"):
            build_chat_token_store(second_catalog, second["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                   64, tmp_path / "wrong-seq.sqlite", base_store=first_store)
        replay = CompactChatReplay(first_store, seed=7)
        replay.set_phase("stable", np.array([0], dtype=np.uint32), "a" * 64)
        for _ in range(4):
            replay.draw()
        first_unique = replay.unique_labels
        second_tokens = build_chat_token_store(second_catalog, second["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                               128, second_path, base_store=first_store)
        with ChatTokenStore(second_path, second_tokens["store_sha256"]) as second_store:
            assert second_store.extends(first_store)
            replay.extend_store(second_store)
            with pytest.raises(RuntimeError, match="requires next phase"):
                replay.draw()
            with pytest.raises(ValueError, match="not a compatible extension"):
                replay.extend_store(second_store)
            replay.set_phase("decay", np.array([0, 1], dtype=np.uint32), "b" * 64)
            assert replay.exposures.tolist() == [4, 0]
            assert replay.draw()["record_id"] == "new"
            saved = replay.state()
            resumed = CompactChatReplay(first_store)
            resumed.set_phase("stable", np.array([0], dtype=np.uint32), "a" * 64)
            resumed.extend_store(second_store)
            resumed.set_phase("decay", np.array([0, 1], dtype=np.uint32), "b" * 64)
            resumed.set_state(saved)
            assert [replay.draw() for _ in range(3)] == [resumed.draw() for _ in range(3)]
            assert replay.exposures.tolist() == [4, 4]
            assert replay.unique_labels > first_unique
            with pytest.raises(RuntimeError, match="exhausted"):
                replay.draw()
            changed = copy.deepcopy(saved)
            changed["store_history"][0] = "c" * 64
            with pytest.raises(ValueError, match="binding changed"):
                resumed.set_state(changed)

        altered = tmp_path / "altered.sqlite"
        with sqlite3.connect(second_path) as src, sqlite3.connect(altered) as dst:
            src.backup(dst)
        with sqlite3.connect(altered) as db:
            db.execute("UPDATE chat SET source_id='forged' WHERE rowid=1")
        with ChatTokenStore(altered, _sha256(altered)) as bad:
            another = CompactChatReplay(first_store)
            another.set_phase("stable", np.array([0], dtype=np.uint32), "a" * 64)
            with pytest.raises(ValueError, match="compatible extension"):
                another.extend_store(bad)

        changed_train = fixture(tmp_path, "TRAIN", chat(turns=[["user", "changed"], ["assistant", "different"]]), "train")
        changed_catalog = tmp_path / "changed.sqlite"
        changed = build_catalog(*changed_train, *dev, changed_catalog)
        output = tmp_path / "must-not-exist.sqlite"
        with pytest.raises(ValueError, match="identity changed"):
            build_chat_token_store(changed_catalog, changed["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                   128, output, base_store=first_store)
        assert not output.exists()

        # The extra source field changes canonical record identity while the
        # actual chat token sequence remains identical.
        original = chat()
        changed_meta = chat(note="different provenance")
        tokenizer = load_tokenizer(TOKENIZER)
        assert encode_chat(tokenizer, original["turns"], max_tokens=128) == encode_chat(
            tokenizer, changed_meta["turns"], max_tokens=128)
        metadata_train = fixture(tmp_path, "TRAIN", changed_meta, "train")
        metadata_catalog = tmp_path / "metadata.sqlite"
        metadata = build_catalog(*metadata_train, *dev, metadata_catalog)
        with pytest.raises(ValueError, match="identity changed"):
            build_chat_token_store(metadata_catalog, metadata["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                   128, tmp_path / "metadata-tokens.sqlite", base_store=first_store)

        other_dev = fixture(tmp_path, "DEV", chat("DEV", turns=[["user", "third"], ["assistant", "distinct"]]), "dev2")
        other_catalog = tmp_path / "other-dev.sqlite"
        other = build_catalog(*new_train, *other_dev, other_catalog)
        with pytest.raises(ValueError, match="configuration differs"):
            build_chat_token_store(other_catalog, other["catalog_sha256"], TOKENIZER, TOKENIZER_SHA,
                                   128, tmp_path / "other-dev-tokens.sqlite", base_store=first_store)


def test_legacy_store_without_content_and_dev_binding_is_rejected(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE metadata(seq_len INTEGER, tokenizer_sha TEXT, role TEXT)")
        db.execute("INSERT INTO metadata VALUES (128, ?, 'TRAIN')", (TOKENIZER_SHA,))
        db.execute("CREATE TABLE chat(record_id TEXT)")
        db.execute("INSERT INTO chat VALUES ('old')")
    with pytest.raises(ValueError, match="unsupported chat store schema"):
        ChatTokenStore(path, _sha256(path))


def test_paired_sft_balanced_and_resumes_mid_pair(store):
    def new():
        r = CompactChatReplay(store, seed=7)
        r.set_phase('stable', np.array([0, 1], dtype=np.uint32), 'a' * 64)
        r.set_phase('decay', np.array([0, 1], dtype=np.uint32), 'b' * 64)
        r.set_phase('sft', np.array([0, 1], dtype=np.uint32), 'c' * 64, pairs={0: 1, 1: 0})
        return r
    replay = new()
    first = replay.draw()
    saved = replay.state()
    assert saved['pending_pair'] is not None
    expected = [replay.draw() for _ in range(7)]
    resumed = new()
    resumed.set_state(saved)
    assert [resumed.draw() for _ in range(7)] == expected
    ids = [first['record_id']] + [r['record_id'] for r in expected]
    assert len(set(ids)) == 2
    assert ids.count(ids[0]) == 4
    assert all(ids[i] != ids[i + 1] for i in range(0, 8, 2))
    assert replay.remaining == 0


def test_decay_reservation_limit_survives_resume_and_preserves_sft_capacity(store):
    view = np.array([0, 1, 2], dtype=np.uint32)
    def fresh(limits):
        r = CompactChatReplay(store, seed=9)
        r.set_phase('stable', np.array([0], dtype=np.uint32), 'a' * 64)
        r.draw()
        r.set_phase('decay', view, 'b' * 64, max_exposures=limits)
        return r
    limits = np.array([1, 3, 0], dtype=np.uint8)
    r = fresh(limits)
    r.draw()
    saved = r.state()
    clone = fresh(limits)
    clone.set_state(saved)
    assert [r.draw() for _ in range(2)] == [clone.draw() for _ in range(2)]
    assert r.exposures.tolist() == [1, 3, 0]
    with pytest.raises(RuntimeError, match='exhausted'):
        r.draw()
    wrong = fresh(np.array([1, 4, 0], dtype=np.uint8))
    with pytest.raises(ValueError, match='binding changed'):
        wrong.set_state(saved)
    r.set_phase('sft', view, 'c' * 64)
    for _ in range(8):
        r.draw()
    assert r.exposures.tolist() == [4, 4, 4]


def test_ordered_sft_draw_checkpoint_resume_and_caps(store):
    view = np.array([0, 1, 2], dtype=np.uint32)
    def fresh():
        r = CompactChatReplay(store)
        r.set_phase('stable', view, 'a' * 64)
        r.set_phase('decay', view, 'b' * 64)
        r.set_phase('sft', view, 'c' * 64, ordered=True)
        return r
    r = fresh()
    assert r.draw(ordinal=2)['record_id'] == store.get_ordinal(2)['record_id']
    saved = r.state()
    clone = fresh(); clone.set_state(saved)
    order = [1, 0, 2, 2, 2, 1, 1, 1]
    assert [r.draw(ordinal=i) for i in order] == [clone.draw(ordinal=i) for i in order]
    assert r.exposures.tolist() == [1, 4, 4]
    with pytest.raises(ValueError, match='exhausted or out of view'):
        r.draw(ordinal=2)
    other = CompactChatReplay(store)
    other.set_phase('stable', view, 'a' * 64)
    other.set_phase('decay', view, 'b' * 64)
    other.set_phase('sft', view, 'c' * 64)
    with pytest.raises(ValueError, match='binding changed'):
        other.set_state(saved)
