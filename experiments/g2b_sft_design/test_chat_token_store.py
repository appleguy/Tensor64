import sqlite3

import pytest

from experiments.g2b_sft_design.chat_token_store import ChatTokenStore, build_chat_token_store, iter_chat_tokens
from experiments.g2b_sft_design.source_catalog import build_catalog
from experiments.g2b_sft_design.templates import chat, load_tokenizer
from experiments.g2b_sft_design.test_source_catalog import pair
from experiments.g2b_sft_design.test_source_manifest import chat as chat_record
from experiments.g2b_sft_design.test_verified_replay import TOKENIZER, TOKENIZER_SHA


@pytest.fixture
def catalog(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    train, dev = pair(tmp_path)
    path = tmp_path / "catalog.sqlite"
    receipt = build_catalog(*train, *dev, path)
    return path, receipt["catalog_sha256"]


def test_chat_store_streams_exact_train_tokens_and_pins_inputs(tmp_path, catalog):
    path, sha = catalog
    output = tmp_path / "tokens.sqlite"
    receipt = build_chat_token_store(path, sha, TOKENIZER, TOKENIZER_SHA, 128, output)
    rows = list(iter_chat_tokens(output, receipt["store_sha256"]))
    x, y = chat(load_tokenizer(TOKENIZER), chat_record()["turns"], max_tokens=128)
    assert len(rows) == receipt["records"] == 1
    assert rows[0]["record_id"] == "train"
    assert rows[0]["inputs"] == x and rows[0]["labels"] == y
    assert rows[0]["n_labels"] == receipt["labels"] == sum(v != -100 for v in y)
    assert not receipt["admission_verified"]
    with ChatTokenStore(output, receipt["store_sha256"]) as store:
        assert store.get("train") == rows[0]
        with pytest.raises(KeyError):
            store.get("dev")
    with sqlite3.connect(output) as db:
        assert db.execute("SELECT catalog_sha,tokenizer_sha,seq_len,role FROM metadata").fetchone() == (sha, TOKENIZER_SHA, 128, "TRAIN")
    with pytest.raises(FileExistsError):
        build_chat_token_store(path, sha, TOKENIZER, TOKENIZER_SHA, 128, output)
    with pytest.raises(ValueError, match="token store hash"):
        list(iter_chat_tokens(output, "0" * 64))


def test_chat_store_fails_closed_without_partial_publication(tmp_path, catalog):
    path, sha = catalog
    output = tmp_path / "tokens.sqlite"
    with pytest.raises(ValueError, match="tokenizer hash"):
        build_chat_token_store(path, sha, TOKENIZER, "0" * 64, 128, output)
    with pytest.raises(ValueError, match="catalog hash"):
        build_chat_token_store(path, "0" * 64, TOKENIZER, TOKENIZER_SHA, 128, output)
    with pytest.raises(ValueError, match="exceeds window"):
        build_chat_token_store(path, sha, TOKENIZER, TOKENIZER_SHA, 2, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".g2b-chat-*"))


def test_manifest_chat_store_append_only_and_original_source_binding(tmp_path):
    import hashlib
    import json
    from experiments.g2b_sft_design.chat_token_store import build_manifest_chat_store
    from experiments.g2b_sft_design.test_source_manifest import fixture

    if not TOKENIZER.exists():
        pytest.skip("candidate tokenizer unavailable")
    train, train_sha = fixture(tmp_path, 'TRAIN', chat_record(), 'train')
    first = tmp_path / 'stable.sqlite'
    dev_sha = 'd' * 64
    receipt = build_manifest_chat_store(train, train_sha, TOKENIZER, TOKENIZER_SHA, dev_sha, 128, first)
    assert receipt['admission_verified'] is False
    record = chat_record(record_id='second', turns=[['user', 'another'], ['assistant', 'reply']])
    next_manifest, next_sha = fixture(tmp_path, 'TRAIN', record, 'new')
    second = tmp_path / 'decay.sqlite'
    with ChatTokenStore(first, receipt['store_sha256']) as base:
        ext = build_manifest_chat_store(next_manifest, next_sha, TOKENIZER, TOKENIZER_SHA,
                                        dev_sha, 128, second, base_store=base)
        with ChatTokenStore(second, ext['store_sha256']) as enlarged:
            assert enlarged.extends(base) and enlarged.count == 2
            assert enlarged.get('train') == base.get('train')
        changed, changed_sha = fixture(tmp_path, 'TRAIN', chat_record(turns=[['user', 'tampered'],
                                                                              ['assistant', 'reply']]), 'changed')
        with pytest.raises(ValueError, match='identity changed'):
            build_manifest_chat_store(changed, changed_sha, TOKENIZER, TOKENIZER_SHA, dev_sha,
                                      128, tmp_path / 'bad.sqlite', base_store=base)
