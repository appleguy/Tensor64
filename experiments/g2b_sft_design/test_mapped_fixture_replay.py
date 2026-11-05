import copy
import json

import numpy as np
import pytest
import torch

from experiments.g2b_sft_design.mapped_fixture_replay import MappedFixtureReplay
from experiments.g2b_sft_design.source_manifest import read_manifest
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.test_verified_replay import TOKENIZER, digest, inputs, phase_manifest


def test_mapped_replay_adds_decay_document_and_resumes(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    tok = load_tokenizer(TOKENIZER)
    train, dev = inputs(tmp_path, "TRAIN", chat_count=10), inputs(tmp_path, "DEV")
    replay = MappedFixtureReplay(train, dev, tok, 32, seed=7)
    assert isinstance(replay._mapped, np.memmap)
    replay.batch(8, torch.device("cpu"))
    old_counts = replay._compact.exposures.copy()

    extra = {"record_id": "extra-general", "role": "TRAIN", "source_family": "family",
             "text": "A new synthetic phase document. " * 150}
    payload = (json.dumps(extra) + "\n").encode()
    (tmp_path / "extra.jsonl").write_bytes(payload)
    manifest = json.loads((tmp_path / "TRAIN.json").read_text())
    manifest["phase"] = "decay"
    manifest["sources"].append({"source_id": "extra-source", "path": "extra.jsonl",
                                "sha256": digest(payload), "kind": "general"})
    payload = json.dumps(manifest).encode()
    (tmp_path / "decay.json").write_bytes(payload)
    decay = read_manifest(tmp_path / "decay.json", digest(payload), "TRAIN")
    replay.transition("decay", decay, dev, tok)
    assert np.array_equal(replay._compact.exposures[:len(old_counts)], old_counts)
    assert np.all(replay._compact.exposures[len(old_counts):] == 0)
    replay.batch(8, torch.device("cpu"))
    state = replay.state()
    expected = replay.batch(8, torch.device("cpu"))
    resumed = MappedFixtureReplay(train, dev, tok, 32, seed=999)
    resumed.transition("decay", decay, dev, tok)
    resumed.set_state(state)
    actual = resumed.batch(8, torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    assert replay.state() == resumed.state()
    assert np.all(replay._compact.exposures <= 4)
    sft = phase_manifest(tmp_path, "sft")
    resumed.transition("sft", sft, dev, tok)
    assert resumed._compact.remaining == 0
    assert resumed._compact.view_binding == sft["manifest_sha256"]
    assert resumed._draw("general") is None


def test_mapped_fixture_rejects_non_synthetic_and_inconsistent_state(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    tok = load_tokenizer(TOKENIZER)
    train, dev = inputs(tmp_path, "TRAIN"), inputs(tmp_path, "DEV")
    with pytest.raises(ValueError, match="synthetic"):
        MappedFixtureReplay({**train, "synthetic": False}, dev, tok, 32)
    replay = MappedFixtureReplay(train, dev, tok, 32, seed=7)
    replay._draw("general")
    state = replay.state()
    old_state = copy.deepcopy(state)
    old_state["ledger"]["records"]["TRAIN-g"]["kind"] = "general"
    with pytest.raises(ValueError, match="old general interval ledger"):
        replay.set_state(old_state)
    state["uses"] = {}
    with pytest.raises(ValueError, match="exposures disagree|eligible replay state"):
        replay.set_state(state)
