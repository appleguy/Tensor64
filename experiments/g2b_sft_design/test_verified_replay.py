import hashlib
import json
from pathlib import Path

import pytest
import torch

from experiments.g2b_sft_design.source_manifest import read_manifest
from experiments.g2b_sft_design.templates import EOS, IGNORE, load_tokenizer
from experiments.g2b_sft_design.verified_replay import VerifiedReplay

TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/g2b_tokenizer_t50/legacy-prefix-10k-v1/tokenizer.json")
TOKENIZER_SHA = "8db1fa4ad2fbf213c84909d55fe36e0815b121234a1e21380de56bd5959fee13"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(root, role, large_chat=False):
    sources = []
    records = {
        "general": [{"record_id": f"{role}-g", "role": role, "source_family": "family",
                     "text": ("training general text " if role == "TRAIN" else "validation distinct text ") * 350}],
        "chat": [{"record_id": f"{role}-c{i}", "role": role, "source_family": "family",
                  "accepted_for_training": True, "turns": [["user", f"{role} question {i}"], ["assistant", "short answer"]]}
                 for i in range(3)],
    }
    if large_chat and role == "TRAIN":
        records["chat"] = [{"record_id": f"synthetic-{i}", "role": "TRAIN", "source_family": "family",
                            "accepted_for_training": True,
                            "turns": [["user", f"Synthetic question {i}"], ["assistant", " a" * 49]]}
                           for i in range(5000)]
    for kind, content in records.items():
        name = f"{role}-{kind}.jsonl"
        data = b"".join((json.dumps(row) + "\n").encode() for row in content)
        (root / name).write_bytes(data)
        sources.append({"source_id": f"{role}-{kind}", "path": name, "sha256": digest(data), "kind": kind})
    manifest = {"version": 1, "role": role, "synthetic": True, "train_source_families": ["family"], "sources": sources}
    payload = json.dumps(manifest).encode()
    path = root / f"{role}.json"
    path.write_bytes(payload)
    return read_manifest(path, digest(payload), role)


def test_source_bound_sampler_masks_caps_and_resume(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    assert digest(TOKENIZER.read_bytes()) == TOKENIZER_SHA
    tok = load_tokenizer(TOKENIZER)
    train, dev = inputs(tmp_path, "TRAIN"), inputs(tmp_path, "DEV")
    replay = VerifiedReplay(train, dev, tok, seq_len=32, seed=7)
    replay.batch(8, torch.device("cpu"))
    saved = replay.state()
    expected = replay.batch(12, torch.device("cpu"))
    resumed = VerifiedReplay(train, dev, tok, seq_len=32, seed=999)
    resumed.set_state(saved)
    actual = resumed.batch(12, torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    assert replay.state() == resumed.state()
    assert replay.ledger.counts["stable"]["general"] > 0
    assert replay.ledger.counts["stable"]["chat"] > 0
    assert sum(replay.ledger.counts["stable"][x] for x in ("general", "chat", "masked")) == 20 * 32
    assert all(v <= 4 for v in replay.uses.values())
    dev_x, dev_y, _ = next(resumed.val_batches("chat", 3, 3, torch.device("cpu")))
    assert dev_x.shape == dev_y.shape == (3, 32)
    assert all((row == EOS).sum().item() == 1 for row in dev_y)
    assert (dev_y == IGNORE).any()
    for _ in range(20):
        if replay._draw("chat") is None:
            break
    assert replay._draw("chat") is None
    assert replay.ledger.chat_exposures == 12
    changed_tokenizer = {**saved, "tokenizer_sha": "0" * 64}
    with pytest.raises(ValueError, match="changed"):
        resumed.set_state(changed_tokenizer)
    saved["dev_sha"] = "0" * 64
    with pytest.raises(ValueError, match="changed"):
        resumed.set_state(saved)


def test_sampled_chat_250k_label_block(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    assert digest(TOKENIZER.read_bytes()) == TOKENIZER_SHA
    tok = load_tokenizer(TOKENIZER)
    train = inputs(tmp_path, "TRAIN", large_chat=True)
    dev = inputs(tmp_path, "DEV")
    replay = VerifiedReplay(train, dev, tok, seq_len=64, seed=7)
    for _ in range(5000):
        assert replay._draw("chat") is not None
    block = replay.ledger.blocks["stable"]["completed"]
    assert block == [{"labels": 250000, "eos": 5000}]
    replay.ledger.require_eos_floor("stable")
    assert replay.ledger.counts["stable"]["chat"] == 250000
    assert max(replay.uses.values()) <= 4
    print(f"sampled fixture {train['manifest_sha256'][:8]} chat EOS: 5000 / 250000 labels (2.0%); no optimizer steps in block audit")
