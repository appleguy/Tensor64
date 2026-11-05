import pytest
import torch

from experiments.g2b_sft_design.catalog_dev import CatalogDev
from experiments.g2b_sft_design.source_catalog import build_catalog
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.test_verified_replay import TOKENIZER, TOKENIZER_SHA, inputs
from experiments.g2b_sft_design.verified_replay import VerifiedReplay


def test_catalog_dev_matches_fixture_and_rejects_changed_binding(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("provisional tokenizer unavailable")
    train = inputs(tmp_path, "TRAIN")
    dev = inputs(tmp_path, "DEV")
    path = tmp_path / "catalog.sqlite"
    receipt = build_catalog(tmp_path / "TRAIN.json", train["manifest_sha256"],
                            tmp_path / "DEV.json", dev["manifest_sha256"], path)
    tokenizer = load_tokenizer(TOKENIZER)
    reference = VerifiedReplay(train, dev, tokenizer, 64, tokenizer_sha=TOKENIZER_SHA)
    streamed = CatalogDev(path, receipt["catalog_sha256"], dev["manifest_sha256"], tokenizer, 64, 2)
    assert streamed.val == reference.val
    for kind in streamed.val:
        for limit in (1, 2, 100):
            expected = list(reference.val_batches(kind, limit, 2, "cpu"))
            actual = list(streamed.val_batches(kind, limit, 2, "cpu"))
            assert len(actual) == len(expected)
            assert all(torch.equal(a, b) for batch_a, batch_b in zip(actual, expected)
                       for a, b in zip(batch_a, batch_b))
    with pytest.raises(ValueError, match="binding"):
        CatalogDev(path, receipt["catalog_sha256"], train["manifest_sha256"], tokenizer, 64, 2)
    with pytest.raises(ValueError, match="hash mismatch"):
        CatalogDev(path, "0" * 64, dev["manifest_sha256"], tokenizer, 64, 2)
    with pytest.raises(ValueError, match="invalid DEV"):
        list(streamed.val_batches("TRAIN", 1, 1, "cpu"))
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        list(streamed.val_batches("chat", 1, 1, "cpu"))
