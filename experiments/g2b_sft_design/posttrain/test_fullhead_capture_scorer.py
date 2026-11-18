import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from experiments.g2b_sft_design.posttrain import kd_fullhead_rank_audit as rank


def scorer():
    spec = importlib.util.spec_from_file_location(
        "scorer_capture_test", Path(__file__).with_name("llama_prefill_topk.py"))
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, torch=types.ModuleType("torch")):
        spec.loader.exec_module(mod)
    return mod


def test_full_head_tap_preserves_batch_mapping_before_buffer_reuse(tmp_path):
    ids = [0, 2, 3, 1]
    source = struct.pack("<4i", *ids)
    sha = hashlib.sha256(source).hexdigest()
    cap = scorer().FullHeadCapture([0, 2], sha, 4, 2)
    cap.bind([("exact-doc", ids)])
    pool = np.array([[1, 2, 3, 4], [8, 10, 10, 0]], dtype=np.float32)
    cap.tap(pool, [1, 0], [0, 1])
    pool[:] = [[0, 0, 2, 3], [99, 98, 97, 96]]
    cap.tap(pool, [0], [2])
    pool[:] = np.nan
    out = tmp_path / "proof"
    cap.seal(out)
    assert (out / "source.i32le").read_bytes() == source
    raw = (out / "native.f32le").read_bytes()
    assert raw == struct.pack("<8f", 8, 10, 10, 0, 0, 0, 2, 3)
    man = json.loads((out / "manifest.json").read_text())
    audit = rank.audit(raw, source, man, pinned_head_width=4,
                       pinned_logits_sha256=hashlib.sha256(raw).hexdigest(),
                       pinned_source_sha256=sha, certify_digits=36)
    assert [r["top_ids"] for r in audit["per_row"]] == [[1, 2], [3, 2]]
    assert [r["label_rank"] for r in audit["per_row"]] == [1, 3]
    assert audit["certification"] == "certified_interval"
    with pytest.raises(FileExistsError):
        cap.seal(out)


def test_capture_rejects_wrong_prefix_incomplete_and_nan(tmp_path):
    mod = scorer()
    cap = mod.FullHeadCapture([1], "0" * 64, 4, 2)
    with pytest.raises(ValueError, match="source pin"):
        cap.bind([("other", [0, 1, 2])])
    ids = [0, 1, 2]
    sha = hashlib.sha256(struct.pack("<3i", *ids)).hexdigest()
    cap = mod.FullHeadCapture([1], sha, 4, 2)
    cap.bind([("doc", ids)])
    with pytest.raises(ValueError, match="not all planned"):
        cap.seal(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()
    with pytest.raises(ValueError, match="invalid native"):
        cap.tap(np.full((1, 4), np.nan, dtype=np.float32), [0], [1])


def test_rendered_chat_uses_controls_without_extra_bos_or_truncation(tmp_path):
    mod = scorer()
    docs = tmp_path / "doc.jsonl"
    docs.write_text(json.dumps({"id": "x", "text": "<|chat|>foo"}) + "\n")

    class Vocab:
        def llama_tokenize(self, vocab, data, n, buf, cap, add_special, parse_special):
            assert not add_special and data[:n] == b"<|chat|>foo"
            ids = [7, 9] if parse_special else [8, 10, 11]
            buf[:len(ids)] = ids
            return len(ids)

    assert list(mod.iter_docs(docs, Vocab(), None, 2, 1, 0)) == [("x", [1, 8])]
    assert list(mod.iter_docs(docs, Vocab(), None, 2, 1, 0,
                              require_untruncated=True, rendered_chat=True)) == [("x", [7, 9])]
    with pytest.raises(ValueError, match="does not fit"):
        list(mod.iter_docs(docs, Vocab(), None, 1, 1, 0,
                           require_untruncated=True, rendered_chat=True))
    with pytest.raises(ValueError, match="does not fit"):
        list(mod.iter_docs(docs, Vocab(), None, 3, 1, 0, require_untruncated=True))
    with pytest.raises(ValueError, match="only supported"):
        list(mod.iter_docs(docs, Vocab(), None, 3, 1, 0, rendered_chat=True))
