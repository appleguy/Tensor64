"""--sampler-from overlay for corpus-free replay runs (val_rescore_g2_v1)."""
import pytest

from experiments.t64_quality.val_rescore_g2_v1 import SAMPLER_KEYS, _overlay_sampler_args

TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1"
STUDENT = {"v2_corpus_root": "None", "seq_len": "256", "tokenizer": TOK, "steps": "381", "arch": "{}",
           "mix": "general=0.938407,simplewiki=0.016798,facts=0.044795", "general_root": "None"}
REF = {"v2_corpus_root": r"E:\v2", "seq_len": "256", "tokenizer": TOK, "steps": "22888", "arch": "{x}",
       "mix": "general=0.938407,simplewiki=0.016798,facts=0.044795", "general_root": r"F:\g2_root_a",
       "general_view_train": "t.npy", "general_view_val": "v.npy"}


def test_overlay_takes_sampler_keys_only():
    out = _overlay_sampler_args(STUDENT, REF)
    assert out["v2_corpus_root"] == REF["v2_corpus_root"] and out["general_view_val"] == "v.npy"
    assert out["steps"] == "381" and out["arch"] == "{}"  # run's own, not the reference's
    assert set(SAMPLER_KEYS) >= {"general_root", "general_view_val", "mix"}


@pytest.mark.parametrize("key,val", [("tokenizer", "other"), ("seq_len", "512")])
def test_overlay_rejects_token_mismatch(key, val):
    with pytest.raises(ValueError, match=key):
        _overlay_sampler_args(STUDENT, REF | {key: val})


def test_overlay_rejects_corpus_free_reference():
    with pytest.raises(ValueError, match="no v2_corpus_root"):
        _overlay_sampler_args(STUDENT, REF | {"v2_corpus_root": "None"})
