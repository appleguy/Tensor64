import pytest

from experiments.g2b_sft_design.retro_run.d640 import bind_story_corpus_rows as m


def inputs():
    raw = " A cafe\u0301.\r\n"
    norm = "A café."
    return (dict(doc_id="1", source="common_corpus", license="CC0", rights_note="row marked CC0",
                 url_origin="catalog:example", source_record_id="1", shard_offset="data#row=3",
                 split="train", final_keep=True, fit_eligible=True, quality_status="kept",
                 dedup_status="kept", decontam_status="clean", decontam_hit=None,
                 raw_sha256=m.sha(raw.encode()), text_normalization=m.NORMALIZATION,
                 content_hash=m.sha(norm.encode()), utf8_bytes=len(norm.encode())),
            dict(doc_id="1", text=raw))


def test_binds_raw_and_canonical_bytes():
    meta, text = inputs()
    (row,) = m.bind([meta], [text])
    assert row["record_id"] == meta["content_hash"]
    assert row["text"] == "A café."


@pytest.mark.parametrize("patch", [dict(doc_id="other"), dict(license="unknown"),
                                  dict(final_keep=False), dict(split="test"),
                                  dict(decontam_hit={"overlap": 1}), dict(content_hash="bad")])
def test_rejects_ineligible_metadata(patch):
    meta, text = inputs()
    with pytest.raises(ValueError):
        m.bind([dict(meta, **patch)], [text])


def test_rejects_modified_raw_even_if_normalized_hash_matches():
    meta, text = inputs()
    with pytest.raises(ValueError, match="raw SHA"):
        m.bind([meta], [dict(text, text=text["text"].strip())])
    with pytest.raises(ValueError, match="duplicate document"):
        m.bind([meta, meta], [text])
