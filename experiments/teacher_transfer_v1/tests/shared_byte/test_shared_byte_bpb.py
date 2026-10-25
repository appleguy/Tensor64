"""SYNTHETIC/TOY contracts. No real checkpoints, tokens or private data."""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import shared_byte_bpb as s


def E(width):
    return s.fixed_char_encoder(width)


def encoders():
    return {"TOY-8K": E(1), "TOY-12K": E(2), "TOY-16K": E(3)}


def scorer(txt, policy, enc=None, callback=s.byte_oracle):
    return s.score_document(txt.encode(), enc or encoders(), callback, policy)


def shared(boundary="grapheme", budget=12, oversize="allow", retokenization="score_reset"):
    return s.Policy("shared_bytes", boundary, budget, oversize, retokenization)


def test_gap_existing_naive_token_reset_bisects_grapheme():
    # Pre-fix alternative: chunk every one student token, no Unicode awareness.
    p = [s.Piece(0, b"e"), s.Piece(1, "\u0301".encode())]
    naive_cut = len(p[0].data)
    assert naive_cut not in s._linguistic_offsets("e\u0301", "grapheme")
    assert naive_cut in s._ends(p)


def test_gap_existing_token_reset_can_cut_midword():
    t = "tokenization"
    naive_cut = 3
    assert naive_cut in s._ends(E(1)(t))
    assert naive_cut not in s._linguistic_offsets(t, "word")


def test_gap_retokenization_can_change_ids_without_byte_drift():
    def contextual(txt):
        return [s.Piece(f"pos{i}/{c}", c.encode()) for i, c in enumerate(txt)]
    e = {"contextual": contextual}
    doc = "abcdefgh"
    result = scorer(doc, shared("token", 2), e)
    assert result["results"]["contextual"]["drift_windows"] > 0
    assert result["results"]["contextual"]["coverage_fraction"] == 1


def test_strict_retokenization_rejects_token_id_drift():
    e = {"contextual": lambda t: [s.Piece(f"{i}/{c}", c.encode()) for i, c in enumerate(t)]}
    with pytest.raises(ValueError, match="retokenization drift"):
        scorer("abcdefgh", shared("token", 2, retokenization="reject_drift"), e)


def test_legacy_replacement_decode_not_byte_exact():
    t = "\u00e9".encode()
    assert len(t.decode("utf8", "replace").encode()) == len(t)
    bad = t[:1].decode("utf8", "replace") + t[1:].decode("utf8", "replace")
    assert bad.encode() != t  # replaces both split fragments


def test_window_byte_ends_exact_and_contiguous():
    doc = ("The quick brown fox jumps. " * 20).encode()
    spans, _ = s.plan_windows(doc, encoders(), shared("grapheme", 18))
    assert spans[0][0] == 0 and spans[-1][1] == len(doc)
    assert all(x[1] == y[0] for x, y in zip(spans, spans[1:]))
    assert len(spans) > 1


def test_word_option_avoids_midword_reset():
    t = "tokenization " * 5
    token_spans, _ = s.plan_windows(t.encode(), {"e": E(1)}, shared("token", 5))
    word_spans, _ = s.plan_windows(t.encode(), {"e": E(1)}, shared("word", 5))
    assert any(stop not in s._linguistic_offsets(t, "word") for _, stop in token_spans[:-1])
    assert all(stop in s._linguistic_offsets(t, "word") for _, stop in word_spans)


def test_common_token_boundary_inside_utf8_scalar_not_resettable():
    # Byte-level vocabulary token pieces need not be individually valid Unicode.
    def split_utf8(text):
        raw = text.encode()
        return [s.Piece(i, bytes((b,))) for i, b in enumerate(raw)]
    spans, _ = s.plan_windows("ééé".encode(), {"e": split_utf8},
                              shared("token", 1, "allow"))
    assert spans == [(0, 2), (2, 4), (4, 6)]
    out = scorer("ééé", shared("token", 1, "allow"),
                 {"e": split_utf8})
    assert out["results"]["e"]["bytes"] == 6


def test_grapheme_avoids_combining_mark_reset():
    text = "e\u0301" * 15
    spans, _ = s.plan_windows(text.encode(), {"e": E(1)}, shared("grapheme", 4))
    assert len(spans) > 1
    assert all(stop % 3 == 0 for _, stop in spans)


def test_grapheme_avoids_emoji_zwj_reset():
    text = "👩‍💻" * 15
    spans, _ = s.plan_windows(text.encode(), {"e": E(1)}, shared("grapheme", 8))
    assert len(spans) > 1
    unit = len("👩‍💻".encode())
    assert all(stop % unit == 0 for _, stop in spans)


def test_grapheme_avoids_flag_split():
    text = "🇺🇸🇯🇵" * 10
    spans, _ = s.plan_windows(text.encode(), {"e": E(1)}, shared("grapheme", 12))
    assert len(spans) > 1
    assert all(stop % 8 == 0 for _, stop in spans)


def test_crlf_one_grapheme():
    assert s._linguistic_offsets("a\r\nb", "grapheme") == {0, 1, 3, 4}


def test_document_reset_single_span():
    r = scorer("hi there ✨", s.Policy("document"))
    assert len(r["windows"]) == 1
    assert r["windows"][0] == [0, len("hi there ✨".encode())]


def test_multiple_windows_callback_fresh_each_time():
    seen = []
    def callback(label, pieces):
        seen.append((label, b"".join(p.data for p in pieces)))
        return s.byte_oracle(label, pieces)
    r = scorer("the red fox " * 10, shared("token", 12), callback=callback)
    assert len(seen) == len(r["windows"]) * 3
    assert all(seen[3*i+j][1] == "the red fox ".encode()[:0] or seen[3*i+j][1] == seen[3*i][1]
               for i in range(len(r["windows"])) for j in range(3))
    assert b"".join(seen[i][1] for i in range(0, len(seen), 3)) == b"the red fox " * 10


def test_byte_attribution_exact_on_simple_tokens():
    pcs = [s.Piece(0, b"ab"), s.Piece(1, b"cde")]
    out = s.byte_attribution(pcs, [2., 6.])
    assert out == [1., 1., 2., 2., 2.]
    assert math.fsum(out) == 8.


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), -float("inf"), "one"])
def test_bad_nll_is_rejected(bad):
    with pytest.raises(ValueError, match="NLL"):
        s.byte_attribution([s.Piece(0, b"a")], [bad])


def test_nll_wrong_length_rejected():
    with pytest.raises(ValueError, match="length"):
        s.byte_attribution([s.Piece(0, b"a")], [])


def test_empty_token_rejected():
    with pytest.raises(ValueError, match="blank"):
        scorer("abc", s.Policy("document"), {"bad": lambda t: [s.Piece(0, b""), s.Piece(1, t.encode())]})


def test_normalization_drift_rejected():
    with pytest.raises(ValueError, match="normalized"):
        scorer("e\u0301", s.Policy("document"),
               {"bad": lambda t: [s.Piece(1, t.replace("e\u0301", "é").encode())]})


def test_invalid_utf8_rejected():
    with pytest.raises(UnicodeDecodeError):
        s.plan_windows(b"\xff", encoders(), s.Policy("document"))


def test_source_must_be_bytes():
    with pytest.raises(TypeError):
        s.plan_windows("hello", encoders(), s.Policy("document"))


def test_oversize_fails_closed():
    with pytest.raises(ValueError, match="no common"):
        s.plan_windows("tokenization".encode(), {"e": E(1)}, shared("word", 3, "error"))


def test_oversize_explicit_opt_in():
    p = shared("word", 3, "allow")
    spans, _ = s.plan_windows("tokenization".encode(), {"e": E(1)}, p)
    assert spans == [(0, len("tokenization"))]


def test_empty_input_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        s.plan_windows(b"", encoders(), s.Policy("document"))


def test_empty_encoder_collection_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        s.plan_windows(b"a", {}, s.Policy("document"))


@pytest.mark.parametrize("policy", [
    lambda: s.Policy("unknown"),
    lambda: s.Policy("shared_bytes", max_bytes=0),
    lambda: s.Policy("shared_bytes", max_bytes=None),
    lambda: s.Policy("shared_bytes", boundary="fake", max_bytes=2),
    lambda: s.Policy("document", max_bytes=3),
    lambda: s.Policy("document", oversize="skip"),
    lambda: s.Policy("document", retokenization="guess"),
])
def test_invalid_policy_fails_fast(policy):
    with pytest.raises(ValueError):
        policy()


@pytest.mark.parametrize("policy", [
    s.Policy("document"),
    shared("token", 9),
    shared("grapheme", 9),
    shared("word", 9),
    shared("grapheme", 21),
])
def test_fixed_byte_oracle_is_segmentation_invariant(policy):
    data = "naïve café 👩‍💻 " * 15
    out = scorer(data, policy)
    for rec in out["results"].values():
        assert rec["bpb"] == pytest.approx(1., abs=1e-12)
        assert rec["coverage_fraction"] == 1.
        assert rec["token_nll_nats"] == pytest.approx(rec["byte_nll_nats"], rel=1e-12)


def test_random_segmentations_conserve_bytes_and_nll_property():
    rng = random.Random(17433)
    alphabet = list("aB c!\n") + ["é", "e\u0301", "👩‍💻", "🇺🇸"]
    for _ in range(250):
        text = "".join(rng.choices(alphabet, k=rng.randrange(1, 95)))
        a, b, c = (rng.randint(1, 9) for _ in range(3))
        es = {"8": E(a), "12": E(b), "16": E(c)}
        raw = text.encode()
        for policy in (s.Policy("document"), shared("grapheme", 24)):
            receipt = s.score_document(raw, es, s.byte_oracle, policy)
            for record in receipt["results"].values():
                assert record["bytes"] == len(raw)
                assert record["bpb"] == pytest.approx(1., abs=1e-12)
                assert record["byte_nll_nats"] == pytest.approx(record["token_nll_nats"], rel=1e-12)


def test_random_byte_nll_attributions_conserve_token_nll_property():
    rng = random.Random(541)
    for _ in range(400):
        pieces = [s.Piece(i, bytes(rng.randrange(256) for _ in range(rng.randrange(1, 16))))
                  for i in range(rng.randrange(1, 15))]
        loss = [rng.random() * 15 for _ in pieces]
        attrib = s.byte_attribution(pieces, loss)
        assert len(attrib) == sum(len(p.data) for p in pieces)
        assert math.fsum(attrib) == pytest.approx(math.fsum(loss), rel=1e-12)


def test_public_fixture_exact_coverage_and_one_bpb():
    docs = [x.encode() for x in s.PUBLIC_DOCS]
    receipt = s.score_documents(docs, encoders(), s.byte_oracle, shared("grapheme", 48))
    assert receipt["document_count"] == len(docs)
    assert receipt["total_windows"] > receipt["document_count"]
    for rec in receipt["results"].values():
        assert rec["scored_bytes"] == receipt["source_bytes"]
        assert rec["bpb"] == pytest.approx(1.)
        assert rec["coverage_fraction"] == 1.


def test_no_docs_rejected():
    with pytest.raises(ValueError, match="no documents"):
        s.score_documents([], encoders(), s.byte_oracle, s.Policy("document"))


def test_policy_can_change_scored_distribution_not_just_denominator():
    def context_sensitive(label, pieces):
        # toy fresh-start penalty: each independent reset adds 1 nat to first token
        out = [len(p.data) * s.LN2 for p in pieces]
        out[0] += 1.0
        return out
    text = "long enough example " * 18
    doc = scorer(text, s.Policy("document"), callback=context_sensitive)
    chunks = scorer(text, shared("token", 24), callback=context_sensitive)
    assert chunks["results"]["TOY-8K"]["bpb"] > doc["results"]["TOY-8K"]["bpb"]
    assert chunks["results"]["TOY-8K"]["bytes"] == doc["results"]["TOY-8K"]["bytes"]


def test_same_policy_reproducible():
    p = shared("grapheme", 20)
    assert scorer("hello 🙂 welcome" * 8, p) == scorer("hello 🙂 welcome" * 8, p)

def test_real_model_context_budget_guard_fails_closed():
    with pytest.raises(ValueError, match="hard context cap"):
        scorer("abcdefghijklmno", s.Policy("document", max_target_tokens=3))


def test_max_context_exactly_allowed():
    result = scorer("abcdef", shared("token", 6), {"e": E(1)})
    assert result["results"]["e"]["bytes"] == 6
    cap = s.Policy("shared_bytes", "token", 6, "error", "score_reset", 6)
    assert scorer("abcdef", cap, {"e": E(1)})["results"]["e"]["bytes"] == 6


def test_negative_context_cap_rejected():
    with pytest.raises(ValueError, match="max_target_tokens"):
        s.Policy("document", max_target_tokens=-1)


def test_document_rows_enable_paired_bootstrap_without_raw_source():
    docs = [b"alpha beta " * 5, "café 👩‍💻".encode()]
    out = s.score_documents(docs, encoders(), s.byte_oracle, shared("grapheme", 16))
    assert len(out["documents"]) == 2
    assert all(len(x["source_sha256"]) == 64 for x in out["documents"])
    assert all("source_text" not in x for x in out["documents"])
    for label in encoders():
        assert sum(x["results"][label]["bytes"] for x in out["documents"]) == sum(map(len, docs))
        assert sum(x["results"][label]["nll_nats"] for x in out["documents"]) == pytest.approx(
            out["results"][label]["total_nll_nats"])
