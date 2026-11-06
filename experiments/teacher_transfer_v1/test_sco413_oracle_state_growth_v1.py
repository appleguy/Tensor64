"""Tests for sco413_oracle_state_growth_v1 (HOST, tokenizer-only; no model, no C1).

Run (no installs outside uv's cache, no bytecode/cache writes into the checkout):
  uv run --offline --no-project --with numpy --with tokenizers --with pytest \
      python -B -m pytest -p no:cacheprovider -q test_sco413_oracle_state_growth_v1.py
"""
from __future__ import annotations

import itertools
import json
import math
import random
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import sco413_oracle_state_growth_v1 as sg  # noqa: E402
from sco301_multitoken_completion_oracle_v1 import complete_byte_prefix  # noqa: E402

# Toy vocabularies: (bytes, id).  IDs are deliberately non-contiguous; b"ab" appears twice
# under different IDs (distinct teacher tokens with identical bytes must both be counted).
TOY_ASCII = [(b"a", 10), (b"b", 11), (b"c", 12), (b"ab", 20), (b"ab", 21), (b"bc", 22), (b"ca", 23),
             (b"abc", 30), (b"bca", 31), (b"aab", 32), (b"abca", 40)]
TOY_BYTES = [(b"a", 5), (b"\xc3", 6), (b"\xa9", 7), (b"\xc3\xa9", 8), (b"a\xc3", 9), (b"\xa9a", 14),
             (b"\xc3\xa9a", 15)]


def brute_force(pairs, target):
    """Literal definition by recursion over the whole vocabulary (no trie, no DP)."""
    out = {"segs": 0, "exact": 0, "queries": 0, "by_len": {}, "depth_counts": {}}

    def rec(cur: bytes, ntok: int) -> None:
        out["queries"] += 1
        out["depth_counts"][ntok] = out["depth_counts"].get(ntok, 0) + 1
        for b, _ in pairs:
            new = cur + b
            if new.startswith(target):
                out["segs"] += 1
                out["exact"] += int(new == target)
                out["by_len"][ntok + 1] = out["by_len"].get(ntok + 1, 0) + 1
            elif target.startswith(new):
                rec(new, ntok + 1)

    rec(b"", 0)
    return out


def brute_force_product(pairs, target):
    """Even blunter: every token sequence up to len(target) tokens, minimal-cover test."""
    toks = [b for b, _ in pairs]
    n = 0
    for k in range(1, len(target) + 1):
        for seq in itertools.product(toks, repeat=k):
            full = b"".join(seq)
            if full.startswith(target) and not b"".join(seq[:-1]).startswith(target):
                n += 1
    return n


def all_targets(alphabet: list[bytes], max_len: int):
    for n in range(1, max_len + 1):
        for combo in itertools.product(alphabet, repeat=n):
            yield b"".join(combo)


def check_target(vocab, pairs, target, memo, *, expand=False):
    bf = brute_force(pairs, target)
    st = sg.measure_piece(vocab, target, query_cap=10**9, time_cap_s=None, expand_success=expand, dp_memo=memo)
    assert not st.capped
    assert st.segmentations == bf["segs"], target
    assert st.exact_segmentations == bf["exact"], target
    assert st.overshoot_segmentations == bf["segs"] - bf["exact"], target
    assert st.queries == bf["queries"], target
    assert st.depth == max(bf["by_len"], default=0), target
    assert st.max_frontier == max(bf["depth_counts"].values()), target
    assert st.frontier_by_depth == bf["depth_counts"], target
    p = 1.0 / vocab.total
    expect = math.fsum(c * p ** m for m, c in bf["by_len"].items())
    assert st.mass_check == "1"
    assert abs(st.success_mass - expect) <= 1e-9 * expect, target
    assert st.dp_match == "1", target
    assert st.unresolved_mass == 0.0


def test_stub_path_count_equals_bruteforce_every_target_up_to_8_bytes_ab():
    """Acceptance check: exhaustive over every 1..8-byte target on a toy vocabulary."""
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    memo: dict = {}
    n = 0
    for t in all_targets([b"a", b"b"], 8):
        check_target(vocab, TOY_ASCII, t, memo, expand=False)
        n += 1
    assert n == 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256


def test_stub_path_count_equals_bruteforce_every_target_up_to_8_bytes_abc():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    memo: dict = {}
    n = 0
    for t in all_targets([b"a", b"b", b"c"], 8):
        check_target(vocab, TOY_ASCII, t, memo, expand=False)
        n += 1
    assert n == sum(3 ** k for k in range(1, 9))


def test_expanded_success_branches_equal_aggregate_folding():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    rng = random.Random(1)
    targets = list(all_targets([b"a", b"b", b"c"], 6))
    for t in rng.sample(targets, 250):
        a = sg.measure_piece(vocab, t, query_cap=10**9, time_cap_s=None)
        e = sg.measure_piece(vocab, t, query_cap=10**9, time_cap_s=None, expand_success=True)
        assert (a.segmentations, a.exact_segmentations, a.queries, a.depth, a.max_frontier) == \
               (e.segmentations, e.exact_segmentations, e.queries, e.depth, e.max_frontier)
        assert abs(a.success_mass - e.success_mass) <= 1e-12 * max(e.success_mass, 1e-300)


def test_nonascii_partial_utf8_byte_tokens_match_bruteforce():
    vocab = sg.ByteVocab("toyb", TOY_BYTES)
    memo: dict = {}
    for t in all_targets([b"a", b"\xc3", b"\xa9"], 6):
        check_target(vocab, TOY_BYTES, t, memo, expand=False)
    for t in all_targets([b"a", b"\xc3", b"\xa9"], 4):
        check_target(vocab, TOY_BYTES, t, memo, expand=True)


def test_literal_product_enumeration_agrees_for_short_targets():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    for t in all_targets([b"a", b"b", b"c"], 4):
        st = sg.measure_piece(vocab, t, query_cap=10**9, time_cap_s=None)
        assert st.segmentations == brute_force_product(TOY_ASCII, t), t


def test_duplicate_byte_strings_keep_distinct_ids():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    assert vocab.mult(b"ab") == 2 and vocab.total == len(TOY_ASCII)
    st = sg.measure_piece(vocab, b"ab", query_cap=10**6, time_cap_s=None)
    # root success tokens: ab, ab, abc, aab? (no: must START with 'ab') -> ab x2, abc, abca ; plus continue via 'a'
    assert st.root_success_tokens == 4
    assert st.exact_segmentations == 3        # (ab#20), (ab#21), (a,b)


def test_query_cap_marks_capped_with_unresolved_mass_never_silent():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    t = b"abcabcab"
    full = sg.measure_piece(vocab, t, query_cap=10**9, time_cap_s=None)
    cap = sg.measure_piece(vocab, t, query_cap=3, time_cap_s=None)
    assert cap.capped == 1 and "queries" in cap.cap_reason
    assert cap.queries == 3 < full.queries
    assert cap.unresolved_mass > 0.0
    assert cap.success_mass <= full.success_mass
    assert cap.success_mass + cap.unresolved_mass >= full.success_mass - 1e-15
    assert cap.dp_match == "na"


def test_depth_cap_marks_capped():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    st = sg.measure_piece(vocab, b"abcabcab", query_cap=10**9, time_cap_s=None, hop_cap=2)
    assert st.capped == 1 and "depth" in st.cap_reason and st.unresolved_mass > 0


def test_time_cap_marks_capped_and_keeps_partial_counts():
    vocab = sg.ByteVocab("toy", TOY_ASCII)
    st = sg.measure_piece(vocab, b"abcabcab", query_cap=10**9, time_cap_s=-1.0)
    assert st.capped == 1 and st.cap_reason == "time"
    assert st.mass_check == "na" and math.isnan(st.unresolved_mass)


def test_default_hop_cap_never_binds_on_all_single_byte_chain():
    pairs = [(bytes([i]), i) for i in range(4)]        # only single bytes: one segmentation per target
    vocab = sg.ByteVocab("bytes4", pairs)
    t = bytes([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
    st = sg.measure_piece(vocab, t, query_cap=10**9, time_cap_s=None, dp_memo={})
    assert not st.capped and st.depth == len(t) and st.queries == len(t) and st.segmentations == 1
    assert st.exact_segmentations == 1 and st.max_frontier == 1 and st.dp_match == "1"


def test_length_bucket_and_whitespace_flag():
    assert [sg.length_bucket(n) for n in (1, 2, 3, 4, 7, 8, 15, 16, 20)] == \
           ["1", "2-3", "2-3", "4-7", "4-7", "8-15", "8-15", "16+", "16+"]
    vocab = sg.ByteVocab("toy", TOY_ASCII + [(b" a", 50)])
    assert sg.measure_piece(vocab, b" a", query_cap=10**6, time_cap_s=None).lead_ws == 1
    assert sg.measure_piece(vocab, b"a ", query_cap=10**6, time_cap_s=None).lead_ws == 0


def test_nearest_rank_and_dist():
    v = list(range(1, 101))
    assert sg.nearest_rank(v, 50) == 50 and sg.nearest_rank(v, 95) == 95 and sg.nearest_rank(v, 100) == 100
    d = sg.dist([3, 1, 2])
    assert d["p50"] == 2 and d["max"] == 3 and d["n"] == 3
    assert sg.dist([]) == {"n": 0}


def _write_bytelevel_tokenizer(path: Path, tokens: list[bytes], specials: list[str], nonspecial_added: list[str] = ()):
    b2u = sg._bytes_to_unicode()
    vocab = {}
    for i, tok in enumerate(tokens):
        vocab["".join(b2u[b] for b in tok)] = i
    added = []
    nid = len(vocab)
    for s in specials:
        vocab_id = nid
        added.append({"id": vocab_id, "content": s, "special": True})
        nid += 1
    for s in nonspecial_added:
        added.append({"id": nid, "content": s, "special": False})
        nid += 1
    path.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added,
                                "normalizer": None}), encoding="utf-8")


def test_loader_bytelevel_mapping_specials_and_added(tmp_path):
    toks = [bytes([b]) for b in range(256)] + [b" the", "é".encode(), b"\n\n"]
    p = tmp_path / "tokenizer.json"
    _write_bytelevel_tokenizer(p, toks, ["<|eos|>"], ["<think>"])
    v = sg.load_byte_vocab(p, "t")
    assert v.mult(b" the") == 1 and v.mult("é".encode()) == 1 and v.mult(b"\n\n") == 1
    assert v.mult(b"<think>") == 1                      # non-special added token is ordinary
    assert v.mult(b"<|eos|>") == 0                      # special excluded
    assert v.total == len(toks) + 1
    assert v.info["special_ids_excluded"] == 1 and v.info["added_nonspecial_outside_vocab"] == 1
    assert v.info["bytelevel_unmappable_tokens"] == 0 and v.info["tokenizer_sha256"] == sg.sha256_file(p)
    pieces = sg.ultra_pieces(p)
    assert [i for i, _ in pieces] == sorted(i for i, _ in pieces) and len(pieces) == v.total


def test_prefix_range_and_count_with_ff_bytes():
    pairs = [(b"\xff", 1), (b"\xff\xff", 2), (b"\xff\x01", 3), (b"a", 4), (b"\xfe", 5)]
    v = sg.ByteVocab("ff", pairs)
    assert v.count_prefixed(b"\xff") == 3 and v.count_prefixed(b"\xff\xff") == 1
    assert v.count_prefixed(b"a") == 1 and v.count_prefixed(b"z") == 0


def test_oracle_is_reused_not_copied():
    assert sg.complete_byte_prefix is complete_byte_prefix
    assert sg.oracle.__file__.endswith("sco301_multitoken_completion_oracle_v1.py")
    src = Path(sg.__file__).read_text(encoding="utf-8")
    assert "def complete_byte_prefix" not in src and "def _checked_distribution" not in src


def test_literal_probability_one_stub_is_rejected_by_oracle_hence_wrapper():
    from sco301_multitoken_completion_oracle_v1 import TeacherBranch
    with pytest.raises(ValueError):
        complete_byte_prefix(b"ab", lambda h: [TeacherBranch(1, 1.0, b"a"), TeacherBranch(2, 1.0, b"b")])


def test_pipeline_end_to_end_on_toy_tokenizers(tmp_path):
    ult, teach = tmp_path / "ultra.json", tmp_path / "teach.json"
    singles = [bytes([b]) for b in range(256)]
    _write_bytelevel_tokenizer(ult, singles + [b" a", b"ab", b"abc", b" abc", b"abcabc"], ["<eos>", "<pad>"])
    _write_bytelevel_tokenizer(teach, singles + [b"ab", b"bc", b"abc", b" a", b" ab", b"abca", b"ca"], ["<eot>"])
    res = sg.run_teacher({"teacher": "toy", "tokenizer": teach, "ultra_path": ult, "query_cap": 10**6,
                          "time_cap_s": 5.0, "limit": 0, "verify_sample": 20})
    rows = res["rows"]
    assert len(rows) == 256 + 5
    assert all(r["dp_match"] == "1" and r["mass_check"] == "1" and r["capped"] == 0 for r in rows)
    assert res["meta"]["expand_vs_aggregate_mismatches"] == 0
    # piece "abcabc": histories via a|b|c..., ab|c.., abc.., abca..; check against brute force
    bf = brute_force([(k, i) for i, k in enumerate(singles + [b"ab", b"bc", b"abc", b" a", b" ab", b"abca", b"ca"])],
                     b"abcabc")
    row = next(r for r in rows if r["piece_hex"] == b"abcabc".hex())
    assert row["segmentations"] == bf["segs"] and row["queries"] == bf["queries"]
    summ = sg.summarize_teacher(rows, res["meta"])
    assert summ["overall"]["n_pieces"] == 261 and summ["overall"]["n_capped"] == 0
    assert summ["cross_checks"]["dp_mismatches"] == 0 and summ["cross_checks"]["mass_check_mismatches"] == 0
    assert set(summ["by_length"]) == set(sg.LEN_BUCKETS)
    assert summ["by_leading_ws"]["1"]["n_pieces"] >= 1
    proj = sg.project({"toy": summ}, {"toy": res["union"]})
    rec = sg.recommend({"toy": summ}, proj)
    assert proj["full_16k_pass"]["toy"]["shared_union_histories_all_pieces"] == res["union"]["union_histories"]
    assert res["union"]["by_max_piece_len"][str(res["union"]["longest_piece_bytes"])] == res["union"]["union_histories"]
    assert summ["dp_exact_all_pieces"]["queries_sum"] == sum(r["queries"] for r in rows)
    assert summ["uncapped"]["overall"]["n_pieces"] == 261 and not summ["overall"]["capped_pieces"]
    assert set(proj["c1_mismatch_24"]["toy"]["scenarios"]) == {"mean", "p95", "p99", "max"}
    assert res["union"]["all_256_single_byte_tokens"] is True
    assert rec["path_enumeration_cpu_sufficient"] is True
    out = tmp_path / "rows.csv"
    sg.write_csv(out, rows)
    assert out.read_text().splitlines()[0].split(",") == sg.CSV_COLUMNS
    with pytest.raises(FileExistsError):
        sg.write_csv(out, rows)                     # never overwrites


def test_union_histories_matches_explicit_enumeration():
    pairs = TOY_ASCII
    vocab = sg.ByteVocab("toy", pairs)
    pieces = [(1, b"abc"), (2, b"abca"), (3, b"bc"), (4, b"ca")]
    memo: dict = {}
    for _, b in pieces:
        sg.dp_piece(vocab, b, memo)
    uni = sg.union_histories(vocab, pieces, memo)
    strict = {b""} | {b[:i] for _, b in pieces for i in range(1, len(b))}
    brute = 0
    for pre in strict:
        # count token sequences whose concatenation == pre
        def count(s: bytes) -> int:
            if not s:
                return 1
            return sum(count(s[len(t):]) for t, _ in pairs if s.startswith(t))
        brute += count(pre)
    assert uni["union_histories"] == brute
    assert uni["by_max_piece_len"] == {"4": brute}
    longer = pieces + [(5, b"abcabcabc")]
    for _, b in longer:
        sg.dp_piece(vocab, b, memo)
    uni2 = sg.union_histories(vocab, longer, memo)
    vals = [uni2["by_max_piece_len"][k] for k in ("4", "8", "9")]
    assert vals[0] == brute and vals[0] <= vals[1] <= vals[2] == uni2["union_histories"]
    assert uni2["longest_piece_bytes"] == 9


REAL_ULTRA = sg.ULTRA_DIR / "direct" / "tokenizer.json"


@pytest.mark.skipif(not REAL_ULTRA.exists() or not sg.C1_MANIFEST.exists(), reason="private tokenizer files absent")
def test_real_ultra_identification_and_piece_set():
    u = sg.identify_ultra()
    assert u["established_from_c1_manifest"] and u["chosen_sha256"] == u["c1_manifest_student_tokenizer_sha256"]
    pieces = sg.ultra_pieces(u["chosen_path"])
    ids = [i for i, _ in pieces]
    assert len(pieces) == 16382 and 0 not in ids and 1 not in ids and ids[0] == 2 and ids[-1] == 16383
    assert sum(1 for _, b in pieces if len(b) == 1) == 256
