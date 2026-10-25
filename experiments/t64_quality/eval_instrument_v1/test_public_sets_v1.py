import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.t64_quality.eval_instrument_v1 import nll_dump as N, paired_stats as P, public_sets as S
from experiments.t64_quality.eval_instrument_v1.test_eval_instrument_v1 import CPU, EOS, CharTok, Uniform, tiny

KNOWN_COUNTS = {"arc_easy": 2376, "arc_challenge": 1172, "sciq_cb": 1000, "piqa": 1838, "hellaswag": 10042,
                "csqa": 1221, "lambada": 5153}


# ------------------------------------------------------------------------------------------------------- parsers
def test_view_rule_is_fixed_and_about_twenty_percent():
    assert S.view_of("hellaswag/00007") == "calibration" and S.view_of("arc_easy/Mercury_7216668") == "locked"
    ids = [f"x/{i}" for i in range(20000)]
    frac = sum(S.view_of(i) == "calibration" for i in ids) / len(ids)
    assert 0.19 < frac < 0.21 and all(S.view_of(i) == S.view_of(i) for i in ids[:50])


def test_hellaswag_preprocess_hand_checked():
    assert S.hs_preprocess("  How to [title]Do it [step] now  ") == "How to. Do it now"
    assert S.hs_preprocess("a  b") == "a b"


def test_parse_hellaswag_capitalize_lowercases_the_rest():
    rows = [{"ind": "180", "activity_label": "Sumo", "ctx_a": "Two men.", "ctx_b": "they Start To run",
             "endings": ["fight [title]x", "run", "sit", "jump"], "split_type": "zeroshot", "label": "1"},
            {"ind": "180", "activity_label": "Other", "ctx_a": "A.", "ctx_b": "he", "endings": ["a", "b", "c", "d"],
             "split_type": "indomain", "label": "0"}]
    items = S.parse_hellaswag("hellaswag", rows)
    assert items[0]["context"] == "Sumo: Two men. They start to run" and items[0]["choices"][0] == "fight. x"
    assert items[0]["gold"] == 1 and items[0]["answer"] == "run" and items[0]["category"] == "zeroshot"
    assert items[0]["id"] == "hellaswag/00000" and items[1]["id"] == "hellaswag/00001"  # upstream `ind` repeats


def test_parse_arc_letter_and_numeric_labels():
    rows = [{"id": "q1", "question": "Why?", "choices": {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]}, "answerKey": "C"},
            {"id": "q2", "question": "Which?", "choices": {"text": ["w", "x", "y"], "label": ["1", "2", "3"]}, "answerKey": "3"}]
    items = S.parse_arc("arc_easy", rows)
    assert [i["gold"] for i in items] == [2, 2] and items[1]["choices"] == ["w", "x", "y"]
    assert items[0]["context"] == "Question: Why?\nAnswer:" and items[0]["answer"] == "c" and items[0]["id"] == "arc_easy/q1"


def test_parse_sciq_piqa_csqa_lambada():
    sq = S.parse_sciq("sciq_cb", [{"question": "Q?", "distractor1": "d1", "distractor2": "d2", "distractor3": "d3",
                                   "correct_answer": "ok", "support": "long passage that is left out"}])[0]
    assert sq["choices"] == ["d1", "d2", "d3", "ok"] and sq["gold"] == 3 and "passage" not in sq["context"]
    pq = S.parse_piqa("piqa", [{"goal": "G", "sol1": "s1", "sol2": "s2", "label": 1}])[0]
    assert pq["choices"] == ["s1", "s2"] and pq["gold"] == 1 and pq["context"] == "Question: G\nAnswer:"
    cq = S.parse_csqa("csqa", [{"id": "abc", "question": "  Q?  ", "choices": {"label": list("ABCDE"), "text": list("vwxyz")},
                                "answerKey": "D"}])[0]
    assert cq["gold"] == 3 and cq["answer"] == "y" and cq["stem"] == "Q?" and cq["id"] == "csqa/abc"
    lb = S.parse_lambada("lambada", [{"text": "He said hello to Aidan"}, {"text": "a b  c"}])
    assert lb[0]["context"] == "He said hello to" and lb[0]["choices"] == ["Aidan"] and lb[0]["gold"] == 0
    assert lb[1]["context"] == "a b " and lb[1]["choices"] == ["c"]  # lm-eval: split(' ')[:-1] joined with ' '


def test_item_rejects_empty_choices_and_bad_gold():
    for choices, gold in [([], 0), (["a", " "], 0), (["a", "b"], 2), (["a", "b"], -1)]:
        with pytest.raises(ValueError):
            S._item("x", "1", "x", "s", "c", choices, gold)


def test_set_stats_chance_and_views():
    items = [S._item("x", i, "x", "s", "c", ["a", "b", "c", "d"] if i % 2 else ["a", "b"], 0) for i in range(10)]
    st = S.set_stats(items)
    assert st["items"] == 10 and st["views"]["calibration"] + st["views"]["locked"] == 10
    assert math.isclose(st["chance_accuracy"], (0.25 + 0.5) / 2) and st["choices_min"] == 2 and st["choices_max"] == 4
    one = S.set_stats([S._item("x", 1, "x", "s", "c", ["a"], 0)])
    assert one["chance_accuracy"] is None


def test_dumps_is_deterministic_and_sorted():
    it = S._item("x", 1, "x", "s", "c", ["é", "b"], 0)
    a, b = S.dumps_items([it]), S.dumps_items([dict(reversed(list(it.items())))])
    assert a == b and a.endswith(b"\n") and "é".encode() in a


def test_loader_reads_parquet_and_jsonl(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"id": ["a"], "question": ["Q"], "choices": [{"text": ["x", "y"], "label": ["A", "B"]}],
                             "answerKey": ["B"]}), tmp_path / "t.parquet")
    items = S.parse_arc("arc_easy", S.read_rows(tmp_path / "t.parquet"))
    assert items[0]["gold"] == 1 and items[0]["choices"] == ["x", "y"]
    (tmp_path / "t.jsonl").write_text('{"text": "one two"}\n{"text": "three four"}\n', encoding="utf-8")
    assert len(S.read_rows(tmp_path / "t.jsonl")) == 2


def test_build_set_refuses_a_file_that_is_not_the_pinned_one(tmp_path, monkeypatch):
    p = S.raw_path(tmp_path, "lambada")
    p.parent.mkdir(parents=True)
    p.write_text('{"text": "a b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="pinned"):
        S.build_set(tmp_path, "lambada")
    monkeypatch.setitem(S.SOURCES, "lambada", {**S.SOURCES["lambada"], "sha256": S.file_sha256(p)})
    assert len(S.build_set(tmp_path, "lambada")) == 1


def test_duplicate_ids_are_refused(tmp_path, monkeypatch):
    p = S.raw_path(tmp_path, "csqa")
    p.parent.mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    row = {"id": "same", "question": "Q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "A"}
    pq.write_table(pa.Table.from_pylist([row, row]), p)
    monkeypatch.setitem(S.SOURCES, "csqa", {**S.SOURCES["csqa"], "sha256": S.file_sha256(p)})
    with pytest.raises(ValueError, match="duplicate"):
        S.build_set(tmp_path, "csqa")


def test_contain_rows_two_per_item():
    it = S._item("x", 1, "x", "What is it?", "Question: What is it?\nAnswer:", ["cat", "dog"], 1)
    assert S.contain_rows([it]) == [{"id": "x/1#stem", "text": "What is it?"}, {"id": "x/1#gold", "text": "What is it? dog"}]


# ------------------------------------------------------------------------------------------- committed manifest
def test_committed_manifest_matches_the_code_pins():
    m = json.loads(S.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert m["schema"] == S.SCHEMA and m["view_rule"] == S.VIEW_RULE and m["harness_reference"] == S.HARNESS_REF
    assert len(m["harness_reference"]["commit"]) == 40 and set(m["sets"]) == set(S.SET_NAMES)
    for name, e in m["sets"].items():
        src = S.SOURCES[name]
        assert e["source"]["repo"] == src["repo"] and e["source"]["revision"] == src["revision"]
        assert e["source"]["sha256"] == src["sha256"] and len(src["revision"]) == 40 and len(e["set_sha256"]) == 64
        assert e["items"] == KNOWN_COUNTS[name] and sum(e["views"].values()) == e["items"]
        assert e["views"]["calibration"] / e["items"] == pytest.approx(0.2, abs=0.02)
        assert (e["chance_accuracy"] is None) == (name == "lambada")
    assert "mirror_of" in m["sets"]["piqa"]["source"] and "deviation_from_harness" in m["sets"]["sciq_cb"]


def test_manifest_is_reproduced_from_the_real_pinned_files():
    if not all(S.raw_path(S.DEFAULT_DATA, n).exists() for n in S.SET_NAMES):
        pytest.skip("raw public files not fetched (public_sets.py fetch)")
    committed = json.loads(S.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert S.build_manifest(S.DEFAULT_DATA, write_sets=False) == committed


# ----------------------------------------------------------------------------------------------- scoring path
def item(iid, ctx, choices, gold, view="locked"):
    return {"id": iid, "source": "arc_easy", "category": "arc_easy", "view": view, "context": ctx, "choices": choices, "gold": gold}


def test_uniform_model_ties_are_wrong_and_raw_vs_normalised_differ():
    L = math.log(32)
    # " ab" = 3 tokens / 3 bytes, " éé" = 3 tokens / 5 bytes: equal total NLL (tie), but éé is cheaper per byte
    rows = N.score_choices(Uniform(), CharTok(), EOS, [item("a", "xy", ["ab", "éé"], 1), item("b", "xy", ["ab", "éé"], 0),
                                                       item("c", "xy", ["cd", "efg"], 0)], CPU, 4)
    a, b, c = rows
    assert math.isclose(a["span_nll"], 3 * L, rel_tol=1e-5) and a["span_bytes"] == 5 and a["span_tokens"] == 3
    assert (a["correct"], a["correct_raw"]) == (1, 0)      # per-byte: gold wins; raw: tie -> wrong
    assert (b["correct"], b["correct_raw"]) == (0, 0)
    assert (c["correct"], c["correct_raw"]) == (0, 1)      # per-byte tie (every byte costs ln 32), raw: shorter gold wins
    s = N.summarize_choices(rows)
    assert math.isclose(s["span_bpb"], (3 * L + 3 * L + 3 * L) / math.log(2) / (5 + 3 + 3), rel_tol=1e-5)
    assert math.isclose(s["acc"], 1 / 3) and math.isclose(s["acc_raw"], 1 / 3) and math.isclose(s["chance"], 0.5)


def test_model_that_prefers_a_token_picks_the_choice_made_of_it():
    class Prefer(torch.nn.Module):
        def forward(self, x, left_ctx=None):
            lg = torch.full((x.shape[0], x.shape[1], 32), -5.0)
            lg[..., 1] = 5.0
            return lg, None
    tok = CharTok()
    c1 = next(c for c in "abcdefghijklmnopqrstuvwxyz" if tok.encode(c).ids == [1])
    c2 = "b" if c1 != "b" else "c"
    rows = N.score_choices(Prefer(), tok, EOS, [item("w", "q", [c2 * 4, c1 * 4, c2 * 4], 1), item("l", "q", [c1 * 4, c2 * 4], 1)], CPU, 2)
    assert [r["correct"] for r in rows] == [1, 0] and [r["correct_raw"] for r in rows] == [1, 0]
    assert rows[0]["n_choices"] == 3 and rows[0]["choice_nll"][1] < rows[0]["choice_nll"][0]


def test_single_choice_items_have_no_accuracy_and_match_answer_span():
    model, tok = tiny(), CharTok()
    its = [item(f"i{k}", "abc" * (k + 1), ["xy"], 0, "calibration" if k % 2 else "locked") for k in range(4)]
    rows = N.score_choices(model, tok, EOS, its, CPU, 2)
    ref = N.score_answer_span(model, tok, EOS, [{"id": i["id"], "source": "s", "category": "c", "context": i["context"],
                                                 "answer": "xy"} for i in its], CPU, 2)
    assert all("correct" not in r and "correct_raw" not in r for r in rows)
    for r, q in zip(rows, ref):
        for f in ("span_nll", "span_tokens", "span_bytes", "ctx_nll", "ctx_tokens", "ctx_bytes", "nll", "n_tokens", "n_bytes"):
            assert r[f] == pytest.approx(q[f], rel=1e-6)
    s = N.summarize_choices(rows)
    assert "acc" not in s and set(s["by_view"]) == {"calibration", "locked"} and s["by_view"]["locked"]["items"] == 2


def test_scoring_is_deterministic_and_batch_invariant():
    model, tok = tiny(), CharTok()
    its = [item(f"i{k}", "abc" * (k + 1), ["xy", "zzz", "q"], k % 3) for k in range(5)]
    r1, r2 = N.score_choices(model, tok, EOS, its, CPU, 3), N.score_choices(model, tok, EOS, its, CPU, 3)
    r3 = N.score_choices(model, tok, EOS, its, CPU, 1)
    assert r1 == r2
    for a, b in zip(r1, r3):
        assert a["choice_nll"] == pytest.approx(b["choice_nll"], rel=1e-3)
    assert all(math.isfinite(x) for r in r1 for x in r["choice_nll"])


def test_long_context_is_truncated_but_every_choice_token_is_kept():
    rows = N.score_choices(Uniform(), CharTok(), EOS, [item("l", "a" * 400, ["bb", "cccc"], 0)], CPU, 1)
    r = rows[0]
    assert r["choice_tokens"] == [3, 5] and r["n_tokens"] <= N.CONTEXT_LEN - 1


def test_paired_stats_reads_choice_rows_for_all_three_metrics(tmp_path):
    its = [item(f"i{k}", "ab" * (k % 3 + 1), ["xy", "zz"], k % 2) for k in range(30)]
    import numpy as np
    paths = []
    for seed in (0, 1):
        rows = N.score_choices(tiny(seed), CharTok(), EOS, its, CPU, 8)
        p = tmp_path / f"s{seed}.items.jsonl"
        N.write_items(p, {"set": "arc_easy", "set_sha256": "h"}, rows)
        paths.append(p)
    base, cand = P.load(paths[0]), P.load(paths[1])
    for metric in ("span_bpb", "acc", "acc_raw"):
        r = P.evaluate([base], cand, metric, reps=200, seed=1)
        assert r["n_items"] == 30 and np.isfinite(r["delta_vs_baseline_mean"])


def test_run_sets_scores_a_public_set_file_from_the_data_dir(tmp_path):
    sets = tmp_path / "sets"
    sets.mkdir()
    its = [{**item(f"arc_easy/{k}", "Question: q?\nAnswer:", ["yes", "no"], k % 2), "set": "arc_easy"} for k in range(6)]
    (sets / "public_arc_easy.jsonl").write_text("".join(json.dumps(i) + "\n" for i in its), encoding="utf-8")
    out = list(N.run_sets(tiny(), CharTok(), EOS, ["arc_easy"], tmp_path, CPU, 4))
    name, sha, rows = out[0]
    assert name == "arc_easy" and len(rows) == 6 and sha == S.file_sha256(sets / "public_arc_easy.jsonl")
    assert all(r["n_choices"] == 2 for r in rows)
