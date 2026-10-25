"""SYNTHETIC/TOY target-construction comparison tests (no teacher, no GPU, no repository data)."""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORDS = ("a", "ab", "abc", "b", "bc", "c")
PROBS = (0.10, 0.20, 0.30, 0.05, 0.15, 0.20)


def prefix_prob(prefix: str, depth: int = 8) -> float:
    """P(decoded bytes of an IID teacher start with `prefix`): brute-force recursion, independent of the repo oracle."""
    if not prefix:
        return 1.0
    total = 0.0
    for w, p in zip(WORDS, PROBS):
        if w.startswith(prefix):  # this token covers the whole remaining prefix
            total += p
        elif prefix.startswith(w) and depth > 0:  # this token is a proper prefix: continue with the rest
            total += p * prefix_prob(prefix[len(w):], depth - 1)
    return total


def tv(a, b):
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def test_result_file_reproduces():
    out = HERE / "compare_targets_toy_RESULT.json"
    tmp = Path(__file__).resolve().parent / "_rerun_compare_targets.json"
    try:
        subprocess.run([sys.executable, str(HERE / "compare_targets_toy.py"), "--out", str(tmp)],
                       check=True, capture_output=True, text=True)
        assert json.loads(tmp.read_text()) == json.loads(out.read_text())
    finally:
        tmp.unlink(missing_ok=True)


def test_hand_derived_numbers_match_independent_oracle():
    res = json.loads((HERE / "compare_targets_toy_RESULT.json").read_text())
    # first-piece buckets and exact first-character marginal agree (every token starts with a student letter)
    first = [prefix_prob(c) for c in "abc"]
    assert first == [0.6, 0.2, 0.2] or all(math.isclose(x, y) for x, y in zip(first, [0.6, 0.2, 0.2]))
    after_a = [prefix_prob("a" + c) / prefix_prob("a") for c in "abc"]
    assert all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(after_a, [0.1, 0.52 / 0.6, 0.02 / 0.6]))
    # pruned teacher keeps the exact single-letter tokens a, b, c and renormalises
    kept = [0.10, 0.05, 0.20]
    pruned = [x / sum(kept) for x in kept]
    assert math.isclose(tv(pruned, first), 0.3714285714285714, abs_tol=1e-12)
    # invalid reuse of the boundary distribution inside the token, and continuation-only conditional
    assert math.isclose(tv(first, after_a), 0.6666666666666666, abs_tol=1e-12)
    assert math.isclose(tv([0.0, 1.0, 0.0], after_a), 0.13333333333333333, abs_tol=1e-12)
    for teacher in res["teachers"].values():
        b, i = teacher["initial_boundary"], teacher["after_student_prefix_a"]
        assert b["p1_TV_vs_exact"] == 0.0
        assert math.isclose(b["pruned_TV_vs_exact"], tv(pruned, first), abs_tol=1e-12)
        assert math.isclose(i["reused_p1_TV_vs_exact"], tv(first, after_a), abs_tol=1e-12)
        assert math.isclose(i["continuation_only_TV_vs_full_exact"], tv([0.0, 1.0, 0.0], after_a), abs_tol=1e-12)
        assert math.isclose(i["end_mass_among_teacher_tokens_matching_a"], 1 / 6, abs_tol=1e-12)


def test_main_path_versus_decoded_prefix_gap():
    # the chunk "ab" has main-path likelihood 0.20 (one token) but decoded-prefix probability 0.52
    assert math.isclose(prefix_prob("ab"), 0.52, abs_tol=1e-12)
    assert math.isclose(prefix_prob("ab") - 0.20, 0.32, abs_tol=1e-12)
    assert math.isclose(prefix_prob("a") - 0.10, 0.50, abs_tol=1e-12)
    assert math.isclose(prefix_prob("abc") - 0.30, 0.056, abs_tol=1e-12)
