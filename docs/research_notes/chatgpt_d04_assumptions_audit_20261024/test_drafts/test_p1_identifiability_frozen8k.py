#!/usr/bin/env python3
"""CPU-only P1 identifiability proof + synthetic tokenizer hazard census.
Data source: Tensor64 public 8K tokenizer.json, no training text or teacher weights.
Do not confuse uniform ASCII-pair census with teacher probability-weighted error.
Run: PYTHONDONTWRITEBYTECODE=1 <Tensor64/.venv/bin/python> -B THIS_FILE
"""
from __future__ import annotations
import collections
import hashlib
import itertools
import json
import math
import sys
import unittest
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
STUDENT = ROOT / "experiments/t64_quality/tokenizer.json"
sys.dont_write_bytecode = True
TOK = Tokenizer.from_file(str(STUDENT))
SHA256 = hashlib.sha256(STUDENT.read_bytes()).hexdigest()


def first_student_id(text: str) -> int:
    toks = TOK.encode(text, add_special_tokens=False).ids
    if not toks:
        raise ValueError("empty first-token event")
    return toks[0]


def induced_first_student(tree: dict[tuple[str, ...], tuple[tuple[str | None, float], ...]]):
    """Enumerate finite teacher completions into canonical first STUDENT tokens.

    A None transition terminates (teacher EOS). Teacher steps are abstract
    emitted text tokens; probabilities are specified at each conditional state.
    """
    outcomes: dict[int, float] = collections.defaultdict(float)

    def visit(prefix: tuple[str, ...], weight: float):
        assert len(prefix) <= 16, "non-terminating tree"
        branches = tree[prefix]
        assert math.isclose(sum(p for _, p in branches), 1.0, abs_tol=1e-12)
        for emitted, p in branches:
            assert 0.0 <= p <= 1.0
            if not p:
                continue
            if emitted is None:
                outcomes[first_student_id("".join(prefix))] += weight * p
            else:
                visit(prefix + (emitted,), weight * p)

    visit((), 1.0)
    assert math.isclose(sum(outcomes.values()), 1.0, abs_tol=1e-12)
    return dict(outcomes)


def tree_with_p(p_ab: float):
    # Same first-token teacher logits in EVERY tree: teacher emits "a" with P=1.
    # Future teacher conditional differs: b with p_ab; a with 1-p_ab.
    return {
        (): (("a", 1.0),),
        ("a",): (("a", 1.0 - p_ab), ("b", p_ab)),
        ("a", "a"): ((None, 1.0),),
        ("a", "b"): ((None, 1.0),),
    }


def tree_with_finite_first_logits(p_ab: float, epsilon: float):
    """Both models have finite identical BOS logits for a,b: log(1-eps), log(eps)."""
    assert 0.0 < epsilon < 1.0
    tree = tree_with_p(p_ab)
    tree[()] = (("a", 1.0-epsilon), ("b", epsilon))
    tree[("b",)] = ((None, 1.0),)
    return tree


def total_variation(x: dict[int, float], y: dict[int, float]) -> float:
    return 0.5 * sum(abs(x.get(k, 0.0) - y.get(k, 0.0)) for k in set(x) | set(y))


def hazard_census(alphabet: str):
    """Uniform synthetic two-character combinations; no private corpus or logits."""
    unique = "".join(dict.fromkeys(alphabet))
    iso = {c: TOK.encode(c, add_special_tokens=False).ids for c in unique}
    n_changed = 0
    first_changed = 0
    witnesses = []
    for a, b in itertools.product(unique, repeat=2):
        joined = TOK.encode(a + b, add_special_tokens=False).ids
        isolated = iso[a] + iso[b]
        if joined != isolated:
            n_changed += 1
        if joined[0] != isolated[0]:
            first_changed += 1
            if len(witnesses) < 12:
                witnesses.append({"text": a+b, "joined": joined, "isolated": isolated})
    return {
        "num_chars": len(unique),
        "pairs": len(unique)**2,
        "different_full_tokenization": n_changed,
        "different_first_student_id": first_changed,
        "fraction_uniform_pairs": first_changed / len(unique)**2,
        "examples": witnesses,
    }


class ActualFrozenTokenizerProof(unittest.TestCase):
    def test_real_8k_has_merged_ab_and_unmerged_aa(self):
        a = first_student_id("a")
        ab = first_student_id("ab")
        aa = first_student_id("aa")
        self.assertNotEqual(ab, a)
        self.assertEqual(aa, a)
        # Thus first student token of final text requires knowing the NEXT
        # teacher emission, not merely the current teacher softmax.

    def test_same_first_teacher_logits_do_not_identify_first_student_distribution(self):
        a, ab = first_student_id("a"), first_student_id("ab")
        base = tree_with_p(0)
        opposite = tree_with_p(1)
        self.assertEqual(base[()], opposite[()])
        q0, q1 = induced_first_student(base), induced_first_student(opposite)
        self.assertEqual(q0, {a: 1.0})
        self.assertEqual(q1, {ab: 1.0})
        self.assertAlmostEqual(total_variation(q0, q1), 1.0)
        # If qhat depends ONLY on the same first-step teacher logits, it is
        # identical for both teachers; triangle inequality means at least one
        # teacher must have TV error >= 0.5, for ANY such predictor.
        naive_p1 = {a: 1.0}
        self.assertAlmostEqual(total_variation(naive_p1, q0), 0.0)
        self.assertAlmostEqual(total_variation(naive_p1, q1), 1.0)

    def test_finite_shared_first_logits_also_fail_to_identify_target(self):
        eps = 0.01
        lhs = tree_with_finite_first_logits(0, eps)
        rhs = tree_with_finite_first_logits(1, eps)
        self.assertEqual(lhs[()], rhs[()])
        finite_logits = [math.log(1-eps), math.log(eps)]
        z = sum(math.exp(x) for x in finite_logits)
        self.assertAlmostEqual(math.exp(finite_logits[0])/z, 0.99)
        self.assertAlmostEqual(math.exp(finite_logits[1])/z, 0.01)
        q0, q1 = induced_first_student(lhs), induced_first_student(rhs)
        self.assertAlmostEqual(total_variation(q0, q1), 0.99)
        self.assertGreaterEqual(total_variation(q0, q1)/2, 0.495-1e-12)
        # P1 at BOS always projects native teacher a->student a, b->student b.
        self.assertAlmostEqual(total_variation(q0, q1), 0.99)

    def test_mixture_probabilities_need_future_conditionals(self):
        a, ab = first_student_id("a"), first_student_id("ab")
        naive_p1 = {a: 1.0}
        for p in (0., .25, .5, .75, 1.):
            q = induced_first_student(tree_with_p(p))
            self.assertAlmostEqual(q.get(a, 0), 1-p)
            self.assertAlmostEqual(q.get(ab, 0), p)
            self.assertAlmostEqual(total_variation(q, naive_p1), p)

    def test_teacher_and_student_ends_can_match_while_next_student_token_differs(self):
        # The teacher's two one-byte ends {1,2}; on "ab" student's only
        # canonical token end is {2}. Every STUDENT token end aligns.
        teacher_ends = {1, 2}
        student_ends = {len("ab".encode("utf-8"))}
        self.assertEqual(student_ends & teacher_ends, student_ends)
        self.assertNotEqual(first_student_id("a"), first_student_id("ab"))

    def test_ascii_census_deterministic(self):
        alnum_space = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        full_ascii = "".join(map(chr, range(32, 127)))
        a = hazard_census(alnum_space)
        b = hazard_census(full_ascii)
        self.assertEqual((a["pairs"], a["different_first_student_id"]), (3969, 476))
        self.assertEqual((b["pairs"], b["different_first_student_id"]), (9025, 529))
        self.assertLessEqual(a["different_first_student_id"], a["different_full_tokenization"])
        self.assertLessEqual(b["different_first_student_id"], b["different_full_tokenization"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ActualFrozenTokenizerProof)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if outcome.wasSuccessful():
        summary = {
            "schema": "t64-CPU-synthetic-P1-identifiability-v1",
            "student_tokenizer": str(STUDENT),
            "student_tokenizer_sha256": SHA256,
            "scope": "uniform synthetic ASCII pairs, not natural text or probability mass",
            "alphanumeric_space": hazard_census(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "),
            "printable_ascii": hazard_census("".join(chr(x) for x in range(32,127))),
            "teacher_first_token_conditioning": {"a": 1.0},
            "endpoints_tv_distance": total_variation(
                induced_first_student(tree_with_p(0)),
                induced_first_student(tree_with_p(1))),
            "minimax_tv_lower_bound_for_any_same_first_step_predictor": 0.5,
            "p1_endpoint_tv_at_p_ab_1": total_variation(
                {first_student_id("a"): 1.0},
                induced_first_student(tree_with_p(1))),
        }
        print("SYNTHETIC_RESULT_JSON=" + json.dumps(summary, sort_keys=True))
    sys.exit(0 if outcome.wasSuccessful() else 1)
