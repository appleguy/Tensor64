#!/usr/bin/env python3
"""Task-local synthetic CPU oracle: not a real teacher, tokenizer, or N64 run.

Finite-state teachers with rational probabilities demonstrate that observed
token boundary agreement and one-row logit projection cannot determine
the induced distribution on decoded UTF-8 strings.
Run: python3 -B turn-3.synthetic_oracle.py --receipt <task-dir>/turn-3.oracle_receipt.json
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata
import unittest

EOS = "<EOS>"

def transition_tables():
    a = {
        (): {"ab": F(2, 5), "a": F(7, 20), "b": F(1, 4)},
        ("ab",): {EOS: F(1)},
        ("a",): {"b": F(1, 5), "c": F(4, 5)},
        ("a", "b"): {EOS: F(1)},
        ("a", "c"): {EOS: F(1)},
        ("b",): {EOS: F(1)},
    }
    b = {
        (): {"a": F(3, 4), "b": F(1, 4)},
        ("a",): {"b": F(47, 75), "c": F(28, 75)},
        ("a", "b"): {EOS: F(1)},
        ("a", "c"): {EOS: F(1)},
        ("b",): {EOS: F(1)},
    }
    return a, b

def enumerate_paths(table):
    """Each output is (token path excluding EOS, decoded string, joint mass)."""
    out = []
    def rec(tokens, mass):
        choices = table[tokens]
        if sum(choices.values(), F(0)) != 1:
            raise ValueError("transition row not normalized: " + repr(tokens))
        for token, prob in choices.items():
            if prob < 0:
                raise ValueError("negative probability")
            if token == EOS:
                out.append((tokens, "".join(tokens), mass * prob))
            else:
                if len(tokens) > 12:
                    raise ValueError("unbounded path")
                rec(tokens + (token,), mass * prob)
    rec((), F(1))
    if sum((p for _, _, p in out), F(0)) != 1:
        raise ValueError("path mass does not sum to one")
    return out

def string_mass(paths):
    probs = defaultdict(F)
    for _, decoded, prob in paths:
        probs[decoded] += prob
    return dict(probs)

def student_next_distribution(paths, prefix=()):
    """Deterministic single-ASCII-letter student tokenizer, EOS explicit."""
    numerator = defaultdict(F)
    denominator = F(0)
    for _, decoded, mass in paths:
        if any(ch not in "abc" for ch in decoded):
            raise ValueError("toy student tokenizer only accepts a,b,c")
        encoded = tuple(decoded) + (EOS,)
        if encoded[:len(prefix)] == prefix:
            denominator += mass
            numerator[encoded[len(prefix)]] += mass
    if denominator == 0:
        raise ValueError("unreachable student prefix")
    return {token: mass / denominator for token, mass in numerator.items()}

def path_mass(table, path):
    mass = F(1)
    prefix = ()
    for token in path:
        mass *= table[prefix][token]
        if token != EOS:
            prefix += (token,)
    if path[-1] != EOS:
        raise ValueError("EOS required")
    return mass

def token_ends(tokens):
    ends = []
    size = 0
    for token in tokens:
        if token == EOS:
            raise ValueError("EOS is not a text boundary")
        size += len(token.encode("utf-8"))
        ends.append(size)
    return set(ends)

def boundary_coverage(student, teacher):
    if "".join(student) != "".join(teacher):
        raise ValueError("different decoded bytes")
    student_ends = token_ends(student)
    return F(len(student_ends & token_ends(teacher)), len(student_ends))

def normalization_record(s):
    canonical = unicodedata.normalize("NFC", s)
    a, b = s.encode("utf-8"), canonical.encode("utf-8")
    return {
        "source_sha256": hashlib.sha256(a).hexdigest(),
        "canonical_sha256": hashlib.sha256(b).hexdigest(),
        "source_bytes": len(a),
        "canonical_bytes": len(b),
        "changed": a != b,
    }

def bits_per_byte(p, n_bytes):
    return -math.log2(float(p)) / n_bytes

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.teacher_a, cls.teacher_b = transition_tables()
        cls.paths_a = enumerate_paths(cls.teacher_a)
        cls.paths_b = enumerate_paths(cls.teacher_b)

    def test_f1_string_marginals_exact(self):
        goal = {"ab": F(47, 100), "ac": F(28, 100), "b": F(1, 4)}
        self.assertEqual(string_mass(self.paths_a), goal)
        self.assertEqual(sum(goal.values(), F(0)), 1)
        self.assertEqual(len(self.paths_a), 4)
        self.assertEqual(path_mass(self.teacher_a, ("ab", EOS)), F(2, 5))
        self.assertEqual(path_mass(self.teacher_a, ("a", "b", EOS)), F(7, 100))
        self.assertNotEqual(F(2, 5), goal["ab"])

    def test_f1_student_conditional_exact(self):
        self.assertEqual(student_next_distribution(self.paths_a), {"a": F(3, 4), "b": F(1, 4)})
        self.assertEqual(student_next_distribution(self.paths_a, ("a",)),
                         {"b": F(47, 75), "c": F(28, 75)})
        for prefix in [("a", "b"), ("a", "c"), ("b",)]:
            self.assertEqual(student_next_distribution(self.paths_a, prefix), {EOS: F(1)})

    def test_negative_naive_prefix_lookup(self):
        naive = F(3, 4) * self.teacher_a[("a",)]["b"]
        true = string_mass(self.paths_a)["ab"]
        self.assertEqual(naive, F(3, 20))
        self.assertEqual(true, F(47, 100))
        self.assertEqual(true / naive, F(47, 15))
        self.assertGreater(float(F(47, 75) - F(1, 5)), 0.42)
        self.assertAlmostEqual(bits_per_byte(naive, 2) - bits_per_byte(true, 2),
                               math.log2(47/15)/2, places=12)

    def test_equal_student_distribution_despite_boundary_change(self):
        self.assertEqual(string_mass(self.paths_b), string_mass(self.paths_a))
        self.assertEqual(student_next_distribution(self.paths_b, ("a",)),
                         student_next_distribution(self.paths_a, ("a",)))
        # Canonical tokenize "ab" as [ab] versus [a,b]; student is [a,b].
        self.assertEqual(boundary_coverage(("a", "b"), ("ab",)), F(1, 2))
        self.assertEqual(boundary_coverage(("a", "b"), ("a", "b")), F(1))
        self.assertEqual(path_mass(self.teacher_b, ("a", "b", EOS)), F(47, 100))
        self.assertNotEqual(path_mass(self.teacher_a, ("ab", EOS)),
                            path_mass(self.teacher_b, ("a", "b", EOS)))

    def test_bpe_prefix_segmentation_can_change_on_extension(self):
        # Demonstrates why a reset at fixed byte offset is not automatically
        # a boundary in the canonical tokenization of the full string.
        vocab = ("ab", "a", "b", "c")
        def greedy(s):
            result = []
            while s:
                t = next((v for v in vocab if s.startswith(v)), None)
                if t is None:
                    raise ValueError("missing token")
                result.append(t)
                s = s[len(t):]
            return tuple(result)
        self.assertEqual(greedy("a"), ("a",))
        self.assertEqual(greedy("ab"), ("ab",))
        self.assertNotEqual(greedy("ab")[:len(greedy("a"))], greedy("a"))
        self.assertEqual("".join(greedy("a")), "a")
        self.assertEqual("".join(greedy("ab")), "ab")

    def test_top_k_missing_mass_cannot_be_assumed_zero(self):
        top2 = sorted(self.teacher_a[()].items(), key=lambda kv: -kv[1])[:2]
        self.assertEqual([token for token, _ in top2], ["ab", "a"])
        kept = sum((v for _, v in top2), F(0))
        self.assertEqual(kept, F(3, 4))
        self.assertEqual(1 - kept, F(1, 4))
        visible_a = sum((v for t, v in top2 if t.startswith("a")), F(0))
        self.assertEqual(visible_a, F(3, 4))
        self.assertEqual(visible_a / kept, F(1))
        true = student_next_distribution(self.paths_a)
        self.assertEqual(true["a"], F(3, 4))
        self.assertEqual(true["b"], F(1, 4))
        # Without the omitted token identities, first-byte P(a) lies in [0.75, 1].
        self.assertLessEqual(visible_a, true["a"])
        self.assertLessEqual(true["a"], visible_a + (1-kept))

    def test_nfc_and_special_token_guardrails(self):
        decomposed = normalization_record("e\u0301")
        precomposed = normalization_record("\u00e9")
        self.assertEqual((decomposed["source_bytes"], decomposed["canonical_bytes"]), (3, 2))
        self.assertTrue(decomposed["changed"])
        self.assertFalse(precomposed["changed"])
        self.assertNotEqual(decomposed["source_sha256"], decomposed["canonical_sha256"])
        self.assertEqual(decomposed["canonical_sha256"], precomposed["canonical_sha256"])
        for text in ["\x00", "\n", " 123", "<|endoftext|>", "!!"]:
            self.assertEqual(text.encode("utf-8").decode("utf-8"), text)
        self.assertNotEqual("<|endoftext|>", EOS)
        with self.assertRaises(UnicodeDecodeError):
            b"\xff".decode("utf-8")

def receipt():
    a, b = transition_tables()
    p = enumerate_paths(a)
    m = string_mass(p)
    c = student_next_distribution(p, ("a",))
    naive = F(3, 20)
    return {
        "evidence_class": "synthetic_CPU_only",
        "teacherA_paths": [{"tokens": list(t) + [EOS], "decoded": s, "probability": str(v)}
                           for t, s, v in p],
        "string_mass": {k: str(v) for k, v in sorted(m.items())},
        "teacherB_string_mass_matches": m == string_mass(enumerate_paths(b)),
        "student_continuation_after_a": {k: str(v) for k, v in sorted(c.items())},
        "canonical_teacherA_ab_probability": str(F(2, 5)),
        "teacherA_ab_string_marginal": str(m["ab"]),
        "naive_hybrid_ab_probability": str(naive),
        "naive_excess_bits_per_byte": bits_per_byte(naive, 2) - bits_per_byte(m["ab"], 2),
        "boundary_coverage_teacherA_ab": str(boundary_coverage(("a","b"), ("ab",))),
        "boundary_coverage_teacherB_ab": str(boundary_coverage(("a","b"), ("a","b"))),
        "top2_retained_mass": str(F(3, 4)),
        "top2_omitted_mass": str(F(1, 4)),
        "nfc_decomposed": normalization_record("e\u0301"),
        "nfc_precomposed": normalization_record("\u00e9"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    info = receipt()
    info["tests_run"] = result.testsRun
    info["tests_failures"] = len(result.failures)
    info["tests_errors"] = len(result.errors)
    tmp = args.receipt.with_name(args.receipt.name + ".tmp")
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.receipt)
    print("SYNTHETIC_ORACLE_OK", args.receipt, "tests", result.testsRun)

if __name__ == "__main__":
    main()
