import unittest

from experiments.t64_quality.specdec_acceptance_v1 import (
    ReplayCounters,
    first_utf8_window,
    prompt_ngram_proposal,
    replay_ngram,
    select_rows,
)


class SpeculativeAcceptanceTests(unittest.TestCase):
    def test_utf8_window_never_splits_a_codepoint(self):
        text = "a" * 1023 + "é" + "z"
        window = first_utf8_window(text, 1024)
        self.assertEqual(len(window.encode("utf-8")), 1023)
        self.assertEqual(window, "a" * 1023)

    def test_ngram_lookup_copies_after_most_recent_suffix_match(self):
        context = [1, 2, 3, 1, 2, 4, 1, 2]
        self.assertEqual(prompt_ngram_proposal(context, n=2, k=3), [4, 1, 2])

    def test_ngram_lookup_returns_empty_without_an_earlier_match(self):
        self.assertEqual(prompt_ngram_proposal([1, 2, 3], n=2, k=4), [])

    def test_replay_counts_exact_prefix_acceptance_and_target_correction(self):
        prompt = [10, 11]
        target = [4, 5, 6, 7]

        def draft(context, width):
            if len(context) == len(prompt):
                return [4, 5, 99][:width]
            return [7][:width]

        counters = ReplayCounters(k=3)
        counters.replay_window(prompt, target, draft)
        result = counters.summary()

        self.assertEqual(counters.accepted_tokens, 3)
        self.assertEqual(counters.target_fallback_tokens, 1)
        self.assertEqual(counters.verify_steps, 2)
        self.assertEqual(
            [row["accepted"] for row in result["positions"]],
            [2, 1, 0],
        )
        self.assertEqual(
            [row["prefix_reached"] for row in result["positions"]],
            [2, 1, 1],
        )
        self.assertEqual(result["accepted_prefix_histogram"], {"0": 0, "1": 1, "2": 1, "3": 0})

    def test_replay_ngram_conserves_target_tokens(self):
        counters = replay_ngram(
            prompt=[1, 2, 1, 2],
            target=[3, 4, 1, 2, 3, 4],
            n=2,
            k=4,
        )
        self.assertEqual(counters.accepted_tokens + counters.target_fallback_tokens, 6)

    def test_domain_sample_is_stable_and_respects_limit(self):
        rows = [
            {"doc_id": f"a-{i}", "domain": "a", "bytes": 10, "text": "a"}
            for i in range(8)
        ] + [
            {"doc_id": f"b-{i}", "domain": "b", "bytes": 10, "text": "b"}
            for i in range(8)
        ]
        first = select_rows(rows, 6)
        second = select_rows(list(reversed(rows)), 6)
        self.assertEqual([row["doc_id"] for row in first], [row["doc_id"] for row in second])
        self.assertEqual(len(first), 6)
        self.assertEqual({row["domain"] for row in first}, {"a", "b"})


if __name__ == "__main__":
    unittest.main()
