import unittest

from .v6_trace import Prediction
from .v6_verify_reuse import PAGE_BYTES, Block, accumulate, oracle, price, suffix_draft, verify


def history(tokens, routes=((0, 1, 2, 3),) * 12):
    return [Prediction(token, output, routes) for token, output in zip(tokens, tokens[1:])]


class VerificationTest(unittest.TestCase):
    def test_suffix_longest_then_recent_with_committed_inputs_only(self):
        self.assertEqual(suffix_draft([2, 3, 5, 2, 3, 6, 2, 3], 2), (6, 2))
        self.assertEqual(suffix_draft([2, 3, 5], 3), ())
        self.assertEqual(list(verify(history([2, 3, 4, 3, 4, 7]), 4)),
                         [Block(1, 1, 0), Block(2, 1, 0), Block(3, 2, 1)])

    def test_rejected_tail_does_not_rejoin_after_same_later_token(self):
        seq = history([9, 2, 3, 4, 7])
        seen = []
        def draft(committed, limit):
            seen.append(tuple(committed))
            return (8, 4) if len(committed) == 2 else ()
        self.assertEqual(list(verify(seq, 3, draft)),
                         [Block(1, 1, 2), Block(2, 1, 0), Block(3, 1, 0)])
        self.assertEqual(seen, [(9, 2), (9, 2, 3), (9, 2, 3, 4)])

    def test_terminal_bonus_charges_launched_rows_past_eos(self):
        seq = history([9, 2, 3, 7])
        self.assertEqual(list(verify(seq, 4, lambda *_: (3, 4, 5))), [Block(1, 2, 2)])
        self.assertEqual(list(oracle(seq, 4)), [Block(1, 2, 0)])

    def test_expert_union_uses_first_verified_position_and_bounds_unknown(self):
        seq = history([9, 2, 3, 7])
        bundle = 10 * PAGE_BYTES
        policies = {"fixed4": ([{}, {(0, 0): 3}], 0, 0)}
        totals, reads = accumulate(seq, [Block(1, 2, 2)], policies, bundle)
        self.assertEqual(totals["known_experts"], 48)
        self.assertEqual(totals["extra_experts"], 96)
        self.assertEqual(reads["cold"], 48 * bundle)
        self.assertEqual(reads["fixed4"], reads["cold"])

        fixture = dict(head=dict(pi_bytes=300, consumer_ms=200),
                       expert=dict(pi_bytes=48 * bundle, consumer_ms=400),
                       pi_mb_s=50, contexts={"128": dict(
                           body=dict(pi_bytes=100, zero_pi_ms=250), embedding_pi_bytes=10,
                           remaining_serial_proxy_ms=50, scalable_compute_proxy_ms=850)})
        report = price(totals, reads, {"cold": [0, 0], "fixed4": [0, 0]}, fixture)
        low = report["modes"]["all_overlap"]["contexts"]["128"]
        high = report["modes"]["zero_overlap"]["contexts"]["128"]
        self.assertEqual(low["pi_per_useful"], dict(head=150, body=50, expert=24 * bundle,
                                                   embedding=20))
        self.assertEqual(high["pi_per_useful"]["expert"], 72 * bundle)
        self.assertEqual(low["full"][1200]["compute_path_ms"], 1800)
        self.assertEqual(high["full"][1200]["compute_path_ms"], 1800)
        self.assertEqual(low["generous"][1200]["compute_path_ms"], 525)
        self.assertEqual(high["generous"][1200]["compute_path_ms"], 925)


if __name__ == "__main__":
    unittest.main()
