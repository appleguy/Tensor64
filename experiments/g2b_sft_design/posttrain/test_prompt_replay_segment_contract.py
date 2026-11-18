"""CPU-only characterization of the current hybrid path, not a packing implementation."""

from types import SimpleNamespace
import unittest

import torch

from experiments.t64_quality.moe_lookahead import LookaheadRouting, RouteCtx
from experiments.t64_quality.t64cs_hybrid import StreamedExpertPool, ngram_slot_ids


class PromptReplaySegmentContract(unittest.TestCase):
    def test_engram_history_crosses_an_unmarked_join(self):
        target = torch.tensor([[17, 19, 23]])
        for prefix in (torch.tensor([[5, 7]]), torch.tensor([[11, 13]])):
            isolated = ngram_slot_ids(target, 524287, 0)
            joined = ngram_slot_ids(torch.cat((prefix, target), dim=1), 524287, 0)
            for order, (single, packed) in enumerate(zip(isolated, joined), start=2):
                start = prefix.shape[1]
                mismatch = torch.nonzero(single[0] != packed[0, start:]).flatten()
                self.assertEqual(mismatch.tolist(), list(range(order - 1)))

    @torch.no_grad()
    def test_early_route_defaults_only_at_batch_row_start(self):
        route = LookaheadRouting(SimpleNamespace(
            moe_route_source="prev_token_early", d_model=2, rms_norm_eps=1e-6,
        ))
        route.default_h.zero_()
        target = torch.tensor([[[1., 2.], [3., 4.]]])
        prefix = torch.tensor([[[-1., -2.], [-3., -4.]]])
        isolated, joined = RouteCtx(), RouteCtx()
        route.set_source(isolated, target)
        route.set_source(joined, torch.cat((prefix, target), dim=1))
        torch.testing.assert_close(isolated.source[0], route.default_h)
        torch.testing.assert_close(joined.source[2], route.early_norm(prefix)[0, -1])
        self.assertFalse(torch.equal(joined.source[2], isolated.source[0]))
        torch.testing.assert_close(joined.source[3], isolated.source[1])

    @torch.no_grad()
    def test_fixed_capacity_can_couple_even_attention_isolated_rows(self):
        pool = StreamedExpertPool(d_model=2, hidden=1, num_experts=2)
        pool.dispatch_mode = "static"
        pool.w_gate_up.fill_(1)
        pool.w_down.fill_(1)
        # Four positions, two experts, top-1 and capacity factor 1 => two
        # slots per expert. Keep shape, activations and target routes fixed.
        # Positions 2,3 can stand for a second batch row: no attention path
        # from positions 0,1. Only edit which expert the first row requests.
        x, w = torch.ones(4, 2), torch.ones(4, 1)
        valid = torch.ones(4, dtype=torch.bool)
        separate, ok_drop = pool(x, torch.tensor([[1], [1], [0], [0]]), w, 2, valid=valid)
        collision, collision_drop = pool(x, torch.tensor([[0], [0], [0], [0]]), w, 2, valid=valid)
        self.assertTrue(torch.all(separate[2:] > 0))
        torch.testing.assert_close(collision[2:], torch.zeros_like(x[2:]))
        self.assertEqual(ok_drop.item(), 0.)
        self.assertEqual(collision_drop.item(), .5)
        # Same static extent, but invalid positions don't consume capacity.
        padded, padded_drop = pool(
            x, torch.zeros(4, 1, dtype=torch.long), w, 2,
            valid=torch.tensor([False, False, True, True]),
        )
        torch.testing.assert_close(padded[2:], separate[2:])
        self.assertEqual(padded_drop.item(), 0.)


if __name__ == "__main__":
    unittest.main()
