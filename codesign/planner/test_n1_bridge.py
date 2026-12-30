"""Exercise the stock N1 source generator against the shared result join."""
from dataclasses import replace
from unittest import TestCase, main, mock

from codesign.planner import n1_live_host as live
from codesign.tick_e2e import whole_token


class N1Bridge(TestCase):
    def test_native_template_and_result_lease(self):
        catalog = live.host.shape.Shape()
        row_count = catalog.manifest["files"]["engram_rows.bin"]["bytes"] // 64
        geometry = {"resident": (64, 16), "state": (64, 16), "kv": (4096, 16),
                    "activation": (256, 16), "weights": (700000, 16), "logits": (8192, 16)}
        prepared = catalog, row_count, geometry
        for shift in (0, 65536):
            with self.subTest(shift=shift):
                window = tuple(bound + shift for bound in live.DEFAULT_WINDOW)
                joined = []

                def check(*args, **kwargs):
                    result = whole_token_join(*args, **kwargs)
                    joined.append(result)
                    return result

                whole_token_join = whole_token.join
                with mock.patch.object(whole_token, "join", side_effect=check):
                    source = live.source(prepared, window)
                (result,) = joined
                self.assertEqual([key for key, _, _ in result.streams],
                                 [f"head.{i}" for i in range(16)])
                self.assertEqual({len(p.transfers) for _, p, _ in result.streams}, {1, 2})
                name, plan, owner = result.streams[-1]
                self.assertEqual((name, owner), ("head.15", None))
                transfer, = plan.transfers
                self.assertEqual(transfer.consumers, ("use",))
                self.assertEqual((transfer.band.source, transfer.band.pi_bytes),
                                 tuple(catalog.cart[name]))
                writer = plan.bindings["logits.publish"]
                lo, hi, reader = writer["fixed_result"]
                self.assertEqual(writer["result_source"], transfer.id)
                self.assertIn(f"LIVE_logits={lo},LIVE_logits_SIZE=8192", source)
                self.assertEqual(hi - lo, 8192)
                output, = (r for r in result.reservations if r.id == "15/logits.publish.output@0")
                self.assertEqual((output.range, output.release), ((lo, hi), result.cuts[name].done))
                events = {e.id: e for e in result.model.graph.events}
                self.assertIn("15/use", events[output.acquire].prerequisites)
                self.assertNotIn(output.id, events["15/use"].writes)
                self.assertIn(output.id, events[output.acquire].writes)
                self.assertIn(output.id, events[output.release].reads)
                self.assertEqual(result.verify(result.witness), result.witness[output.release].end)
                if shift:
                    self.assertEqual(lo, original_lo + shift)
                else:
                    original_lo = lo

                with self.assertRaises(ValueError):
                    whole_token.join(result.streams)
                bad = replace(plan, bindings={**plan.bindings, "logits.publish": {
                    **writer, "result_source": "unknown transfer"}})
                with self.assertRaises(ValueError):
                    whole_token.join(((name, bad, owner),), after={name: ((reader, None),)})


if __name__ == "__main__":
    main()
