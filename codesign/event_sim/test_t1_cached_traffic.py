import unittest

from .t1_cached_traffic import declared_layer_fanout, replay


def cached_trace(adaptation, widths):
    packet = dict(row_start=0, count=1, rows=64, valid_bytes=28416, padded_bytes=28672)
    return dict(
        adaptation=adaptation,
        cached=True,
        kv_cache=dict(kind="DynamicCache", key="torch.float32", value="torch.float32",
                      pruning=False),
        candidate_layout=dict(
            sector_bytes=512,
            embedding=dict(tiles_per_row=3, tile_bytes=1184),
            head=[packet],
            per_layer={"q": [packet]},
            per_expert={"gate": [packet]},
        ),
        records=[dict(id="a", prompt_ids=[1, 2], ids=[3, 4], end="eos")],
        decisions={"a": [dict(position=1, input_id=2, output_id=3, kv_before=0, kv_after=2),
                         dict(position=2, input_id=3, output_id=4, kv_before=2, kv_after=3)]},
        routes={"a": [[[token + rank for rank in range(width)] for width in widths]
                      for token in range(3)]},
    )


class CachedTrafficTest(unittest.TestCase):
    def test_variable_width_accounts_for_prefill_union_and_decode(self):
        early = [4]*6 + [2]*6
        for widths, profile in ((early, "early4"), (early[::-1], "late4")):
            with self.subTest(profile=profile):
                trace = cached_trace(dict(layer_fanout=widths, fanout=3, profile=profile), widths)
                self.assertEqual(declared_layer_fanout(trace), tuple(widths))
                phases = replay(trace)["a"]["phases"]
                self.assertEqual([p["expert_bundles"] for p in phases], [48, 36])
                self.assertEqual(phases[1]["projection"]["gate"]["padded_bytes"], 36*28672)
                trace["routes"]["a"][2].reverse()
                with self.assertRaisesRegex(ValueError, "invalid T1 route"):
                    replay(trace)

    def test_uniform_and_legacy_metadata(self):
        for width, adaptation in ((2, {"fanout": 2}), (3, {"fanout": 3}), (4, {})):
            with self.subTest(width=width):
                trace = cached_trace(adaptation, [width]*12)
                self.assertEqual(declared_layer_fanout(trace), (width,)*12)
                self.assertEqual(replay(trace)["a"]["phases"][1]["expert_bundles"], 12*width)

    def test_invalid_layer_widths(self):
        for widths in (None, [3]*11, [2]*12, [3]*11 + [True], [3]*11 + [3.0]):
            with self.subTest(widths=widths):
                with self.assertRaisesRegex(ValueError, "invalid T1 layer fanout"):
                    declared_layer_fanout({"adaptation": {"fanout": 3, "layer_fanout": widths}})
