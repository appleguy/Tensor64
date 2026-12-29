"""Paired MLflow keys must replay the 1145 naming convention."""
import io
import tarfile
import unittest

from experiments import publish_pair


class PublishPairTest(unittest.TestCase):
    @staticmethod
    def pair_stream(entries):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, data in entries:
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        stream.seek(0)
        return stream

    def test_pair_stream_preserves_raw_bytes(self):
        data = {"metrics.jsonl": b'{"step":1}\n{"step":2}\n', "result.json": b'{"a": 1}'}
        self.assertEqual(publish_pair.read_pair_stream(self.pair_stream(data.items())), data)

    def test_pair_stream_rejects_incomplete_or_ambiguous_input(self):
        first = ("result.json", b"{}")
        for entries in ([first], [first, first], [first, ("metrics.jsonl", b"")],
                        [first, ("other.json", b"{}")]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                publish_pair.read_pair_stream(self.pair_stream(entries))

    def test_placement_and_frozen_metrics_use_raw_arm_for_lookup(self):
        name = "early+late"
        report = {
            name: [{"arm": name, "step": 4096, "held": {
                "128": {"ce": 5.15, "by_domain": {"books": 4.8}}}}],
            "frozen": {name: {"native": {"context": 128, "ce": 5.15}}},
            "late": [{"arm": "late", "step": 4096, "held": {"512": {"ce": 4.9}}}],
        }
        actual = dict(publish_pair.measurements(report))
        self.assertEqual(actual["early_plus_late.held128.ce", 4096], 5.15)
        self.assertEqual(actual["early_plus_late.held128.domain.books", 4096], 4.8)
        self.assertEqual(actual["early_plus_late.frozen128.native.ce", 4096], 5.15)
        self.assertEqual(actual["late.held512.ce", 4096], 4.9)
        self.assertEqual(report[name][0]["arm"], name)
        self.assertFalse(any("+" in key for key, _ in actual))

    def test_association_keys(self):
        report = {"step": 4096, "arms": {
            "early+late": {"summary": {"held": {"hits": [1, 3]}}},
            "off": {"summary": {"held": {"hits": []}}},
        }}
        self.assertEqual(dict(publish_pair.association_metrics(report)), {
            ("association.early_plus_late.held.hits", 4096): 2,
            ("association.off.held.hits", 4096): 0,
        })

    def test_distinct_arms_cannot_silently_merge(self):
        report = {arm: [{"arm": arm, "step": 1, "held": {"128": {"ce": 1.0}}}]
                  for arm in ("early+late", "early_plus_late")}
        with self.assertRaisesRegex(ValueError, "Duplicate metric"):
            publish_pair.collect_metrics(publish_pair.measurements(report))
