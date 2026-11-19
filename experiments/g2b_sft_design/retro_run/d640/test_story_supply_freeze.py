import unittest

from experiments.g2b_sft_design.retro_run.d640 import story_supply_freeze as m


class StorySupplyFreezeTests(unittest.TestCase):
  def test_normalized_8gram_near_duplicate_and_overlap(self):
    a = "The fox walked over the hill and found a quiet river beside the old mill."
    b = "THE fox walked over the hill and found a quiet river beside the old mill!"
    self.assertTrue(m.near_duplicate(m.shingles(a), m.shingles(b)))
    self.assertTrue(m.overlap(a, ["Other prose. " + b]))
    self.assertFalse(m.overlap(a, ["A completely unrelated sentence about oceans and ships."]))


  def test_dedupe_drops_near_duplicate_and_panel_overlap(self):
    a = "A child found a brass key beneath the stone bridge and opened the garden gate."
    b = "A child found a brass key beneath the stone bridge and opened the garden gate!"
    c = "A sailor crossed the bay before sunrise and returned home with a silver bell."
    rows, report = m.deduplicate([{"text": a}, {"text": b}, {"text": c}], [c])
    self.assertEqual([r["text"] for r in rows], [a])
    self.assertEqual(report["within_source_or_cross_source_8gram_duplicate"], 1)
    self.assertEqual(report["evaluation_or_incumbent_overlap"], 1)


  def test_control_sampling_is_seeded_and_reports_bucket_shortage(self):
    stories = [{"id": f"s{i}", "tokens": 64} for i in range(2)]
    controls = [{"id": f"c{i}", "tokens": 64} for i in range(3)]
    one, report = m.match_control(stories, controls, "pair-1")
    two, _ = m.match_control(stories, controls, "pair-1")
    self.assertEqual([x["id"] for x in one], [x["id"] for x in two])
    self.assertTrue(report["within_1pct"])
    _, short = m.match_control(stories, controls[:1], "pair-1")
    self.assertEqual(short["shortages"], {64: 1})


  def test_length_and_source_split_guards(self):
    with self.assertRaises(ValueError):
        m.bucket(49)
    self.assertTrue(m.source_disjoint([{"source": "A"}], [{"source": "B"}]))
    self.assertFalse(m.source_disjoint([{"source": "A"}], [{"source": "A"}]))


  def test_frozen_manifest_serialization_stable(self):
    rows = [{"id": "b", "text": "x"}, {"id": "a", "text": "y"}]
    self.assertEqual(m.manifest_bytes(rows), m.manifest_bytes(rows))
    self.assertEqual(len(m.sha256(m.manifest_bytes(rows))), 64)

  def test_provenance_requires_explicit_human_or_synthetic_tag(self):
    row = dict(synthetic=True, source="SimpleStories", edition="e63b8ad",
               license="MIT", license_locator="card#license", source_record_id="r1")
    m.validate_provenance([row])
    for bad in (dict(row, synthetic=1), dict(row, license_locator="")):
      with self.assertRaises(ValueError):
        m.validate_provenance([bad])


  def test_origin_tag_is_required_and_consistent(self):
    human = dict(origin="human-pd", synthetic=False)
    synthetic = dict(origin="synthetic", synthetic=True)
    m.validate_origin([human, synthetic])
    for bad in (dict(human, origin="synthetic"), dict(synthetic, origin="misc"),
                dict(human, synthetic=True), {"synthetic": False}):
      with self.assertRaises(ValueError):
        m.validate_origin([bad])

  def test_mixed_arm_keeps_every_human_row_and_counts_origins(self):
    human = [{"id": f"h{i}", "origin": "human-pd", "synthetic": False,
              "supervised_tokens": 100 + i} for i in range(3)]
    synthetic = [{"id": f"s{i}", "origin": "synthetic", "synthetic": True,
                  "supervised_tokens": 200} for i in range(2)]
    arm = human + synthetic
    summary = m.mix_summary(arm)
    self.assertEqual(summary["human-pd"], {"rows": 3, "tokens": 303})
    self.assertEqual(summary["synthetic"], {"rows": 2, "tokens": 400})
    self.assertEqual(summary["total"], {"rows": 5, "tokens": 703})
    self.assertEqual(sum(r["origin"] == "human-pd" for r in arm), 3)


if __name__ == "__main__":
    unittest.main()
