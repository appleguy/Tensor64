"""Synthetic policy regressions for source records and historical claim leads."""
import unittest
from retro_ocr_zarchive_sources import source_fields
from retro_ocr_temporal_claims import CASES


class HistoricalSourcePolicyTests(unittest.TestCase):
    def sample(self):
        return {
            "source_id":"official_dreamcast_us:issue_007",
            "sha256":"a"*64,"byte_length":12345,
            "publication":"official_dreamcast_us","issue_id":"issue_007",
            "cover_date":"2000-09","source_url":"https://example.invalid/original.pdf",
            "container":"pdf","page_count":126,
        }

    def test_unseen_colophon_is_unknown_not_absent_or_present(self):
        f=source_fields(self.sample(),0)
        self.assertIsNone(f["source_physical_page_count_includes_archive_colophon"])
        self.assertEqual(f["digitizer_colophon_candidates"],0)
        self.assertFalse(f["training_allowed"])

    def test_observed_colophon_is_recorded(self):
        src=self.sample()
        src["publication"]="nintendo_power"
        f=source_fields(src,1)
        self.assertTrue(f["source_physical_page_count_includes_archive_colophon"])
        self.assertEqual(f["source_subject_semantics"],
                         "named full SHA256 (not zarchive ADR-030 content binding)")

    def test_claim_ids_unique_and_pre_2002(self):
        self.assertEqual(len(CASES),len({r[0] for r in CASES}))
        self.assertTrue(all(r[3][:7]<="2002-09" for r in CASES))

    def test_advertisements_do_not_equate_to_release(self):
        ads=[r for r in CASES if r[4]=="advertisement"]
        self.assertEqual(len(ads),2)
        self.assertTrue(all(r[5] in ("marketing_claim_only","visual_only") for r in ads))
        self.assertTrue(all(r[6] is False for r in ads))

    def test_cancelled_dreamcast_release_separate_from_ad(self):
        ad=next(r for r in CASES if r[0]=="half_life_dreamcast_advertised")
        canceled=next(r for r in CASES if r[0]=="half_life_dreamcast_canceled_by_2002")
        self.assertLess(ad[3],canceled[3])
        self.assertTrue(canceled[6])
        self.assertTrue(all(e[0]<=canceled[3] for e in canceled[8]))


if __name__=="__main__":
    unittest.main()
