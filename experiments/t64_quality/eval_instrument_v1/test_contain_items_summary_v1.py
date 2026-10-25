"""Branch tests for the per-set contamination summary: every flag path, the unscanned counts, BLiMP pairs, no-flag controls."""
import unittest

from experiments.t64_quality.eval_instrument_v1.contain_items_summary_v1 import item_key, markdown, summarize


def ex(rid, dom, matched, total=1):
    return {"id": rid, "domain": dom, "distinct_shingles": total, "matched": matched, "frac": float(matched) / total if total else 0.0}


def sh(rid, dom, matched, total):
    return {"id": rid, "domain": dom, "distinct_shingles": total, "matched": matched, "frac": matched / total if total else 0.0}


class SummaryTests(unittest.TestCase):
    def build(self):
        exact = [
            ex("s/a#stem", "s", 0), ex("s/a#gold", "s", 1),            # a: exact gold
            ex("s/b#stem", "s", 1), ex("s/b#gold", "s", 0),            # b: exact stem
            ex("s/c#stem", "s", 0), ex("s/c#gold", "s", 0),            # c: sh8 half
            ex("s/d#stem", "s", 0), ex("s/d#gold", "s", 0),            # d: sh8 below the flag fraction
            ex("s/e#stem", "s", 0, total=0), ex("s/e#gold", "s", 0, total=0),  # e: too short for exact
            ex("s/f#stem", "s", 0), ex("s/f#gold", "s", 0),            # f: clean
        ]
        shingle = [
            sh("s/a#stem", "s", 0, 5), sh("s/a#gold", "s", 5, 6),
            sh("s/b#stem", "s", 3, 3), sh("s/b#gold", "s", 3, 4),      # stem windows alone must not flag b through the shingle rule
            sh("s/c#stem", "s", 0, 4), sh("s/c#gold", "s", 5, 10),
            sh("s/d#stem", "s", 0, 4), sh("s/d#gold", "s", 2, 10),
            sh("s/e#stem", "s", 0, 0), sh("s/e#gold", "s", 0, 0),
            sh("s/f#stem", "s", 0, 4), sh("s/f#gold", "s", 0, 10),
        ]
        return exact, shingle

    def test_item_key(self):
        self.assertEqual(item_key("arc_easy/Mercury_1#gold"), ("arc_easy/Mercury_1", "gold"))
        self.assertEqual(item_key("blimp/x/3#bad"), ("blimp/x/3", "bad"))

    def test_flag_paths_and_tiers(self):
        c = summarize(*self.build())["s"]
        self.assertEqual((c["items"], c["flagged"], c["kept"]), (6, 3, 3))  # a (exact gold), b (exact stem), c (50% windows)
        self.assertEqual(c["gold_exact"], 1)
        self.assertEqual(c["stem_exact"], 1)
        self.assertEqual(c["gold_sh8_any"], 4)   # a, b, c, d
        self.assertEqual(c["gold_sh8_ge25"], 3)  # a 83%, b 75%, c 50% (d is 20%)
        self.assertEqual(c["gold_sh8_ge50"], 3)
        self.assertEqual(c["gold_sh8_all"], 0)
        self.assertEqual(c["gold_exact_unscanned"], 1)
        self.assertEqual(c["gold_sh8_unscanned"], 1)

    def test_blimp_pair_is_flagged_by_either_sentence(self):
        exact = [ex("blimp/p/0#good", "blimp", 1), ex("blimp/p/0#bad", "blimp", 0),
                 ex("blimp/p/1#good", "blimp", 0), ex("blimp/p/1#bad", "blimp", 0),
                 ex("blimp/p/2#good", "blimp", 0), ex("blimp/p/2#bad", "blimp", 0)]
        shingle = [sh("blimp/p/0#good", "blimp", 0, 3), sh("blimp/p/0#bad", "blimp", 0, 3),
                   sh("blimp/p/1#good", "blimp", 0, 3), sh("blimp/p/1#bad", "blimp", 2, 3),
                   sh("blimp/p/2#good", "blimp", 0, 3), sh("blimp/p/2#bad", "blimp", 0, 3)]
        c = summarize(exact, shingle)["blimp"]
        self.assertEqual((c["items"], c["flagged"], c["kept"]), (3, 2, 1))
        table = markdown({"blimp": c})
        self.assertIn("| blimp | 3 | 2 | 1 |", table)

    def test_all_clean_input_flags_nothing(self):
        exact = [ex("t/x#stem", "t", 0), ex("t/x#gold", "t", 0)]
        shingle = [sh("t/x#stem", "t", 0, 5), sh("t/x#gold", "t", 0, 6)]
        c = summarize(exact, shingle)["t"]
        self.assertEqual((c["flagged"], c["kept"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
