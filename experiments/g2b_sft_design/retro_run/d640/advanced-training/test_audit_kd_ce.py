"""Small receipt fixtures: statistical pairing and fail-closed input validation."""
import json
import tempfile
import unittest
from pathlib import Path

import audit_kd_ce as audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.kd, self.ce = self.base / "kd", self.base / "ce"
        self.write_arm(self.kd, self.rows(.25, .5))
        self.write_arm(self.ce, self.rows(0, 0))

    @staticmethod
    def rows(delta, eos_delta):
        return [
            {"id": f"item-{i}", "mismatch_id": f"item-{(i + 1) % 3}",
             **{c: {"n": i + 2, "ans_nats": (i + 2 + delta + j / 10) * (i + 2),
                    "eos_nats": i + 3 + eos_delta + j / 10}
                for j, c in enumerate(audit.CONDITIONS)}}
            for i in range(3)
        ]

    @staticmethod
    def write_arm(root, rows):
        folder = root / "score/score_panel"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "heldout_rows.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        summary = {"ckpt": str(root / "final.pt"), "heldout": {"items": len(rows)}}
        for c in audit.CONDITIONS:
            mean = sum(r[c]["ans_nats"] / r[c]["n"] for r in rows) / len(rows)
            summary["heldout"]["nll_" + c] = {
                "mean": mean, "lo": max(0, mean - 1), "hi": mean + 1}
            summary["heldout"]["eos_" + c] = sum(r[c]["eos_nats"] for r in rows) / len(rows)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def run_audit(self, **context):
        return audit.audit(self.kd, self.ce, panels=["panel"], reps=40, **context)

    def test_paired_constant_delta_despite_overlapping_arm_intervals(self):
        result = self.run_audit()
        panel = result["panels"][0]
        self.assertEqual(panel["answer_tokens"], sum(r["own"]["n"] for r in self.rows(0, 0)))
        self.assertEqual(panel["paired_delta"]["nll_own"],
                         {"mean": .25, "lo": .25, "hi": .25})
        self.assertEqual(panel["paired_delta"]["eos_own"],
                         {"mean": .5, "lo": .5, "hi": .5})
        self.assertLess(panel["arms"]["kd"]["nll_own_stored"]["lo"],
                        panel["arms"]["ce"]["nll_own_stored"]["hi"])
        self.assertEqual(result["caveats"]["evaluation_context"]["status"],
                         "not established from score fields")
        self.assertEqual(len(panel["arms"]["kd"]["sources"]["rows"]["sha256"]), 64)

    def test_pairs_by_id_not_row_position(self):
        expected = self.run_audit()["panels"][0]["paired_delta"]
        self.write_arm(self.ce, list(reversed(self.rows(0, 0))))
        self.assertEqual(self.run_audit()["panels"][0]["paired_delta"], expected)

    def test_rejects_unequal_item_sets(self):
        rows = self.rows(0, 0)[:2]
        rows[1]["mismatch_id"] = rows[0]["id"]
        self.write_arm(self.ce, rows)
        with self.assertRaisesRegex(ValueError, "unequal item ID sets"):
            self.run_audit()

    def test_rejects_changed_tokens_or_mismatch_pair(self):
        for change, error in (("tokens", "token counts differ"),
                              ("pair", "question pairing differs")):
            with self.subTest(change=change):
                rows = self.rows(0, 0)
                if change == "tokens":
                    rows[0]["own"]["n"] += 1
                else:
                    rows[0]["mismatch_id"] = rows[2]["id"]
                self.write_arm(self.ce, rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.run_audit()

    def test_rejects_duplicate_ids_and_json_keys(self):
        row_file = self.kd / "score/score_panel/heldout_rows.jsonl"
        first = row_file.read_text().splitlines()[0]
        with row_file.open("a") as handle:
            handle.write(first + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            self.run_audit()
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            audit.parse_json('{"id":"a","id":"b"}')

    def test_rejects_nonfinite_values_and_stale_summary(self):
        for field in ("ans_nats", "eos_nats"):
            with self.subTest(field=field):
                rows = self.rows(0, 0)
                rows[0]["own"][field] = float("nan")
                self.write_arm(self.ce, rows)
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    self.run_audit()
        self.write_arm(self.ce, self.rows(0, 0))
        p = self.ce / "score/score_panel/summary.json"
        data = json.loads(p.read_text())
        data["heldout"]["nll_own"]["mean"] += 1
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "disagrees with rows"):
            self.run_audit()

    def test_context_and_count_coverage_require_separate_sources(self):
        files = {
            "scorer_source": "from experiments.g2b_sft_design.sft_open import SEQ\n"
                             "def build_ids(ids):\n    return ids[:SEQ]\n",
            "sft_source": "SEQ = 256\n",
            "kd_builder_source": "stats['cand'] += len(tids[j])\nstats['proj'] += len(pr)\n",
            "kd_build_log": json.dumps({"cand": 8, "proj": 3,
                                       "teacher_pos": 4, "aligned_pos": 3}) + "\n",
        }
        paths = {}
        for name, text in files.items():
            paths[name] = self.base / name
            paths[name].write_text(text, encoding="utf-8")
        result = self.run_audit(**paths)
        context = result["caveats"]
        self.assertEqual(context["evaluation_context"]["source_context_tokens"], 256)
        self.assertEqual(context["projection_coverage"]["entry_count_ratio"], 3 / 8)
        self.assertIsNone(context["projection_coverage"]["probability_mass_coverage"])
        self.assertEqual(context["projection_coverage"]["aligned_teacher_position_fraction"], 3 / 4)

    def test_rejects_empty_panels_and_too_few_bootstrap_draws(self):
        with self.assertRaises(ValueError):
            audit.audit(self.kd, self.ce, panels=[])
        with self.assertRaises(ValueError):
            audit.audit(self.kd, self.ce, panels=["panel"], reps=0)


if __name__ == "__main__":
    unittest.main()
