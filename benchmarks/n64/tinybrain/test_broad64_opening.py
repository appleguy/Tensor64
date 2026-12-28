"""Invented case data only."""
import unittest

from broad64_opening import OPENING, PANEL, RUBRICS, STEPS, opening, prepare
from broad64_review import alternatives, apply_round


def panel():
    keys = [f"b{i:02}" for i in range(1, 65)]
    models = {s: dict(cases={k: dict(text="Ready.", reason="lf", generated=3,
                                    grades={"data": "F", "engram": "P"})
                             for k in keys}) for s in STEPS}
    return dict(panel=PANEL, rubrics=RUBRICS, context=128,
                models=models, requests=dict.fromkeys(keys))


class OpeningTest(unittest.TestCase):
    def test_boundary(self):
        for raw, want in [
            ('“Ready?!” Yes.', '“Ready?!”'), ("(In 2.5 hours.) Then rest.", "(In 2.5 hours.)"),
            ("Fragment only", "Fragment only"), ("Well... and then", "Well..."),
            ("One. Two. Three.", "One."), ("", "")
        ]:
            self.assertEqual(opening(raw), want)

    def test_reuse_by_id_text_and_cap(self):
        p = panel()
        cases = p["models"][STEPS[-1]]["cases"]
        for k in ("b01", "b02", "b03"):
            cases[k].update(text="Ready. More.", generated=45, grades={"data": "E", "engram": "U"})
        cases["b02"]["reason"] = "cap"
        cases["b03"]["text"] = "Here. More."
        rows, arms, decisions = prepare(p)
        self.assertEqual(cases["b01"]["text"], "Ready. More.")
        self.assertEqual(arms[OPENING]["b02"]["generated"], 45)
        self.assertEqual(list(alternatives(rows, arms, decisions["data"])),
                         [("b02", [("b02", True, "Ready.")]), ("b03", [("b03", False, "Here.")])])
        with self.assertRaisesRegex(ValueError, "stopped"):
            apply_round(rows, arms, decisions["data"], {"b02": "F", "b03": "P"})

    def test_conflicting_grades(self):
        p = panel()
        p["models"][STEPS[1]]["cases"]["b01"]["grades"]["data"] = "P"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare(p)


if __name__ == "__main__":
    unittest.main()
