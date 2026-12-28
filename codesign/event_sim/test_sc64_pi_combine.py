"""Controls for PI completion censoring, pairing and admission accounting."""
from unittest import TestCase

from . import sc64_pi_combine as study


def scenario(previous):
    split, aligned, cal, layers = [], [], [], []
    for i in range(12):
        if i:
            cal.append(dict(layer=i, eligible=508, positions=508, terminal_min=44275,
                            terminal_max=44275, combine_min=22500, combine_max=22500))
        full = dict(bytes=27648, terminal_or_combine_min=26377)
        aligned.append(dict(pieces=[full]))
        pieces = [full]
        which = 1
        if i in (1, 5, 9):
            which = previous
            pieces = [dict(bytes=4096), dict(bytes=23552, terminal_or_combine_min=22528,
                                             issue=74, join=38)]
        split.append(dict(pieces=pieces, fees=[0,680,792],
                          placement=[{}, dict(body_end=16091), dict(body_end=4000)]))
        layers.append(dict(selected=[508*int(n==which) for n in range(3)],
                           sd_retry_positions=0, min_sd_slack=50000))
    control = dict(mean_count=336+(2-previous)*3*11979, ordinary_count=180000, layers=layers)
    return dict(calendar_summary={"none":{"d":cal}}, results={"d":{"c":{
        "band/base":dict(layers=split, policies=dict(none=control)),
        "band/later4k":dict(layers=aligned, policies=dict(none=dict(mean_count=0)))}}})


class TestCombine(TestCase):
    def test_once_per_split(self):
        new = study.admit(scenario(1),"d","c",40032,1325)
        cached = study.admit(scenario(2),"d","c",40032,1325)
        self.assertEqual(new["admission_correction"], -35937)
        self.assertEqual(cached["admission_correction"], 0)
        for result in (new,cached):
            self.assertEqual(result["split_body"],336)
            self.assertEqual(result["split_mix_contention"],3975)
            self.assertEqual(result["twelve_mix_correction"],210384)
            self.assertAlmostEqual(result["aligned_vs_split_saving_ms"],.091968)
            self.assertEqual(result["aligned_terminal_min_slack"],17898)

    def test_fallback_is_not_a_hit(self):
        with self.assertRaisesRegex(ValueError,"complete pair"):
            study.admit(scenario(1),"d","c",22500,0)
        bad = scenario(1)
        bad["calendar_summary"]["none"]["d"][4]["eligible"] -= 1
        with self.assertRaisesRegex(ValueError,"nonuniform"):
            study.admit(bad,"d","c",40032,0)

    def test_pairing_and_censored_service(self):
        from scripts.test_sc64_combine_log import fixture, runner
        decoded = runner.logs.verify("pi-combine",fixture())
        score, metrics = study.paired(decoded)
        self.assertEqual(metrics["outputs"],30720)
        self.assertEqual(metrics["pi_requests"],56)
        self.assertEqual(score["rows"][10]["first_busy"],False)
        self.assertIsNone(score["rows"][10]["service_MB_s"][1])
        self.assertEqual(score["rows"][16]["layout"],"shift")
        self.assertEqual(score["layouts"]["shift"]["23552"]["paired_gain"]["n"],4)
        decoded["cases"][10]["pi"]["service"][0] = 1
        with self.assertRaisesRegex(ValueError,"lower service"):
            study.paired(decoded)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
