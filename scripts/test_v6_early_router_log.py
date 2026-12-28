"""Offline V6E and V6L cold router checks."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet


TARGET = "v6-early-router"
LAYOUT = "v6-router-layout"


def receipt(layout=False):
    lines, emit = packet("V6L" if layout else "V6E")
    arms = "arebsppsbera"*2 if layout else "soosossopppp"
    emit("BOOT", build="v6layout28" if layout else "v6early28", memory=8388608, schema=1, cases=2*len(arms))
    if layout:
        emit("PLAN", arms=arms, rows=24, cols=768, weight_bytes=76800, early_k=8, post_k=4)
    else:
        emit("PLAN", arms=arms, rows=24, cols=768, be_bytes=76800, early_k=8, post_k=4)
    emit("CAL", min=2, max=3)
    for f, (name, rank) in enumerate((("regular", "16/17/11/10/6/7/15/18"), ("ties", "0/1/2/3/4/5/6/7"))):
        for j, arm in enumerate(arms):
            i = f*len(arms)+j
            t = i*400000-51
            early = arm in ("are" if layout else "so")
            prob, k = (0, 8) if early else (1100, 4)
            emit("CASE", id=i, fixture=name, arm=arm, k=k, cold=1, norm=100, scores=285100,
                 select=721, prob=prob, wall=285921+prob)
            emit("STAMP", id=i, start=t % 2**32, norm_end=t+100, scores_end=t+285200,
                 select_end=t+285921, end=t+285921+prob)
            emit("CHECK", id=i, rank="/".join(rank.split("/")[:k]), norm_bad=0, score_bad=0, rank_bad=0, prob_bad=0, ok=1)
    emit("END", cases=2*len(arms), errors=0)
    return ("\n".join(lines)+"\n").encode()


class EarlyRouter(unittest.TestCase):
    def test_six_arm_layout_and_phase_identity(self):
        self.assertEqual(runner.IMAGES[LAYOUT], (
            262144, "2c4c051a33559d165829048aec0888bc4952ddb602e63c32b18220aa4d2d5c41"))
        raw = receipt(layout=True)
        result = runner.logs.verify(LAYOUT, raw)
        self.assertFalse(result["timing_usable"])
        self.assertEqual(result["plan"]["weight_bytes"], 76800)
        self.assertEqual(len(result["cases"]), 48)
        self.assertEqual(result["cases"][4]["check"]["rank"], "16/17/11/10")
        self.assertEqual(result["cases"][26]["check"]["rank"], "0/1/2/3/4/5/6/7")
        for c in result["cases"]:
            self.assertEqual(bool(c["prob"]), c["arm"] in "bsp")
            self.assertEqual(c["fixture"], "regular" if c["id"] < 24 else "ties")
            self.assertEqual(c["k"], 4 if c["prob"] else 8)
        wire = runner.Wire(None, None, LAYOUT)
        wire.text.extend(raw)
        self.assertEqual(wire.result(LAYOUT, 0), result)
        for name in (TARGET, "v6-prefill-pair"):
            with self.assertRaises(ValueError):
                runner.logs.verify(name, raw)

    def test_reject_cross_arm_or_wrong_router(self):
        raw = receipt(layout=True)
        for old,new in (("V6L,PLAN", "V6M,PLAN"), ("V6L,STAMP", "V6E,STAMP"), ("v6layout28","v6early28"),
                        ("weight_bytes","be_bytes"), ("arebsppsbera","aerbsppsbera"), ("arm=s,k=4","arm=s,k=8"),
                        ("arm=e,k=8","arm=e,k=4"), ("prob=1100","prob=0"), ("24,fixture=ties","24,fixture=regular"),
                        ("rank=16/17","rank=17/16"), ("rank=0/1","rank=1/0"), ("end=285870","end=285871")):
            with self.subTest(old=old):
                self.assertIn(old.encode(),raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(LAYOUT,raw.replace(old.encode(),new.encode(),1))
        for line in (b"V6L,FAIL,reason=oracle\n", b"V6L,END,cases=48,errors=1\n"):
            wire = runner.Wire(None, None, LAYOUT)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(LAYOUT, 0)

    def test_pinned_cold_replay(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            262144, "c15553c338a6ba05a25e5dfea3b63b63798d2a587a17418dc48f7a5b1b1dec2f"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_early_router_log"), modules.index("q8_capture_log"))
        result = runner.logs.verify(TARGET, receipt())
        self.assertFalse(result["timing_usable"])
        cases = result["cases"]
        self.assertEqual(len(cases), 24)
        self.assertEqual(cases[0]["stamp"]["norm_end"], 49)
        self.assertEqual(cases[8]["check"]["rank"], "16/17/11/10")
        self.assertEqual(cases[-1]["check"]["rank"], "0/1/2/3")
        self.assertTrue(all(c["cold"] and bool(c["prob"]) == (c["arm"]=="p") for c in cases))
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(receipt().replace(b"\n", b"\r\n\0").rstrip(b"\0"))
        self.assertEqual(wire.result(TARGET, 0), result)

    def test_reject_changed_profile_timestamps_and_oracles(self):
        raw = receipt()
        for old, new in (("v6early28", "v6early29"), ("cases=24", "cases=22"),
                         ("soosossopppp", "oossossopppp"), ("be_bytes=76800", "be_bytes=73728"),
                         ("min=2", "min=4"), ("cold=1", "cold=0"), ("CASE,id=0", "CASE,id=1"),
                         ("arm=o", "arm=s"), ("arm=p,k=4", "arm=p,k=8"), ("fixture=ties", "fixture=regular"),
                         ("norm=100", "norm=99"), ("scores=285100", "scores=285099"),
                         ("select=721", "select=720"), ("prob=0", "prob=1"), ("prob=1100", "prob=0"),
                         ("wall=285921", "wall=285922"), ("STAMP,id=2", "STAMP,id=3"),
                         ("start=4294967245", "start=4294967296"), ("norm_end=49", "norm_end=48"),
                         ("scores_end=285149", "scores_end=0"), ("select_end=285870", "select_end=285869"),
                         (",end=285870", ",end=285871"), ("CHECK,id=0", "CHECK,id=1"),
                         ("16/17", "17/16"), ("0/1/2", "1/0/2"), ("16/17/11/10,norm", "16/17/11/10/6,norm"),
                         ("norm_bad=0", "norm_bad=1"), ("score_bad=0", "score_bad=1"),
                         ("rank_bad=0", "rank_bad=1"), ("prob_bad=0", "prob_bad=1"), ("ok=1", "ok=0")):
            with self.subTest(old=old):
                self.assertIn(old.encode(), raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, raw.replace(old.encode(), new.encode(), 1))

    def test_failure_terminates_before_next_frame(self):
        for line in (b"V6E,FAIL,reason=arithmetic\n", b"V6E,END,cases=24,errors=1\n"):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(line)
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(TARGET, 0)
        for raw in (receipt()+receipt(), receipt().replace(b"V6E,CAL,", b"V6A,CAL,"), receipt()[:-1]):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.66 and .70
