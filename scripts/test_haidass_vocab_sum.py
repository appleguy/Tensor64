"""HVS keeps the one-band HVP lead and drains all nine scores in order."""
import unittest

from scripts.test_haidass_vocab_pipeline import receipt as pipeline_receipt, runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
import haidass_vocab_sum_log as hvs


TARGET = "haidass-vocab-sum"


def receipt(physical=True, origin=0):
    lines, emit = packet("HVS")
    arms = "prtptrtrprpt"
    donor = pipeline_receipt(physical, origin).decode().splitlines()
    lines.append(donor[0].replace("HVP,", "HVS,"))
    emit("BOOT", build="hvs28r1", memory=8388608, schema=1, cases=12)
    emit("PLAN", arms=arms, bands=9, ready=10, rows=128, k=512, band=66048, cart_delta=38666240)
    lines.extend(line.replace("HVP,", "HVS,") for line in donor if line.startswith("HVP,CUT,"))
    for i, arm in enumerate(arms):
        for line in pipeline_receipt(physical, origin+(i-1)*10000).decode().splitlines():
            if ",id=1," not in line:
                continue
            _, tag, *pairs = line.split(",")
            fields = dict(s.split("=") for s in pairs)
            fields["id"] = i
            if tag == "CASE":
                fields.update(arm=arm, warmup=int(i < 3))
            if tag == "CHECK":
                emit("CHECK", id=i, dots=0 if arm == "t" else 4096,
                     sums=256 if arm == "t" else 0, scores=256, **hvs.GOOD)
            else:
                emit(tag, **fields)
    for arm in "prt":
        lines.append(donor[-3].replace("HVP,AUDIT_RESTORE,", f"HVS,AUDIT_RESTORE,arm={arm},"))
        emit("AUDIT", arm=arm, bands=9, dots=0 if arm == "t" else 18432,
             sums=1152 if arm == "t" else 0, scores=1152, **hvs.GOOD)
    emit("EDGE", raw=2048, sums=128, scores=128, tie=0, raw_bad=0, sum_bad=0, score_bad=0, guard_bad=0, ok=1)
    lines.append(donor[-1].replace("HVP,", "HVS,").replace("cases=8", "cases=12"))
    return ("\n".join(lines)+"\n").encode()


class Sum(unittest.TestCase):
    def test_registry_and_terminals(self):
        self.assertEqual(runner.IMAGES[TARGET], (1228800, "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("haidass_vocab_pipeline_log"), sources.index("haidass_vocab_sum_log"))
        self.assertLess(sources.index("haidass_vocab_sum_log"), sources.index("q8_capture_log"))
        for physical in (False, True):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            result = wire.result(TARGET, 0)
            self.assertEqual(result["terminal"], hvs.END if physical else hvs.FALLBACK)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HVS,FAIL,reason=boot_handoff\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)

    def test_audits_and_fold_boundaries(self):
        for physical, origin in ((True, -21261), (False, -59200)):
            r = hvs.verify(receipt(physical, origin).decode().splitlines())
            self.assertEqual(r["timing_usable"], physical)
            self.assertEqual(r["measured_ids"], list(range(3, 12)))
            for name in ("audit_restore", "audit"):
                self.assertEqual(list(r[name]), list("prt"))
            self.assertEqual(r["audit"]["t"]["sums"], 1152)
            self.assertEqual(r["edge"]["tie"], 0)
            for c in r["cases"]:
                self.assertEqual(c["check"]["sums"], 256 if c["arm"] == "t" else 0)
                self.assertEqual([b["fold"] for b in c["bands"]], [100]*9)

    def test_reject_mixed_audits_and_invalid_overlap(self):
        raw = receipt().decode()
        for src, dst in (("id=2,arm=t,warmup=1", "id=2,arm=t,warmup=0"),
                         ("dots=0,sums=256", "dots=4096,sums=0"),
                         ("dots=4096,sums=0", "dots=0,sums=256"),
                         ("f0=11250", "f0=10700"), ("f0=21250", "f0=21400"),
                         ("begin=20110", "begin=20151"), ("piece=13,band=9", "piece=13,band=8"),
                         ("AUDIT_RESTORE,arm=r", "AUDIT_RESTORE,arm=t"),
                         ("pi_irq_after=0", "pi_irq_after=1"), ("AUDIT,arm=t", "AUDIT,arm=r"),
                         ("sums=1152", "sums=1151"), ("tie=0", "tie=1"), ("sum_bad=0", "sum_bad=1"),
                         ("winner=1138", "winner=1139"), ("HVS,END", "HVP,END")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                hvs.verify(raw.replace(src, dst, 1).splitlines())


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.262
