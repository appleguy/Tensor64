#!/usr/bin/env python3
"""Host tests for hang_recovery_probe/verify_capture.py (synthetic logs)."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/n64/hang_recovery_probe"))
import verify_capture as vc  # noqa: E402

K = "spin_irq"


def L(text, t=0.0, seg=1):
    return {"t": t, "segment": seg, "text": text}


def rec(outcome, lines, echo_ok=True, ident=True):
    times = {"t_upload_done": 1.0, "t_enter": 5.0, "t_send": 7.0,
             "t_echo": 7.1 if echo_ok else None, "t_next_line": 10.0,
             "t_identify": 10.5 if ident else None}
    return {"kind": K, "outcome": outcome, "echo_ok": echo_ok,
            "echo_source": "reboot_ack_return", "identify_ok": ident,
            "times": times, "lines": lines, "next_line": None}


def summ(*recs):
    return {"schema": "t64_hang_recovery_v1", "kinds": list(recs)}


PRE = [L(f"T64HANG,ARMED,kind={K},build=x,warm=0,stale_marker=0"),
       L(f"T64HANG,ENTER,kind={K},count=1")]
REB = L(f"T64HANG,REBOOTED,kind={K},build=x,warm=1,marker=1", seg=2)
EXP = L(f"T64HANG,EXPIRED,kind={K},elapsed_ms=12000", seg=2)


class T(unittest.TestCase):
    def ev(self, lines):
        return vc.parse_events(l["text"] for l in lines)

    def test_pass(self):
        self.assertEqual(vc.classify(self.ev([REB]), True), "recovered")
        self.assertEqual(vc.verify_summary(summ(rec("recovered", PRE + [REB]))), [])

    def test_late(self):
        self.assertEqual(vc.classify(self.ev([EXP, REB]), True), "recovered_late")
        self.assertEqual(vc.verify_summary(summ(rec("recovered_late", PRE + [EXP, REB]))), [])

    def test_late_echo_without_expired_line(self):
        # spin_irq_off: EXPIRED can be printed while the USB reader is detached during the send
        self.assertEqual(vc.classify(self.ev([REB]), True, 6.2), "recovered_late")
        self.assertEqual(vc.classify(self.ev([REB]), True, 0.05), "recovered")

    def test_summary_late_by_echo_only(self):
        r = rec("recovered_late", PRE + [REB])
        r["echo_latency_s"] = 5.9
        self.assertEqual(vc.verify_summary(summ(r)), [])
        r2 = rec("recovered", PRE + [REB])
        r2["echo_latency_s"] = 5.9
        self.assertTrue(vc.verify_summary(summ(r2)))

    def test_self_reboot_after_expiry_is_not_recovered(self):
        idle = {"t": 1.0, "text": "T64HANG,IDLE,kind=spin_irq,after=expired"}
        self.assertEqual(vc.classify(self.ev([EXP, idle]), False), "not_recovered")

    def test_not_recovered(self):
        self.assertEqual(vc.classify(self.ev([EXP]), False), "not_recovered")
        s = summ(rec("not_recovered", PRE + [EXP], echo_ok=False, ident=False))
        self.assertEqual(vc.verify_summary(s), [])

    def test_missing_enter(self):
        r = rec("recovered", [PRE[0], REB])
        errs = vc.verify_summary(summ(r))
        self.assertTrue(any("no ENTER" in e for e in errs), errs)

    def test_order_and_labels(self):
        errs = vc.verify_summary(summ(rec("recovered", [PRE[1], PRE[0], REB])))
        self.assertTrue(any("ENTER before ARMED" in e for e in errs), errs)
        errs = vc.verify_summary(summ(rec("recovered", PRE + [EXP, REB])))
        self.assertTrue(any("classify as recovered_late" in e for e in errs), errs)

    def test_missing_time_and_schema(self):
        r = rec("recovered", PRE + [REB])
        del r["times"]["t_send"]
        self.assertTrue(any("t_send" in e for e in vc.verify_summary(summ(r))))
        bad = summ(rec("recovered", PRE + [REB]))
        bad["schema"] = "x"
        self.assertTrue(vc.verify_summary(bad))

    def test_log_cross_check(self):
        s = summ(rec("recovered", PRE + [REB]))
        errs = vc.verify_summary(s, "nothing here")
        self.assertTrue(any("not in usb.log" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
