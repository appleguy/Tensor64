"""Exercise the overlapping worker brackets through the capture decoder."""
from unittest import TestCase

from scripts.test_v6_qkv_concurrent import receipt, TARGET, runner
from scripts.test_v6_qkv_variants import receipt as variant_receipt
from .v6_stream_price import PINS, score


def capture(origin=0):
    return dict(target=TARGET,state=TARGET,status="complete",evidence="physical-capture",
                readback_verified=True,sram_before="a",sram_after="a",
                result=runner.logs.verify(TARGET,receipt(origin=origin)),rom_zhash=PINS[TARGET])


class Price(TestCase):
    def test_two_concurrent_diagnostics(self):
        for tag,target,candidate in (("V6QW","v6-qkv-wide","w"), ("V6QR","v6-qkv-reduce","r")):
            with self.subTest(target=target):
                checked=runner.logs.verify(target,variant_receipt(tag, origin=2**32-456000))
                case=dict(capture(), target=target, state=target, result=checked,
                          rom_zhash=PINS[target])
                self.assertEqual(runner.IMAGES[target][1],PINS[target])
                s=score(case)
                self.assertNotIn("saved_after_upload",s["metrics"])
                self.assertEqual(s["metrics"]["saved_total"],0)
                for arm in ("c",candidate):
                    q=s["diagnostic"][arm]["qkv"]
                    self.assertEqual(sum(q["parts"].values()),q["total"])
                    self.assertEqual(s["metrics"][arm+"_same_slot"],13)
                    self.assertEqual(s["metrics"][arm+"_async_work"],160)
                    self.assertEqual(q["parts"]["qk_work"],sum(b["work"] for b in q["qk"])-160)
                for d in checked["cases"][8:]:
                    last=d["async_rows"].pop()
                    with self.assertRaisesRegex(ValueError,"raw returns"):
                        score(case)
                    d["async_rows"].append(last)

    def test_wrap_and_overlap(self):
        self.assertEqual(runner.IMAGES[TARGET][1],PINS[TARGET])
        for origin in (0,2**32-456000):
            s=score(capture(origin))
            m=s["metrics"]
            self.assertEqual((m["async_work"],m["async_wait"],m["same_slot"]),(160,160,13))
            self.assertEqual(m["saved_total"],0)
            self.assertEqual(m["saved_after_upload"],-260)
            for arm in "rc":
                q=s["diagnostic"][arm]["qkv"]
                self.assertEqual(sum(q["parts"].values()),q["total"])
                self.assertEqual(q["parts"]["qk_work"],
                    sum(b["work"] for b in q["qk"])-(160 if arm=="c" else 0))
                self.assertEqual(q["lines"],0)

    def test_worker_rejections(self):
        for field in ("reduce_end","head_groups","work","band","seg","id"):
            case=capture()
            case["result"]["cases"][9]["async_rows"][1][field]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):
                score(case)
        case=capture()
        case["result"]["cases"][9]["pi"][3]["src"]+=16
        with self.assertRaisesRegex(ValueError,"PI orders"):
            score(case)
        case=capture()
        case["result"]["cases"][9]["v"][0]["work"]=1
        with self.assertRaisesRegex(ValueError,"overlapped more"):
            score(case)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.261
