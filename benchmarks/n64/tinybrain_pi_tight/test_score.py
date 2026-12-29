"""Synthetic Count and displacement checks for the ordinary PI comparison."""
import unittest

if __package__:
    from .check_receipt import geometry, validate, END
    from .score import compare, HZ, overlap
else:
    from check_receipt import geometry, validate, END
    from score import compare, HZ, overlap


def receipt():
    rows = ["V6PT,IMAGE,mode=boot,boot=0x03071240,aux=1,ok=1",
            "V6PT,BOOT,build=v6pt28,schema=1,memory=8388608,shapes=16,cases=32"]
    for i in range(32):
        j = min(i, 31-i)
        src, dst, n, _ = geometry()[j]
        rows.extend([
            f"V6PT,PROFILE,id={i},mode=boot,boot=0x03071240,data=0x03071240,"
            "restored=0x03071240,window=290,ok=1",
            f"V6PT,CASE,id={i},index={j},src={src:#x},dst={dst:#x},bytes={n},"
            "polls=8,initial=1,final=8,bad=0,guards=0",
            f"V6PT,TIME,id={i},begin=4294967286,posted=0,first=1,last=80,"
            f"idle={90 if i < 16 else 100},joined=105"])
    return rows + [END]


def timeline():
    jobs = []
    for src, dst, size, freq in geometry():
        for _ in range(freq):
            t = len(jobs)*300
            jobs.append(dict(id=len(jobs), rail=0, cart=src, dram=dst, sectors=size//512,
                             ticks=dict(sd_lo=t, sd_result=t+10, pi_lo=t+20, pi_hi=t+22,
                                        pi_idle=t+90, pi_join=t+92),
                             use=dict(lo=t+100, hi=t+120)))
    return dict(schema="tick-native-decode-resource-timeline-v1", hz=HZ,
                decision=dict(lo=0, hi=300000, step=1, live=24, input=31928, output=21661),
                raw_log_replayed=True, capture_status="complete", idle_recovery="test",
                requests=jobs, core_phases=[dict(kind=1, lo=0, hi=300000)])


class TestScore(unittest.TestCase):
    def test_bracket_wrap_and_negative_residual(self):
        d = compare(timeline(), validate(receipt()))
        self.assertEqual(d["totals"]["size"], 66338816)
        self.assertEqual(d["totals"]["lower"], 80*850)
        self.assertEqual(d["totals"]["residual_low"], -40*850)
        self.assertEqual(d["totals"]["residual_high"], -10*850)
        self.assertEqual(d["totals"]["below"], 850)

    def test_histogram_and_displacement(self):
        d = timeline()
        d["requests"][0]["dram"] -= 512
        with self.assertRaises(ValueError):
            compare(d)

    def test_partial_matching_and_weight(self):
        tr = timeline()
        r = dict(cart=0x12020200, dram=0x2bba00, sectors=158,
                 offset_counts=dict(pi_lo=20, pi_idle=85))
        ref = dict(schema="tick-native-resource-timeline-v1", hz=HZ,
                   raw_log_replayed=True, idle_recovery="test",
                   prefill_layer=dict(serial=dict(requests=[r]), overlap=dict(requests=[r])))
        m = compare(tr, prefill=ref)["metrics"]
        self.assertEqual(m["matched_requests"], 125)
        self.assertEqual(m["solo_signed_excess_s"], 125*5/HZ)
        ref["prefill_layer"]["overlap"]["requests"] = []
        with self.assertRaises(ValueError):
            compare(tr, prefill=ref)

    def test_reject_bad_evidence(self):
        rows = "\n".join(receipt())
        for old, new in [("aux=1", "aux=0"), ("initial=1", "initial=4"), ("last=80", "last=0"),
                         ("final=8", "final=9"), ("guards=0", "guards=1"), (END, END+"\n"+END)]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(rows.replace(old, new, 1))

    def test_overlap_union(self):
        self.assertEqual(overlap(4, 20, [(0, 7), (5, 9), (15, 25)]), 10)


if __name__ == "__main__":
    unittest.main()
