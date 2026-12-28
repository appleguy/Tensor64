"""Synthesize all ten arms, including a wrap at the first PI boundary."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q8_capture as runner
import sc64_joint_log as joint


def synthetic():
    rows = ["JOINT,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,"
            "fast_raw=0x5b000000,trace_raw=0x08000000,ok=1",joint.PLAN]
    for i, (s,c) in enumerate(((4896,0x02000000),(7344,0x02140000))):
        rows.append(f"JOINT,EXTENT,id={i},file_sector={s},lba={100000+s},cart={c},sectors=2048")
    for number,name in enumerate(joint.ORDER):
        stamp = lambda t: (t-1300+700*number) & joint.MASK
        jobs,chunk = joint.KIND[name.split("_")[0]]
        parts = joint.TOTAL//chunk if chunk else 0
        rows.extend([f"JOINT,ARM,case={name},pass={number},jobs={jobs},chunk={chunk},"
                     f"fragments={parts},cart=0x10080000,dram=0x100000",
                     f"JOINT,PREFILL,case={name},lba=105408,bad=0,guard=0,ok=1",
                     f"JOINT,STAGE,case={name},lo={stamp(-800)},hi={stamp(-500)}"])
        t = 360
        for j in range(parts):
            q = t + chunk*15//16
            rows.append(f"JOINT,PI,case={name},id={j},launch_lo={stamp(t)},len_lo={stamp(t+36)},"
                        f"launch_hi={stamp(t+42)},poll_lo={stamp(t+62)},status=1,"
                        f"busy_lo={stamp(q-6)},idle_hi={stamp(q+3)},final=8,join_hi={stamp(q+14)}")
            t = q+250
        rows.append(f"JOINT,CHECK,case={name},pi_bytes={parts*chunk},pi_bad=0,pi_guard=0,"
                    "sd_bytes=2097152,sd_bad=0,sd_guard=0,ok=1")
        first = max(t,4000410 if not chunk else 0)
        visits = [(0,first,jobs)]
        if jobs:
            visits = [(0,first,14),(180,4512000,16)]
        last,hi = visits[-1][:2]
        end = hi+80
        rows.append(f"MIX,CASE,pass={number},case={name},start={stamp(0)},post_lo={stamp(0)},"
                    f"post_hi={stamp(290)},guest_done={stamp(hi)},head_lo={stamp(hi-20)},"
                    f"head_hi={stamp(hi)},end={stamp(end)},total={end},fast=0x5b060012,ok=1")
        events = [(-300,4,0x6201)]
        for i in range(jobs):
            events.extend((i*272000+x,5,v) for x,v in
                          [(450,2),(465,3),(271800,2),(271815,0)])
        events.append((end+120,4,0x6202))
        prior = 0
        triples = []
        for a,k,v in events:
            ns = round((a+450)/15)
            while ns-prior>4095:
                triples.append("0:4095:0")
                prior += 4095
            triples.append(f"{k}:{ns-prior}:{v}")
            prior = ns
        rows.extend([f"MIX,TRACE,case={name},vi_in=10,vi_out=60,stable=1,clear=1,"
                     f"reg={0x8800+len(triples)*2},fast_sampled=1,fast_ok=1,dumped=1",
                     f"MIX,POLLS,case={name},total={last+1},retained={len(visits)},head={jobs}"])
        for j,t,head in visits:
            rows.append(f"MIX,POLL,case={name},index={j},lo={stamp(t-20)},hi={stamp(t)},"
                        f"status={0x80000000+(head<<16)+jobs},head={head}")
        rows += [f"MARK,{name},tag=0x6201,lo={stamp(-325)},hi={stamp(-275)}",
                 f"MARK,{name},tag=0x6202,lo={stamp(end+95)},hi={stamp(end+145)}",
                 f"TRC,{name},events={len(triples)},lost=0,full=0,control=0x0b"]
        rows.extend("TE "+" ".join(triples[j:j+10]) for j in range(0,len(triples),10))
        rows.append(f"JOINT,PROFILE,pass={number},boot=0x03071240,data=0x000f0028,"
                    "restored=0x03071240,fast_on=0x5b060000,fast_end=0x5b060001,"
                    "fast_off=0x5b000000,ok=1")
    return ("\n".join(rows+[joint.END,""])).encode()


class JointLog(unittest.TestCase):
    def test_receipt(self):
        result = runner.logs.verify("joint",synthetic())
        self.assertTrue(result["trace_usable"])
        self.assertTrue(result["timing_usable"])
        self.assertEqual(sum(len(c["pi"]) for c in result["cases"]),1280)
        for c in result["cases"]:
            if c["pi"]:
                self.assertEqual(c["pi"][-1]["cart"]+c["chunk"],0x10480000)
                self.assertEqual(c["pi"][0]["start"],[396,403])
            if c["jobs"]:
                self.assertEqual(len(c["trace"]["jobs"]),16)

    def test_invalid(self):
        raw = synthetic()
        for old,new in [(b"id=1,launch_lo=",b"id=0,launch_lo="),
                        (b"pi_guard=0",b"pi_guard=1"),(b"final=8",b"final=9"),
                        (b"sd_bad=0",b"sd_bad=1"),(b"lba=107344",b"lba=107343"),
                        (b"post_hi=",b"bad="),(b"dram=0x100000",b"dram=0x110000"),
                        (b"chunk=16384",b"chunk=32768"),(b"fast_off=0x5b00",b"fast_off=0x5b06"),
                        (b"status=1,busy_lo=",b"status=5,busy_lo=")]:
            self.assertIn(old,raw)
            with self.subTest(old=old),self.assertRaises(ValueError):
                runner.logs.verify("joint",raw.replace(old,new,1))


if __name__=="__main__":
    unittest.main()
