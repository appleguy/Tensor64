"""In-memory end-to-end controls for the 213-prefix issue experiment."""
import unittest

from scripts.test_sc64_joint_log import runner
import sc64_issue_log as issue
from codesign.event_sim.sc64_pi_issue import score


def sample(fallback=False):
    mode,fast,trace=("fallback",0,0) if fallback else ("image_c",0x5b00001f,0x08000000)
    lines=[issue.PLAN,
           f"ISSUE,IMAGE,mode={mode},boot=0x03071240,tuned=0x000f0028,"
           f"fast_raw={fast},trace_raw={trace},ok=1",
           "ISSUE,VI,control=0x3202,origin=0x30400,width=320,v_start=0x2501ff,v_sync=525"]
    clock=-150
    for case in issue.plans():
        i=case["id"]
        lines.append("ISSUE,CASE,"+",".join(f"{k}={v}" for k,v in case.items()))
        if fallback and case["shape"] in (2,3):
            lines.append(f"ISSUE,SKIP,id={i},reason=boot_timing")
            continue
        for rep in range(16):
            ticks=57000+rep+dict(alu=0,table=80,direct=75,sync=9000,inline=140)[case["arm"]]
            lo=clock%2**32
            hi=(clock+ticks)%2**32
            clock+=ticks+120
            lines.append(f"ISSUE,TIME,id={i},rep={rep},lo={lo},hi={hi},count={ticks},"
                         "digest=0xf08404f9,ok=1")
        words=110592 if case["arm"]!="alu" else 0
        prof=("data=0x03071240,restored=0x03071240,fast_on=0,fast_end=0,fast_off=0"
              if fallback else "data=0x000f0028,restored=0x03071240,fast_on=0x5b060002,"
              "fast_end=0x5b060002,fast_off=0x5b00001f")
        lines.append(f"ISSUE,CHECK,id={i},words={words},bad=0,before=0,after=0,ok=1")
        lines.append(f"ISSUE,PROFILE,id={i},boot=0x03071240,{prof},ok=1")
    lines.append(issue.FALLBACK if fallback else issue.END)
    return ("\n".join(lines)+"\n").encode()


def verify(raw):
    return runner.logs.verify("pi-issue",raw)


class IssueLogTest(unittest.TestCase):
    def test_geometry_and_rollover(self):
        result=verify(sample())
        self.assertTrue(result["timing_usable"])
        self.assertEqual(len(result["cases"]),60)
        self.assertEqual(sum(x["check"]["words"] for x in result["cases"]),56*110592)
        cases=result["cases"]
        self.assertEqual(cases[0]["samples"][0]["count"],57000)
        self.assertEqual(cases[4]["arm"]["cart0"],0x10100000-20480)
        self.assertEqual(cases[5]["arm"]["cart0"],0x10100000-13312)
        self.assertEqual([cases[i]["arm"]["first"] for i in (7,9,11,13)],[4,1,4,1])
        self.assertEqual((cases[15]["arm"]["arm"],cases[15]["arm"]["dram"]),("sync",0x620000))
        self.assertEqual(cases[-1]["arm"]["pass"],3)

    def test_fallback(self):
        raw=sample(True)
        result=verify(raw)
        self.assertFalse(result["timing_usable"])
        self.assertEqual(len(result["skipped"]),16)
        self.assertEqual(len(result["cases"]),44)
        with self.assertRaises(ValueError):
            verify(raw.replace(b"reason=boot_timing",b"reason=unsupported",1))
        with self.assertRaises(ValueError):
            score(result)

    def test_matched_elapsed_uses_one_compute_budget(self):
        data=verify(sample())
        result,metrics=score(data)
        self.assertEqual(result["price"]["lookup"],dict(low=5,center=5,high=5))
        self.assertEqual(metrics["extra_issue_count"],65)
        self.assertEqual(metrics["inline_wins"],256)
        self.assertEqual(metrics["inline_saved_1024_count"],8860)
        data["cases"][8]["arm"]["cart1"]+=8
        with self.assertRaises(ValueError):
            score(data)

    def test_extreme_sample_retained(self):
        data=verify(sample())
        row=data["cases"][2]["samples"][1]
        row["count"]+=100
        row["hi"]+=100
        result,_=score(data)
        self.assertEqual(result["whole"]["lookup"]["all"]["max"],105)
        self.assertEqual(result["whole"]["lookup"]["center"],5)
        data["cases"][0]["samples"].pop()
        with self.assertRaises(ValueError):
            score(data)

    def test_fail_closed(self):
        raw=sample()
        for before,after in [(b"valid=282",b"valid=281"),(b"rep=1,",b"rep=0,"),
                             (b"digest=0xf08404f9",b"digest=0xf08404f8"),(b"before=0",b"before=1"),
                             (b"count=57000",b"count=57001"),(b"bytes0=14336",b"bytes0=14337"),
                             (b"slot=17",b"slot=18"),(b"first=4",b"first=5"),(b"after=0",b"after=1"),
                             (b"words=110592",b"words=6912"),(b"bad=0",b"bad=1"),
                             (b"restored=0x03071240",b"restored=0x000f0028")]:
            with self.subTest(before=before):
                self.assertIn(before,raw)
                with self.assertRaises(ValueError):
                    verify(raw.replace(before,after,1))
        for malformed in (raw+raw,raw[:-1],raw.replace(b"ISSUE,TIME",b"MISSING",1)):
            with self.assertRaises(ValueError):
                verify(malformed)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
