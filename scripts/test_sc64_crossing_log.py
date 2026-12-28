"""In-memory controls for the ROM-backed PI seam benchmark."""
import unittest

from scripts.test_sc64_joint_log import runner
import sc64_crossing_log as cross


def fixture(fallback=False, wrong=False, immediate=False):
    mode, fast, trace = ("fallback",0,0) if fallback else ("image_c",0x5b00001f,0x08000000)
    rows = [cross.PLAN, f"CROSS,IMAGE,mode={mode},boot=0x03071240,tuned=0x000f0028,"
            f"fast_raw={fast},trace_raw={trace},ok=1",
            "CROSS,VI,control=0x3202,origin=0x18000,width=320,v_start=0x2501ff,v_sync=525"]
    for i in range(108):
        run, index = divmod(i,27)
        shape = index//3 if run < 2 else 8-index//3
        arm = {"p":"plain","c":"cross","s":"split"}[("pcs","spc","cps","scp")[run][i%3]]
        n, left = cross.SHAPES[shape]
        seam = (0x10100000,0x10200000,0x10200000,0x10100000)[run]
        cart = seam-left-65536*(arm=="plain")
        sizes = [left,n-left] if arm=="split" else [n]
        rows.append(f"CROSS,CASE,id={i},pass={run},shape={shape},arm={arm},cart={cart},"
                    f"dram=6291456,bytes={n},left={left},seam={seam},fragments={len(sizes)}")
        if arm=="cross" and fallback:
            rows.append(f"CROSS,SKIP,id={i},reason=boot_timing")
            continue
        start = -125
        for j, size in enumerate(sizes):
            def t(x):
                return (start+x) & 0xffffffff
            flag, busy, last = (8,0,0) if immediate else (1,t(20),t(size-1))
            rows.append(f"CROSS,PI,id={i},part={j},cart={cart+j*left},dram={6291456+j*left},"
                        f"bytes={size},launch_lo={t(0)},len_lo={t(7)},launch_hi={t(13)},"
                        f"poll_lo={t(20)},status={flag},seen_busy={int(not immediate)},"
                        f"first_busy_lo={busy},last_busy_lo={last},status_hi={t(size+10)},"
                        f"final=8,idle=1,join_hi={t(size+27)}")
            start += size+85
        bad = int(wrong and i==1)
        data = ("data=0x03071240,restored=0x03071240,fast_on=0,fast_end=0,fast_off=0" if fallback
                else "data=0x000f0028,restored=0x03071240,fast_on=0x5b060002,"
                     "fast_end=0x5b060002,fast_off=0x5b00001f")
        rows.extend((f"CROSS,CHECK,id={i},words={n//4},bad={bad},before=0,after=0,ok={1-bad}",
                     f"CROSS,PROFILE,id={i},boot=0x03071240,{data},ok=1"))
    rows.append(cross.FALLBACK if fallback else cross.END[:-1]+str(int(wrong)))
    return ("\n".join(rows)+"\n").encode()


def verify(raw):
    return runner.logs.verify("pi-crossing",raw)


class Crossing(unittest.TestCase):
    def test_compare(self):
        from codesign.event_sim.sc64_pi_crossing import compare
        result, metrics = compare(verify(fixture()))
        self.assertEqual(len(result["rows"]),36)
        self.assertEqual(metrics["checked_words"],760320)
        self.assertEqual(metrics["crossing_extra_count"],0)
        self.assertEqual(metrics["split_extra_elapsed_count"],85)
        self.assertEqual(metrics["split_slower"],36)
        self.assertEqual(result["pooled"]["cross_minus_plain"]["median_interval"],[-19,19])
        for case in (fixture(wrong=True), fixture(fallback=True), fixture(immediate=True)):
            with self.assertRaises(ValueError):
                compare(verify(case))

    def test_wrapped_receipt(self):
        result = verify(fixture())
        self.assertTrue(result["crossing_verified"])
        self.assertEqual(len(result["cases"]),108)
        self.assertEqual(sum(len(c["parts"]) for c in result["cases"]),144)
        first, second = result["cases"][2]["parts"]
        self.assertEqual(first["service"],[20465,20484])
        self.assertEqual(second["cart"],0x10100000)
        self.assertEqual(second["launch_lo"]-first["join_hi"],58)
        self.assertEqual(verify(fixture(immediate=True))["cases"][1]["parts"][0]["service"][0],0)

    def test_negative_and_fallback(self):
        failed = verify(fixture(wrong=True))
        self.assertFalse(failed["timing_usable"])
        self.assertEqual(failed["failed_crossings"],[1])
        self.assertTrue(failed["terminal"].endswith("errors=1"))
        fallback = verify(fixture(fallback=True))
        self.assertFalse(fallback["timing_usable"])
        self.assertEqual(len(fallback["cases"]),72)
        self.assertEqual(len(fallback["skipped"]),36)
        with self.assertRaises(ValueError):
            verify(fixture(wrong=True).replace(b"errors=1",b"errors=0"))

    def test_reject(self):
        raw = fixture()
        for a,b in ((b"left=20480",b"left=4096"), (b"arm=cross",b"arm=split"),
                    (b"part=1",b"part=0"), (b"dram=6311936",b"dram=6311944"),
                    (b"cart=269484032",b"cart=269484040"), (b"bytes=7168",b"bytes=7160"),
                    (b"seen_busy=1",b"seen_busy=0"), (b"last_busy_lo=27522",b"last_busy_lo=27800"),
                    (b"launch_lo=20440",b"launch_lo=20240"),
                    (b"final=8",b"final=9"), (b"idle=1",b"idle=0"), (b"before=0",b"before=9"),
                    (b"bad=0",b"bad=1"), (b"fast_off=0x5b00001f",b"fast_off=0x5b06001f"),
                    (b"errors=0",b"errors=1"), (b"width=320",b"width=640")):
            with self.subTest(key=a):
                self.assertIn(a,raw)
                with self.assertRaises(ValueError):
                    verify(raw.replace(a,b,1))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22
