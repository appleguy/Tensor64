import unittest
from sd_probe_receipt import END, NO_CART, validate


def sample(failures=None):
    failures = failures or {}
    rows = ["TBZP,READY,aux=54425a50", "TBZP,START,aux=54425a50",
            "TBZP,MEDIA,build=tbzp29,lba=15668224,sectors=2048,hz=46875000,flags=15,c1=0,init=4,after=0"]
    jobs = 16

    def row(kind, p, runs=1, fault=None):
        nonlocal jobs
        fast = kind == "PHASE"
        start = 0x5d015353+(p<<20) if fast else 0x5353
        echo = 0x80400000 if fast else 0x80000000
        posted = done = 16*runs
        off = 0x00100010
        last = echo | off
        lba = diff = bad = timeout = 0
        if fault:
            posted, done, lba = 4, 3, 15668608
            if fault == "timeout":
                last, off, timeout = 0xef030004, 0x60030004, 1
            elif fault == "bad":
                last, off, bad = 0xdf030004, 0x50030004, 1
            else:
                last, off, diff, done = 0x80440004, 0x00040004, 2, 4
        if not runs:
            start = echo = last = off = 0
        jobs += done
        rows.append(f"TBZP,{kind},p={p},start={start:08x},echo={echo:08x},last={last:08x},off={off:08x},"
                    f"posted={posted},compared={done},lba={lba},bad={bad},timeout={timeout},diff={diff},"
                    f"sd={done*100},pi={done*50}")
    row("CONTROL",0)
    for p in range(8):
        row("PHASE",p,fault=failures.get(p))
    row("RECOVERY",0,len(failures))
    passed = 255-sum(1<<p for p in failures)
    rows.append(f"TBZP,STATE,passed={passed},calls={jobs},stages={jobs},arms={jobs},restores={jobs},"
                f"sd={jobs*100},pi={jobs*50},boot=03071240,guards=1,aux=1,error=0")
    return "\n".join(rows+[END])


class TestReceipt(unittest.TestCase):
    def test_sweep(self):
        self.assertEqual(validate(sample())["passed"],255)
        r = validate(sample({0:"bad",3:"timeout",6:"diff"}))
        self.assertEqual((r["passed"],r["recoveries"]),(182,3))
        self.assertEqual(r["reference"],dict(sd=1600,pi=800))
        self.assertEqual(validate(sample(dict.fromkeys(range(8),"bad")))["passed"],0)
        self.assertFalse(validate(NO_CART,physical=False)["physical"])

    def test_corrupt(self):
        raw = sample({3:"timeout"})
        for bad in (NO_CART, END, raw.replace("START","READY"),raw.replace("after=0","after=4"),
                    raw.replace("5d315353","5d115353"),raw.replace("80400000","80000000"),
                    raw.replace("ef030004","ef030005"),raw.replace("60030004","e0030004"),
                    raw.replace("posted=16","posted=15"),raw.replace("passed=247","passed=255"),
                    raw.replace("timeout=1","timeout=0"), raw.replace("arms=163","arms=162"),
                    raw.replace("RECOVERY","CONTROL"), raw.replace("guards=1","guards=0")):
            self.assertNotEqual(raw,bad)
            with self.assertRaises(ValueError):
                validate(bad)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
