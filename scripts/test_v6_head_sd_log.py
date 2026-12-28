"""CPU-only V6HD tests, extending the signed strip's synthetic PI receipts."""
import json
import unittest

from scripts.test_v6_head_signed_stream import receipt as signed_receipt
import v6_head_sd_log as log


def receipt(physical=True):
    signed = signed_receipt(physical).decode().replace("V6HS,", "V6HD,").splitlines()
    arms = "csscsccs" if physical else "cc"
    lines = [signed[0], f"V6HD,BOOT,build=v6hsd28,memory=8388608,schema=1,cases={len(arms)}",
             f"V6HD,PLAN,impl=p,arms={arms},rows=104,bands=16,bytes=1048320,jobs=8,sectors=111,sd_bytes=454656",
             signed[3]]
    if physical:
        lines.append("V6HD,EXTENT,file_sector=4896,lba=6888736,sectors=2048,cart=0x02000000,ok=1")
    for i, arm in enumerate(arms):
        p, c, *bands, check = signed[4+6*i:10+6*i]
        c = c.replace("arm=b", "arm="+arm).replace("impl=d", "impl=p")
        fields = dict(x.split("=") for x in c.split(",")[2:])
        start, total = int(fields["start"]), int(fields["total"])
        jobs = 8 if arm=="s" else 0
        partial = i==1 and physical
        polls = 2 if partial else int(physical)
        last = 0x80000000+(jobs<<16)+jobs if physical else 0
        first = 0x80038008 if partial else last
        def tick(x):
            return (start+x) % 2**32 if physical else 0
        obs = total+1800
        final = obs+(2500 if partial else 0)
        sd = (f"V6HD,SD,id={i},jobs={jobs},stage_lo={tick(-3000)},stage_hi={tick(-2800)},"
              f"post_lo={tick(-170)},post_hi={tick(-100)},first_lo={tick(obs)},"
              f"first_hi={tick(obs+50)},first={first:#010x},head_lo={tick(final)},"
              f"head_hi={tick(final+50)},head={last:#010x},polls={polls},sd_bad=0,sd_guard=0,ok=1")
        lines.extend([p.replace("window=8500", "window=5300"),c,*bands,sd,check])
    transport = next(i for i,line in enumerate(signed) if "scope=transport" in line)
    lines.extend(signed[transport:transport+32])
    lines.append(f"V6HD,END,mode={'image_c' if physical else 'fallback'},cases={len(arms)},errors=0,restored=1")
    return lines


class HeadSD(unittest.TestCase):
    def test_full_and_late_observations(self):
        r = log.verify(receipt())
        self.assertTrue(r["timing_usable"])
        self.assertEqual(r["terminal"],log.END)
        self.assertEqual(len(r["transport"]),16)
        self.assertEqual("".join(c["arm"] for c in r["cases"]),"csscsccs")
        self.assertLess(r["cases"][0]["end"],r["cases"][0]["start"])
        for i,c in enumerate(r["cases"]):
            self.assertEqual([s["b"] for s in c["samples"]],[0,1,15])
            s = c["sd"]
            self.assertEqual(s["final_head"],8 if c["arm"]=="s" else 0)
            self.assertEqual(s["first_complete"],i!=1)
            self.assertEqual(s["first_head"],3 if i==1 else s["final_head"])
            self.assertEqual(s["end_to_observed"],4350 if i==1 else 1850)
            self.assertEqual((s["stage"],s["post"],s["post_to_start"],s["end_to_first"]),(200,70,100,1800))
            self.assertEqual(s["post_to_observed"],s["post"]+s["post_to_start"]+c["total"]+s["end_to_observed"])
        json.dumps(r,allow_nan=False)

    def test_fallback(self):
        r = log.verify(receipt(False))
        self.assertFalse(r["timing_usable"])
        self.assertIsNone(r["extent"])
        self.assertEqual(r["terminal"],log.FALLBACK)
        self.assertEqual([c["sd"]["polls"] for c in r["cases"]],[0,0])
        self.assertNotIn("end_to_observed",r["cases"][0]["sd"])

    def test_reject_corruption(self):
        for physical, mutations in (
            (False, (("jobs=0","jobs=8"),("head_hi=0","head_hi=1"),("polls=0","polls=1"),
                     ("arms=cc","arms=cs"),("cases=2","cases=8"))),
            (True, (("lba=6888736","lba=6888737"),("cart=0x02000000","cart=0x02140000"),
                    ("sd_bytes=454656","sd_bytes=454655"),("jobs=8,stage","jobs=7,stage"),
                    ("arms=csscsccs","arms=cssccscs"),("id=1,arm=s","id=1,arm=c"),
                    ("impl=p,rows","impl=d,rows"),("window=5300","window=4150"),
                    ("window=5300","window=9000"),("total=4110","total=4111"),
                    ("logit_bits=0x4297b2f6","logit_bits=0x4297b2f7"),
                    ("first=0x80038008","first=0x80098008"),("first=0x80038008","first=0x80030007"),
                    ("first=0x80038008","first=0xc0038008"),("head=0x80080008","head=0x80070008"),
                    ("head=0x80080008","head=0x80088008"),("head=0x80000000","head=0x80010000"),
                    ("polls=2","polls=1"),("polls=2","polls=3"),("polls=1","polls=0"),
                    ("sd_guard=0","sd_guard=1"),("sd_bad=0","sd_bad=1"),
                    ("scope=transport","scope=case"),("alias_changed=7","alias_changed=0"),
                    ("join_status=1","join_status=4"),("V6HD,BAND","V6HS,BAND"),
                    ("v6hsd28","v6hss28"),("restored=1\n","restored=0\n")))):
            raw = "\n".join(receipt(physical))+"\n"
            for old,new in mutations:
                self.assertIn(old,raw)
                with self.subTest(old=old,new=new), self.assertRaises(ValueError):
                    log.verify(raw.replace(old,new,1).splitlines())

    def test_reject_reordered_observation(self):
        rows = receipt()
        i = next(j for j,s in enumerate(rows) if s.startswith("V6HD,SD,"))
        parts = dict(p.split("=") for p in rows[i].split(",")[2:])
        for key,value in (("first_lo",0),("head_lo",int(parts["first_lo"])+1),
                          ("stage_hi",parts["stage_lo"]),("post_hi",parts["post_lo"])):
            bad = rows[:]
            bad[i] = rows[i].replace(f"{key}={parts[key]}", f"{key}={value}")
            with self.subTest(key=key), self.assertRaises(ValueError):
                log.verify(bad)
        for bad in (rows[:i]+rows[i+1:],rows[:-1],rows+rows,[*rows[:-1],log.FALLBACK]):
            with self.assertRaises(ValueError):
                log.verify(bad)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.179
