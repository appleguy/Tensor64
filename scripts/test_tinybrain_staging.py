"""Synthetic T64STG receipts. No SD or console I/O."""
import unittest

from scripts import tinybrain_staging_log as stage


def receipt(physical=True):
    rows = [
        f"T64STG,BOOT,build={stage.BUILD},schema=1,boot=0x03071240,cart=0x12000000,span=131072"
    ]
    if physical:
        rows.append("T64STG,EXTENT,file_sector=4896,lba=6888736,sectors=2048,ok=1")
    rows.extend(("T64STG,PLAN,arms=dssdsdds,pairs=4,cases=24",
                 "T64STG,CAL,native_chunks=100,payload_bytes=1585152"))
    if not physical:
        return rows + ["T64STG,FALLBACK,n=3,bad=0,guard=0,ok=1",
                       "T64STG,END,mode=fallback,cases=0,errors=0,unmount=0,release=2,denied=0,restored=1"]
    for block, n in enumerate((204, 158, 25)):
        for j, arm in enumerate("dssdsdds"):
            i, rep = block * 8 + j, j // 2
            # Case 1 rolls over between pi and join. The signed effect flips between pairs.
            start = (i * 1000 - 1550) % 2**32
            total = 700 if arm == "s" else (500 if rep % 2 else 735)
            end = (start + total) % 2**32
            rows.append(f"T64STG,CASE,id={i},arm={arm},n={n},off={rep*256},rep={rep},start={start},end={end}")
            if arm == "s":
                stamps = ",".join(f"{name}={(start+t) % 2**32}" for name, t in (
                    ("meta", 5), ("set", 25), ("issued", 45), ("done", 452),
                    ("cache", 500), ("pi", 533), ("join", 677)))
                rows.append(f"T64STG,STAGE,id={i},{stamps},sr=0x00000073,tag={i+1}")
            rows.append(f"T64STG,CHECK,id={i},bad=0,ram=0,cart=0,tail=0,pair=0,pi=1,ok=1")
    return rows + ["T64STG,END,mode=native,cases=24,errors=0,unmount=0,release=0,denied=0,restored=1"]


def fast_receipt(physical=True):
    """A mirrored test only. Model one wrap inside FAST restoration."""
    rows = ["T64STF,BOOT,build=89b91831,schema=2,boot=0x03071240,cart=0x12000000,span=131072"]
    if physical:
        rows.extend(("T64STF,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,fast=0x5b001234,ok=1",
                     "T64STF,EXTENT,file_sector=4896,lba=6888736,sectors=2048,ok=1"))
    else:
        rows.append("T64STF,IMAGE,mode=fallback,boot=0x03071240,tuned=0x000f0028,fast=0x00000000,ok=1")
    rows.extend(("T64STF,PLAN,arms=dsffsd,pairs=2,cases=90",
                 "T64STF,CAL,native_chunks=162,payload_bytes=3674112"))
    if not physical:
        return rows + ["T64STF,FALLBACK,n=15,bad=0,guard=0,ok=1",
                       "T64STF,END,mode=fallback,cases=0,errors=0,unmount=0,release=2,denied=0,restored=1"]
    for shape, n in enumerate((1, 2, 5, 8, 13, 14, 20, 25, 38, 143, 157, 158, 203, 204, 205)):
        for j, arm in enumerate("dsffsd"):
            i, rep = shape * 6 + j, j // 3
            start = (i * 1000 - 2550) % 2**32
            total = {"d": (820, 610), "s": (720, 625), "f": (680, 690)}[arm][rep]
            end = (start + total) % 2**32
            rows.append(f"T64STF,CASE,id={i},arm={arm},n={n},off={rep*256},rep={rep},start={start},end={end}")
            if arm != "d":
                times = (5, 25, 45, 300, 345, 440, 546) if arm == "f" else (5, 25, 45, 300, 345, 375, 600)
                stamps = ",".join(f"{key}={(start+t) % 2**32}" for key, t in zip(
                    ("meta", "set", "issued", "done", "cache", "pi", "join"), times))
                rows.append(f"T64STF,STAGE,id={i},{stamps},sr=0x00000073,tag={i+1}")
            if arm == "f":
                rows.append(f"T64STF,FAST,id={i},ready={(start+413) % 2**32},restore={(start+618) % 2**32},"
                            "data=0x000f0028,restored=0x03071240,on=0x5b060011,end=0x5b060022,off=0x5b000033,ok=1")
            rows.append(f"T64STF,CHECK,id={i},bad=0,ram=0,cart=0,tail=0,pair=0,pi=1,ok=1")
    return rows + ["T64STF,END,mode=native,cases=90,errors=0,unmount=0,release=0,denied=0,restored=1"]


class StagingTests(unittest.TestCase):
    def test_native(self):
        r = stage.verify(iter(receipt()))
        self.assertTrue(r["timing_usable"])
        self.assertEqual((r["mode"], r["terminal"]), ("native", stage.END))
        self.assertIsNone(r["fallback"])
        self.assertEqual(len(r["cases"]), 24)
        self.assertEqual([pair["saved"] for pair in r["pairs"]], [35, -200] * 6)
        self.assertEqual([pair["staged_id"] for pair in r["pairs"][:4]], [1, 2, 4, 7])
        self.assertEqual((r["cases"][-1]["lba"], r["cases"][-1]["file_sector"]), (6889504, 5664))
        self.assertEqual(sum(c["bytes"] for c in r["cases"]), 1585152)
        self.assertIsNone(r["cases"][0]["stage"])
        self.assertIsNone(r["cases"][0]["intervals"])
        self.assertEqual(r["cases"][1]["stage"]["join"], 127)
        self.assertEqual(r["cases"][1]["intervals"], dict(
            tag_setup=5, sector_set=20, sd_issue=20, sd_wait=407,
            publish_cache=48, pi_issue=33, pi_wait=144, tag_release=23))
        for c in r["cases"]:
            if c["arm"] == "s":
                self.assertEqual(c["total"], sum(c["intervals"].values()))

    def test_ares(self):
        r = stage.verify(receipt(False))
        self.assertEqual((r["mode"], r["terminal"]), ("fallback", stage.FALLBACK))
        self.assertFalse(r["timing_usable"])
        self.assertIsNone(r["extent"])
        self.assertEqual((r["cases"], r["pairs"]), ([], []))
        self.assertEqual(r["fallback"]["n"], 3)

    def _reject_edits(self, rows, edits, decoder=stage.verify):
        transcript = "\n".join(rows)
        for old, new in edits:
            with self.subTest(old=old, new=new):
                self.assertIn(old, transcript)
                with self.assertRaises(ValueError):
                    decoder(transcript.replace(old, new, 1).splitlines())

    def test_fast_triplets(self):
        r = stage.verify_fast(iter(fast_receipt()))
        self.assertTrue(r["timing_usable"])
        self.assertEqual((r["mode"], r["terminal"]), ("native", stage.FAST_END))
        self.assertEqual(len(r["cases"]), 90)
        self.assertEqual(len(r["triplets"]), 30)
        self.assertEqual(sum(c["bytes"] for c in r["cases"]), 3674112)
        self.assertEqual([t["saved"] for t in r["triplets"]], [100, -15] * 15)
        self.assertEqual([t["saved_fast"] for t in r["triplets"]], [140, -80] * 15)
        self.assertEqual([t["staged_minus_fast"] for t in r["triplets"]], [40, -65] * 15)
        self.assertEqual(r["triplets"][-1]["fast_id"], 87)
        self.assertEqual(r["cases"][2]["fast"]["restore"], 68)
        self.assertEqual(r["cases"][2]["intervals"], dict(
            tag_setup=5, sector_set=20, sd_issue=20, sd_wait=255, publish_cache=45,
            fast_arm=68, pi_issue=27, pi_wait=106, fast_restore=72, tag_release=62))
        for c in r["cases"]:
            self.assertEqual(c["fast"] is not None, c["arm"] == "f")
            if c["arm"] != "d":
                self.assertEqual(c["total"], sum(c["intervals"].values()))
                self.assertEqual("fast_restore" in c["intervals"], c["arm"] == "f")

    def test_fast_failures(self):
        self._reject_edits(fast_receipt(), [
            ("89b91831", "06007f1a"), ("schema=2", "schema=1"),
            ("mode=image_c", "mode=unsupported"), ("mode=image_c", "mode=fallback"),
            ("image_c,boot=0x03071240", "image_c,boot=0x03071241"),
            ("tuned=0x000f0028", "tuned=0x000e0028"), ("fast=0x5b001234", "fast=0x5b061234"),
            ("0x5b001234,ok=1", "0x5b001234,ok=0"),
            ("lba=6888736", "lba=6888737"), ("T64STF,EXTENT", "T64STG,EXTENT"),
            ("dsffsd", "dsfdsf"), ("162,payload", "163,payload"), ("3674112", "3674113"),
            (",n=205,", ",n=204,"), ("off=256", "off=512"), ("arm=f", "arm=s"),
            ("sr=0x00000073", "sr=0x40000073"), ("tag=3", "tag=2"),
            ("FAST,id=2,", "FAST,id=3,"), ("FAST,id=2,", "CHECK,id=2,"),
            ("ready=4294967159", "ready=4294967091"), ("ready=4294967159", "ready=4294967187"),
            ("restore=68,", "restore=4294967292,"), ("restore=68,", "restore=131,"),
            ("data=0x000f0028", "data=0x03071240"), ("restored=0x03071240", "restored=0x000f0028"),
            ("on=0x5b060011", "on=0x5b000011"), ("end=0x5b060022", "end=0x5b000022"),
            ("off=0x5b000033", "off=0x5b060033"), ("0x5b000033,ok=1", "0x5b000033,ok=0"),
            ("CHECK,id=2,bad=0", "CHECK,id=2,bad=1"), ("pair=0", "pair=1"),
            ("END,mode=native", "END,mode=fallback"), ("release=0", "release=2"),
            ("unmount=0", "unmount=1"), ("denied=0", "denied=1"), ("restored=1", "restored=0"),
        ], stage.verify_fast)

    def test_fast_ares_and_mixed(self):
        f, r = fast_receipt(False), fast_receipt()
        ares = stage.verify_fast(f)
        self.assertEqual((ares["terminal"], ares["fallback"]["n"]), (stage.FAST_FALLBACK, 15))
        self.assertFalse(ares["timing_usable"])
        self.assertEqual((ares["cases"], ares["triplets"]), ([], []))
        self._reject_edits(f, [
            ("n=15", "n=3"), ("guard=0", "guard=1"), ("release=2", "release=0"),
            ("fast=0x00000000", "fast=0x00000001"), ("fallback", "image_c"),
        ], stage.verify_fast)
        missing = next(i for i, row in enumerate(r) if row.startswith("T64STF,FAST,"))
        for bad in (r[:missing] + r[missing+1:], r[:missing] + r[missing-1:],
                    r[:5] + [r[missing]] + r[5:], r[:-1] + f[-1:],
                    r[:-1] + ["T64STF,ERROR,stage=profile", stage.FAST_END],
                    r + r[-1:], r[:-1], receipt(), receipt(False)):
            with self.assertRaises(ValueError):
                stage.verify_fast(bad)
        for bad in (r, f):
            with self.assertRaises(ValueError):
                stage.verify(bad)

    def test_pin_order_and_scope(self):
        self._reject_edits(receipt(), [
            (stage.BUILD, "invalid"), ("schema=1", "schema=2"), ("03071240", "0307124f"),
            ("0x12000000", "0x1200000"), ("131072", "130048"),
            ("file_sector=4896", "file_sector=4895"), ("6888736", "6888737"),
            ("sectors=2048", "sectors=2047"), ("ok=1", "ok=0"),
            ("dssdsdds", "dssdsdsd"), ("pairs=4", "pairs=3"), ("cases=24", "cases=23"),
            ("100,payload", "101,payload"), ("1585152", "1585151"),
            ("id=0,arm=d", "id=0,arm=s"), ("id=1,arm=s", "id=2,arm=s"),
            ("n=158", "n=157"), ("off=256", "off=257"), ("rep=2", "rep=1"),
            ("start=", "start=+"), ("start=", "start=0"), ("end=150", "end=4294967296"),
            ("end=150", "end=500"), ("start=450", "start=150"),
            ("n=204", "n=204,n=204"), ("T64STG,CASE", "OTHER,CASE"),
        ])

    def test_stage(self):
        self._reject_edits(receipt(), [
            ("STAGE,id=1,", "STAGE,id=2,"), ("tag=2", "tag=3"),
            ("sr=0x00000073", "sr=0x40000073"), ("sr=0x00000073", "sr=0x80000073"),
            ("sr=0x00000073", "sr=115"), ("join=127", "join=150"),
            ("join=127", "join=151"), ("join=127", "join=4294967270"),
            ("issued=4294966791", "issued=4294966771"),
            ("issued=4294966791", "issued=4294966770"),
            ("end=150", "end=4294966746"),
        ])

    def test_failed_handback_or_bad_checks(self):
        self._reject_edits(receipt(), [
            ("CHECK,id=0", "CHECK,id=1"), ("pi=1,ok=1", "pi=0,ok=1"),
            ("pi=1,ok=1", "pi=1,ok=0"), ("restored=1", "restored=0"),
            ("mode=native", "mode=fallback"),
            *[(key + "=0", key + "=1") for key in
              ("bad", "ram", "cart", "tail", "pair", "errors", "unmount", "release", "denied")],
        ])
        self._reject_edits(receipt(False), [
            ("n=3", "n=0"), ("bad=0", "bad=1"), ("guard=0", "guard=1"),
            ("ok=1", "ok=0"), ("release=2", "release=0"),
        ])

    def test_missing_duplicate_injected_or_mixed(self):
        r, f = receipt(), receipt(False)
        for bad in ([], r[:-1], r + [stage.END], r[:-1] + [stage.FALLBACK],
                    f[:-1] + [stage.END], f[:1] + r[1:2] + f[1:],
                    r[:-1] + ["T64STG,ERROR,stage=case", stage.END],
                    r[:5] + [r[7]] + r[5:]):
            with self.assertRaises(ValueError):
                stage.verify(bad)
        for rows in (r, f):
            for i in range(len(rows)):
                with self.subTest(n=len(rows), i=i):
                    with self.assertRaises(ValueError):
                        stage.verify(rows[:i] + rows[i+1:])
                    with self.assertRaises(ValueError):
                        stage.verify(rows[:i+1] + rows[i:])


if __name__ == "__main__":
    unittest.main()
