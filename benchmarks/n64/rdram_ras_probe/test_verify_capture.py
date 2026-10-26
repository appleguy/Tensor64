#!/usr/bin/env python3
"""Synthetic-log tests for verify_capture.py: a Python model of main.c's emission order, pass bits from
per-field thresholds (a value passes when >= its threshold; a combo passes when every field does)."""
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_capture as v  # noqa: E402

BUILD_ID = "deadbeef-0123"
BOOT = 0x040A1C10
ASSET = 0x10101234
SRC = ASSET + ((0x10000 - (ASSET & 0xFFFF)) & 0xFFFF)
REF = zlib.crc32(v.payload(v.PI_ASSET_BYTES)[SRC - ASSET:SRC - ASSET + v.PI_BYTES])


class Rom:
    def __init__(self, thresholds, combo_extra=None, pak=False):
        self.pak = pak
        self.lines, self.crc, self.n = [], 0, 0
        self.th = thresholds            # chip -> [pre, sense, irest, erest] lowest passing value per field
        self.combo_extra = combo_extra or {}  # chip -> back-off steps the combo needs beyond the per-field values

    def emit(self, s):
        self.lines.append(s)
        self.crc = zlib.crc32((s + "\n").encode(), self.crc)
        self.n += 1

    def cand(self, chip, tag, f, full, extra_ok=True):
        ok = all(x >= t for x, t in zip(f, self.th[chip])) and extra_ok
        ras = v.ras_make(f)
        self.lines.append(f"T64RAS,TRY,chip={chip},tag={tag},ras={ras:08x}")
        mm = 0 if ok else 17
        t_miss = 700000 - 3000 * sum(b - x for b, x in zip(v.ras_split(BOOT), f))
        self.emit(f"T64RAS,{tag},chip={chip},fields={'/'.join(map(str, f))},ras={ras:08x},rb={ras:08x},"
                  f"full={int(full)},mm={mm},mm_cached=0,dwell_mm=0,pi_bad=0,first=00000000:00000000:00000000,"
                  f"ri_err=0:{0 if ok else 2},pass={int(ok)},t_hit=200000,t_miss={t_miss},t_fill_miss=9000,t_fill_seq=60000,t_sp64k=40000")
        return ok

    def restore(self, chip):
        self.emit(f"T64RAS,RESTORE,chip={chip},ras={BOOT:08x},rb_ok=1,mm=0,mm_cached=0,pi_bad=0,pass=1")

    def dut(self, chip):
        boot = v.ras_split(BOOT)
        rb = ":".join(["040a1c10"] * 4)
        self.emit(f"T64RAS,ISO,chip={chip},wrote=1,others_unchanged=1,rb={rb},mm=131068,ri_err=0:2,restored=1")
        self.restore(chip)
        self.cand(chip, "BASE", boot, True)
        for name in () if self.pak else v.SWEEP:
            f = list(boot)
            f[v.FIELDS.index(name)] += 1
            self.cand(chip, f"SLOW_{name}", f, False, extra_ok=name == "imp_restore")
            self.restore(chip)
        last = list(boot)
        for name in v.SWEEP:
            fi = v.FIELDS.index(name)
            for val in range(boot[fi] - 1, 0 if self.pak else -1, -1):
                f = list(boot)
                f[fi] = val
                if not self.cand(chip, f"STEP_{name}", f, False):
                    self.restore(chip)
                    break
                last[fi] = val
        agg, ok, need = list(last), False, self.combo_extra.get(chip, 0)
        for tr in range(v.MAX_COMBO_TRIES):
            if agg == boot:
                break
            if self.cand(chip, "COMBO_AGG", agg, True, extra_ok=tr >= need):
                ok = True
                break
            self.restore(chip)
            agg = [a + 1 if a < b else a for a, b in zip(agg, boot)]
        if ok:
            mar = [a + 1 if a < b else a for a, b in zip(agg, boot)]
            if not self.cand(chip, "COMBO_MARGIN", mar, True):
                self.restore(chip)
        self.restore(chip)
        self.cand(chip, "BASE_END", boot, False)
        self.emit(f"T64RAS,DUT_DONE,chip={chip},agg_found={int(ok)},agg={'/'.join(map(str, agg))}")

    def run(self, build_id=BUILD_ID, ref=REF):
        self.lines.append("T64RAS,START,rom=t64_rdram_ras_probe_v1,usb_log=1")
        self.emit(f"T64RAS,META,schema=t64_rdram_ras_v3,pak={int(self.pak)},build_id={build_id},count_hz=46875000,memory_size=8388608,"
                  "mi_version=02020102,ri_select=00000014,ri_refresh=00063634,ri_latency=0000000f,vi_control=00000000,"
                  "dwell_ms=3000,reps=3/7")
        self.emit("T64RAS,ADDR,heap_end=0003c000,heap_top=00080000,stack=001fff00,text_end=00010000,"
                  "data_end=00012000,bss_end=00020000,ovh_buf=00021000,canary=00022000")
        for c in v.CHIPS:
            self.emit(f"T64RAS,REG,chip={c},ras={BOOT:08x},manuf=00000500,delay=2b3b1a0b,min=00000000,"
                      f"boot_ras={BOOT:08x},repaired=0")
        self.emit(f"T64RAS,PI,asset={ASSET:08x},src={SRC:08x},ref_crc32={ref:08x},ovh_pair_ticks=12000")
        for c in (4,) if self.pak else v.DUTS:
            self.dut(c)
        for c in v.CHIPS:
            self.emit(f"T64RAS,FINAL,chip={c},ras={BOOT:08x},boot={BOOT:08x},match=1")
        self.lines.append(f"T64RAS,DONE,status=passed,lines={self.n},crc32={self.crc:08x}")
        self.lines.append("T64RAS,AUX_IDLE,ready=1,waiting_for_host_reboot=1")
        return [f"2026-10-21T21:00:00.000+00:00 {s}" for s in self.lines]


TH = {2: [0, 5, 8, 3], 4: [1, 6, 9, 4]}  # boot fields are 1/7/10/4


class VerifyTest(unittest.TestCase):
    def test_ras_encoding_matches_boot_readback(self):
        self.assertEqual(v.ras_split(BOOT), [1, 7, 10, 4])
        self.assertEqual(v.ras_make([1, 7, 10, 4]), BOOT)

    def test_pass_and_summary(self):
        out = v.verify(Rom(TH).run(), BUILD_ID)
        c2, c4 = out["chips"]["2"], out["chips"]["4"]
        self.assertEqual(c2["device"], "onboard")
        self.assertEqual(c4["device"], "expansion_pak")
        self.assertEqual({k: e["last_pass"] for k, e in c2["per_field"].items()},
                         {"precharge": 0, "sense": 5, "imp_restore": 8, "exp_restore": 3})
        self.assertEqual(c2["per_field"]["sense"]["first_fail"], 4)
        self.assertIsNone(c2["per_field"]["precharge"]["first_fail"])  # reached 0 without failing
        self.assertEqual(c2["agg_fields"], {"precharge": 0, "sense": 5, "imp_restore": 8, "exp_restore": 3})
        self.assertEqual(c4["per_field"]["precharge"]["steps_gained"], 0)
        self.assertEqual(c2["timing"]["passing"][-1]["tag"], "BASE_END")
        agg = next(r for r in c2["timing"]["passing"] if r["tag"] == "COMBO_AGG")
        self.assertLess(agg["delta_vs_base"]["miss_ns_per_load"], 0)
        self.assertEqual(c2["iso"]["mm"], 131068)
        self.assertEqual({k: e["pass"] for k, e in c2["slow"].items()},
                         {"sense": False, "imp_restore": True, "exp_restore": False, "precharge": False})

    def test_pak_mode(self):
        out = v.verify(Rom({4: [0, 0, 0, 0]}, pak=True).run(), BUILD_ID)
        self.assertTrue(out["pak_mode"])
        self.assertEqual(list(out["chips"]), ["4"])
        c4 = out["chips"]["4"]
        self.assertEqual(c4["slow"], {})
        self.assertEqual({k: e["last_pass"] for k, e in c4["per_field"].items()},
                         {"precharge": 1, "sense": 1, "imp_restore": 1, "exp_restore": 1})
        self.assertEqual(c4["iso"]["readback"]["chip6"], "040a1c10")
        # flipping META pak on a full log fails (CRC first; the sequence would differ too)
        self.bad([s.replace("pak=0", "pak=1") for s in Rom(TH).run()], "")

    def test_combo_backoff(self):
        out = v.verify(Rom(TH, combo_extra={2: 1, 4: 1}).run(), BUILD_ID)
        tries = out["chips"]["2"]["combo_tries"]
        self.assertEqual([t["pass"] for t in tries], [False, True])
        self.assertEqual(out["chips"]["2"]["agg_fields"], {"precharge": 1, "sense": 6, "imp_restore": 9, "exp_restore": 4})
        # chip 4 is one step from boot on every moved field: one failed try backs off to boot, so no combo
        self.assertEqual([t["pass"] for t in out["chips"]["4"]["combo_tries"]], [False])
        self.assertFalse(out["chips"]["4"]["agg_found"])

    def test_nothing_passes(self):
        out = v.verify(Rom({2: [1, 7, 10, 4], 4: [1, 7, 10, 4]}).run(), BUILD_ID)
        self.assertFalse(out["chips"]["2"]["agg_found"])
        self.assertEqual(out["chips"]["2"]["combo_tries"], [])

    def bad(self, lines, msg, build_id=BUILD_ID):
        with self.assertRaises(v.VerifyError) as cm:
            v.verify(lines, build_id)
        self.assertIn(msg, str(cm.exception))

    def test_rejects(self):
        good = Rom(TH).run()
        self.bad(good, "build_id", build_id="other")
        self.bad([s for s in good if ",STEP_sense,chip=2,fields=1/6/" not in s], "DONE lines")
        self.bad([s.replace("crc32=", "crc32=f") if ",DONE," in s else s for s in good], "crc32")
        self.bad(good[:-2] + ["X T64RAS,ERROR,restore_failed"] + good[-2:], "ERROR")
        self.bad(good[:40], "exactly one DONE")
        self.bad(Rom(TH).run(ref=REF ^ 1), "PI reference")
        for old, repl, msg in (("stack=001fff00", "stack=007ffe00", "ADDR.stack"),
                               ("text_end=00010000", "text_end=00090000", "ADDR.text_end")):
            r = Rom(TH)
            r.emit = lambda s, f=r.emit, o=old, n=repl: f(s.replace(o, n))
            self.bad(r.run(), msg)

    def test_rejects_resequenced_but_crc_consistent(self):
        # A ROM that skipped the RESTORE after a failure would still have a self-consistent CRC.
        r = Rom(TH)
        orig = r.restore
        state = {"n": 0}

        def skip_first(chip):
            state["n"] += 1
            if state["n"] != 1:
                orig(chip)
        r.restore = skip_first
        self.bad(r.run(), "expected RESTORE")

    def test_rejects_isolation_and_final(self):
        fixed = Rom(TH)
        fixed.emit = lambda s, f=fixed.emit: f(s.replace("others_unchanged=1", "others_unchanged=0"))
        self.bad(fixed.run(), "isolation")
        fin = Rom(TH)
        fin.emit = lambda s, f=fin.emit: f(s.replace("match=1", "match=0") if ",FINAL,chip=4" in s else s)
        self.bad(fin.run(), "not restored")


if __name__ == "__main__":
    unittest.main()
