#!/usr/bin/env python3
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_cases  # noqa: E402
import verify_capture as v  # noqa: E402

BUILD_ID = "abc123456-0123456789ab"
ASSET_BASE = 0x10100234
SRC = ASSET_BASE + ((0x10000 - (ASSET_BASE & 0xFFFF)) & 0xFFFF)


def make_log(drop=None, build_id=BUILD_ID, corrupt_crc=False, pi_ok=1, ref_crc=None):
    cases = gen_cases.build()
    host_crc = zlib.crc32(v.payload(v.PI_ASSET_BYTES)[SRC - ASSET_BASE:SRC - ASSET_BASE + v.PI_BYTES])
    ref = host_crc if ref_crc is None else ref_crc
    lines = ["T64RDGEO,START,rom=t64_rdram_geometry_probe_v2,usb_log=1",
             f"T64RDGEO,META,schema=t64_rdram_geometry_v2,build_id={build_id},rom_id=x,seed=0x{gen_cases.SEED:08x},"
             f"count_hz=46875000,memory_size=8388608,expanded=1,reps=7,cases={len(cases)},vi_control=3,vi_origin=100,"
             "vi_width=320,vi_v_current=4/5,mi_version=2",
             f"T64RDGEO,ADDR,name=heap_end,phys=1000",
             f"T64RDGEO,ADDR,name=pi_src_rom,phys={SRC:08x},bytes=262144,asset_base={ASSET_BASE:08x},ref_crc32={ref:08x}"]
    names = [c["name"] for c in cases[:len(cases) - 11]]
    for i in range(0, len(names), 6):
        lines.append(f"T64RDGEO,ORDER,start={i},names={':'.join(names[i:i + 6])}")
    body = ["T64RDGEO,VIBLANK,before=3", "T64RDGEO,VIBLANK,after=0,v_current=4/4"]
    body.append("T64RDGEO,ROWREG,disc,chip=0,type_raw=b4190000,id_raw=00000000,id=0")
    body.append("T64RDGEO,ROWREG,map,slices=4,expected=4,ids=0/2/4/4")
    for touch in (2, 2, 3, 3):
        for row in (5, 300):
            chip = 4 if touch == 2 else 6
            body.append(f"T64RDGEO,ROWREG,alias,touch_slice={touch},read_chip={chip},row={row},x=00500000,row_raw=0,row_sw=0")
    for i, c in enumerate(cases):
        if c["name"] == drop:
            continue
        base = 100 + 3 * i
        t = ":".join(str(base + j) for j in range(7))
        extra = ""
        if c["kind"] == "CONTEND":
            extra = (",pi_t=" + ":".join(str(900 + j) for j in range(7)) + ",pi_busy_at_sp_end=" + ":".join(["1"] * 7)
                     + ",pi_crc_ok=" + ":".join([str(pi_ok)] * 7))
        body.append(f"T64RDGEO,CASE,name={c['name']},n={c['n']},reps=7,t={t}{extra}")
    crc = 0
    for b in body:
        crc = zlib.crc32((b + "\n").encode(), crc)
    if corrupt_crc:
        crc ^= 1
    lines += body
    lines.append(f"T64RDGEO,PI,checked=49,failed=0,ref_crc32={ref:08x},dom1_restored=1,dom1_after=1/1/1/1")
    lines.append(f"T64RDGEO,DONE,status=passed,cases={len(cases) - (1 if drop else 0)},crc32={crc:08x}")
    lines.append("T64RDGEO,AUX_IDLE,ready=1,waiting_for_host_reboot=1")
    return ["2026-10-20T08:00:00Z " + l for l in lines]


RECEIPT = {"build_id": BUILD_ID}
CASE_LIST = {"seed": gen_cases.SEED, "reps": 7, "cases": gen_cases.build(),
             "shuffled_count": len(gen_cases.build()) - 11}


def fixture_case_list(fixture: Path) -> dict:
    lines = fixture.read_text(encoding="utf-8").splitlines()
    order = []
    seed = None
    for line in lines:
        if "T64RDGEO,META," in line:
            for part in line.split(","):
                if part.startswith("seed="):
                    seed = int(part.partition("=")[2], 0)
        pos = line.find("T64RDGEO,ORDER,")
        if pos < 0:
            continue
        for part in line[pos:].split(","):
            if part.startswith("names="):
                order.extend(part.removeprefix("names=").split(":"))
    by_name = {c["name"]: c for c in CASE_LIST["cases"]}
    ordered = [by_name[name] for name in order]
    ordered.extend(c for c in CASE_LIST["cases"] if c.get("phase") == "viblank")
    return {"seed": seed, "reps": 7, "cases": ordered, "shuffled_count": len(order)}


class VerifyTest(unittest.TestCase):
    def test_ok(self):
        fixture = Path(__file__).resolve().parent / "fixtures" / "synthetic_bp2_v2_log.txt"
        fixture_cases = fixture_case_list(fixture)
        s = v.verify(fixture.read_text().splitlines(), RECEIPT, fixture_cases)
        self.assertEqual(s["case_count"], len(fixture_cases["cases"]))
        c = s["cases"]["unc_seq_w0"]
        self.assertIn("overhead_subtracted_ticks_per_access_median", c)
        self.assertGreater(c["MBps"]["median"], 0)
        self.assertIn("pi_MBps", s["cases"]["contend_sp1_pi1"])
        self.assertNotIn("sp_ticks", s["cases"]["contend_spx_pi1"])
        self.assertEqual(s["slice_map"]["ids"], "0/2/4/4")
        self.assertEqual(len(s["alias_lines"]), 8)
        self.assertEqual(s["vi"]["viblank"][0]["before"], "3")
        self.assertEqual(s["cases"]["unc_seq_w0_viblank"]["phase"], "viblank")

    def test_b_p3_offsets_bracket_one_and_two_kib(self):
        cases = CASE_LIST["cases"]
        names = {c["name"] for c in cases}
        for d in range(4):
            for offset in (1008, 1040, 2016, 2040, 2044, 2052, 2064, 2112):
                self.assertIn(f"unc_pair_edge_s{offset}_d{d}", names)
        self.assertEqual(len(cases), 323)

    def test_exploratory_size_curves_stay_within_buffers(self):
        by_name = {c["name"]: c for c in CASE_LIST["cases"]}
        for size in (1024, 4096, 16384, 65536, 262144):
            for d in range(4):
                for path, width in (("lw", 4), ("ld", 8), ("sw", 4)):
                    c = by_name[f"unc_curve_{path}_{size // 1024}K_d{d}"]
                    self.assertEqual((c["bytes"], c["n"]), (size, size // width))
                    self.assertLessEqual(c["a"] + size, (d + 1) * 2 * 1024 * 1024)
                    self.assertGreaterEqual(c["a"], 0x80000)
                    self.assertLessEqual(c["a"] + size, 0x7E0000)
                    self.assertEqual(by_name[c["ovh"]]["c"], 0xFFF)
        for d in range(4):
            self.assertEqual(by_name[f"spdma_4k_rep256_d{d}"]["bytes"], 256 * 4096)

    def test_strict_v1_regression_still_fails_on_missing_start(self):
        with self.assertRaisesRegex(v.VerifyError, "does not begin with"):
            v.verify(["T64RDGEO,META,schema=t64_rdram_geometry_v1"], RECEIPT, CASE_LIST)

    def test_corrupt_crc(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log(corrupt_crc=True), RECEIPT, CASE_LIST)

    def test_missing_case(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log(drop="unc_seq_w1"), RECEIPT, CASE_LIST)

    def test_build_id(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log(build_id="other"), RECEIPT, CASE_LIST)

    def test_pi_crc_mismatch(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log(ref_crc=0x1234), RECEIPT, CASE_LIST)

    def test_pi_rep_failure(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log(pi_ok=0), RECEIPT, CASE_LIST)

    def test_error_line(self):
        lines = make_log()
        lines.insert(3, "T64RDGEO,ERROR,something")
        with self.assertRaises(v.VerifyError):
            v.verify(lines, RECEIPT, CASE_LIST)


if __name__ == "__main__":
    unittest.main()
