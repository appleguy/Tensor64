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
    lines = ["T64RDGEO,START,rom=t64_rdram_geometry_probe_v1,usb_log=1",
             f"T64RDGEO,META,schema=t64_rdram_geometry_v1,build_id={build_id},rom_id=x,seed=0x{gen_cases.SEED:08x},"
             f"count_hz=46875000,memory_size=8388608,expanded=1,reps=7,cases={len(cases)}",
             f"T64RDGEO,ADDR,name=pi_src_rom,phys={SRC:08x},bytes=262144,asset_base={ASSET_BASE:08x},ref_crc32={ref:08x}"]
    names = [c["name"] for c in cases]
    for i in range(0, len(names), 6):
        lines.append(f"T64RDGEO,ORDER,start={i},names={':'.join(names[i:i + 6])}")
    body = []
    body.append("T64RDGEO,ROWREG,disc,chip=0,type_raw=b4190000,id_raw=00000000,id=0")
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
CASE_LIST = {"seed": gen_cases.SEED, "reps": 7, "cases": gen_cases.build()}


class VerifyTest(unittest.TestCase):
    def test_ok(self):
        s = v.verify(make_log(), RECEIPT, CASE_LIST)
        self.assertEqual(s["case_count"], len(CASE_LIST["cases"]))
        c = s["cases"]["unc_seq_w0"]
        self.assertIn("overhead_subtracted_ticks_per_access_median", c)
        self.assertGreater(c["MBps"]["median"], 0)
        self.assertIn("pi_MBps", s["cases"]["contend_sp1_pi1"])
        self.assertNotIn("sp_ticks", s["cases"]["contend_spx_pi1"])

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
