#!/usr/bin/env python3
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_cases  # noqa: E402
import verify_capture as v  # noqa: E402

BUILD_ID = "abc123456-0123456789ab"
RECEIPT = {"build_id": BUILD_ID}
WINS = gen_cases.build()
CASE_LIST = {"reps": gen_cases.REPS, "buf_phys": gen_cases.BUF_PHYS, "dry_off": gen_cases.DRY_OFF,
             "timing_iters": gen_cases.TIMING_ITERS, "windows": WINS}


class Model:
    """Tiny RDRAM + hidden-bit model: 'ares' (hidden bits mirror data) or 'decoupled' (EBUS touches hidden only)."""

    def __init__(self, kind):
        self.kind = kind
        self.data = bytearray(4096)
        self.hid = [0] * 4096

    def normal_store(self, kind, off, val):
        n = {"SW": 4, "SD": 8, "SB": 1}[kind]
        self.data[off:off + n] = val.to_bytes(n, "big") if kind != "SB" else bytes([val & 0xFF])
        if self.kind == "ares":
            if kind == "SB":
                self.hid[off] = (val & 1) if off & 1 else 0
            else:
                for wo in range(off, off + n, 4):
                    w = int.from_bytes(self.data[wo:wo + 4], "big")
                    self.hid[wo:wo + 4] = [w >> 16 & 1, w >> 16 & 1, w & 1, w & 1]
        else:  # decoupled: a normal store leaves the hidden bits alone
            pass

    def nib(self, wo):
        h = self.hid[wo:wo + 4]
        return h[0] << 3 | h[1] << 2 | h[2] << 1 | h[3]

    def ebus_read(self, op, off):
        if op == "RD_W" or op == "WR_W":
            return self.nib(off & ~3)
        if op in ("RD_D", "WR_D"):
            return self.nib(off) << 32 | self.nib(off + 4)
        word = self.nib(off & ~3)
        if op in ("RD_H", "WR_H"):
            return word >> (16 - 8 * (off & 2)) & 0xFFFF
        return word >> (24 - 8 * (off & 3)) & 0xFF

    def ebus_write(self, op, off, val):
        n = {"WR_W": 4, "WR_H": 2, "WR_B": 1, "WR_D": 8}[op]
        if self.kind == "ares":
            self.data[off:off + n] = (val & ((1 << 8 * n) - 1)).to_bytes(n, "big")
        if op == "WR_W":
            for i in range(4):
                self.hid[off + i] = val >> (3 - i) & 1
        elif op == "WR_D":
            for half, sh in ((0, 32), (4, 0)):
                for i in range(4):
                    self.hid[off + half + i] = val >> (sh + 3 - i) & 1
        elif op == "WR_H":
            self.hid[off] = val >> 1 & 1 if off & 2 else 0
            self.hid[off + 1] = val & 1 if off & 2 else 0
        else:
            self.hid[off] = val & 1 if (off & 3) == 3 else 0

    def dword(self, off):
        o = off & ~7
        return int.from_bytes(self.data[o:o + 8], "big")


def make_log(kind="ares", build_id=BUILD_ID, drop_win_seq=None, truncate_after=None, ebus_off_seq=None,
             ticks=20 * 1024 + 40, corrupt_crc=False, stuck_seq=None):
    m = Model(kind)
    buf = v.KSEG1_BASE + gen_cases.BUF_PHYS
    lines = ["T64EBUS,START,rom=t64_ebus_ap1_probe_v1,usb_log=1",
             f"T64EBUS,META,schema=t64_ebus_ap1_v1,build_id={build_id},rom_id=x,count_hz=46875000,memory_size=8388608,"
             f"expanded=1,mi_version=02020102,mi_mode_boot=00000000,reps=5,windows={len(WINS)},buf_phys={gen_cases.BUF_PHYS:08x},"
             f"dry_off=f00,timing_iters=128",
             "T64EBUS,ADDR,name=test_buffer,phys=00500000,bytes=4096"]
    body = ["T64EBUS,SAFE,sp_status=00000001,pi_status=00000000,ai_control=00000000,ai_status=00000000,"
            "vi_before=00000000,vi_after=00000000,v_current=00000010/00000011"]
    for w in WINS:
        seq, op, off = w["seq"], w["op"], w["off"]
        if w["pre_kind"] != "NONE":
            m.normal_store(w["pre_kind"], w["pre_off"], w["pre_val"])
        pre = m.dword(off)
        body.append(f"T64EBUS,PRE,seq={seq},case={w['case']},sub={w['sub']},rep={w['rep']}")
        if truncate_after is not None and seq == truncate_after:
            break
        r, tk, acc = 0, 0, 0
        if op.startswith("RD_"):
            r = m.ebus_read(op, off)
        elif op.startswith("WR_"):
            m.ebus_write(op, off, w["wval"])
            r = m.ebus_read(op, off)
        elif op.startswith("T_"):
            tk, acc = ticks, 0x1234
        mi_set = 0 if ebus_off_seq == seq else 0x500
        mi_clr = 0x100 if stuck_seq == seq else 0
        post = m.dword(off)
        body.append(f"T64EBUS,WIN,seq={seq},case={w['case']},sub={w['sub']},rep={w['rep']},op={list(gen_cases.OPS).index(op)},"
                    f"addr={buf + off:08x},w={w['width']},wval={w['wval']:016x},pre={pre:016x},post={post:016x},"
                    f"mi_set={mi_set:08x},mi_clr={mi_clr:08x},r={r:016x},ticks={tk},acc={acc:016x}")
    else:
        body.append("T64EBUS,FINAL,mi_mode=00000000,vi_control=00000000,invalid_windows=0")
    crc = 0
    for b in body:
        crc = zlib.crc32((b + "\n").encode(), crc)
    if corrupt_crc:
        crc ^= 1
    lines += body
    if truncate_after is None:
        lines += [f"T64EBUS,END,status=passed,windows={len(WINS)},crc32={crc:08x}", "T64EBUS,DONE,status=passed",
                  "T64EBUS,AUX_IDLE,ready=1,waiting_for_host_reboot=1"]
    if drop_win_seq is not None:
        lines = [l for l in lines if f",WIN,seq={drop_win_seq}," not in l]
    return ["2026-10-20T09:00:00Z " + l for l in lines]


class VerifyTest(unittest.TestCase):
    def test_ares_model_passes_and_scores(self):
        s = v.verify(make_log("ares"), RECEIPT, CASE_LIST)
        p = s["predictions"]
        self.assertEqual(s["status"], "passed")
        for k in "abcdefg":
            self.assertEqual(p[k]["result"], "HIT", k)
        self.assertEqual(p["d"]["detail"]["state"], "overwritten")
        self.assertTrue(p["e"]["detail"]["matches_ares_trajectory_exactly"])
        self.assertEqual(p["decision_rule"]["result"], "CLOSE_PART_A")
        self.assertAlmostEqual(p["f"]["detail"]["lw"]["ticks_per_access_median"], 20.04, places=1)

    def test_decoupled_silicon_proceeds_to_ap2(self):
        p = v.verify(make_log("decoupled"), RECEIPT, CASE_LIST)["predictions"]
        self.assertEqual(p["d"]["detail"]["state"], "survived")
        self.assertEqual(p["d"]["result"], "MISS")
        self.assertEqual(p["e"]["result"], "MISS")
        self.assertEqual(p["decision_rule"]["result"], "PROCEED_TO_A-P2")

    def test_missing_win_reports_hang_location(self):
        with self.assertRaisesRegex(v.VerifyError, r"HANG.*after_pre_seq.*\b17\b|HANG.*\"after_pre_seq\": 17"):
            v.verify(make_log("ares", truncate_after=17), RECEIPT, CASE_LIST)

    def test_partial_summary_marks_g_miss(self):
        s = v.verify(make_log("ares", truncate_after=100), RECEIPT, CASE_LIST, partial=True)
        self.assertEqual(s["status"], "hang")
        self.assertEqual(s["hang"]["after_pre_seq"], 100)
        self.assertEqual(s["predictions"]["g"]["result"], "MISS")

    def test_dropped_win_line_detected(self):
        with self.assertRaises(v.VerifyError):
            v.verify(make_log("ares", drop_win_seq=30), RECEIPT, CASE_LIST)

    def test_ebus_bit_not_set_marks_window_invalid(self):
        first_c2 = next(w["seq"] for w in WINS if w["case"] == "c2")
        s = v.verify(make_log("ares", ebus_off_seq=first_c2), RECEIPT, CASE_LIST)
        self.assertEqual(s["invalid_window_count"], 1)
        self.assertEqual(s["predictions"]["invalid_windows"][0]["seq"], first_c2)

    def test_ebus_stuck_on_fails(self):
        with self.assertRaisesRegex(v.VerifyError, "still set"):
            v.verify(make_log("ares", stuck_seq=3), RECEIPT, CASE_LIST)

    def test_corrupt_crc(self):
        with self.assertRaisesRegex(v.VerifyError, "crc32"):
            v.verify(make_log("ares", corrupt_crc=True), RECEIPT, CASE_LIST)

    def test_build_id_mismatch(self):
        with self.assertRaisesRegex(v.VerifyError, "build_id"):
            v.verify(make_log("ares", build_id="other"), RECEIPT, CASE_LIST)

    def test_error_line(self):
        lines = make_log("ares")
        lines.insert(3, "T64EBUS,ERROR,something")
        with self.assertRaises(v.VerifyError):
            v.verify(lines, RECEIPT, CASE_LIST)

    def test_slow_timing_misses_f(self):
        p = v.verify(make_log("ares", ticks=60 * 1024), RECEIPT, CASE_LIST)["predictions"]
        self.assertEqual(p["f"]["result"], "MISS")

    def test_case_list_matches_generated_header(self):
        gen_cases.main()
        header = (Path(__file__).resolve().parent / "cases_gen.h").read_text()
        self.assertIn(f"#define EBUS_WIN_COUNT {len(WINS)}u", header)
        self.assertEqual(len({w["seq"] for w in WINS}), len(WINS))
        for w in WINS:  # alignment is what keeps the asm routines exception-free
            if w["width"]:
                self.assertEqual(w["off"] % w["width"], 0)
            self.assertLess(w["off"], gen_cases.DRY_OFF)


if __name__ == "__main__":
    unittest.main()
