"""Adversarial host checks; these do not establish N64 timing or behavior."""
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_cases as g
import verify_capture as v

BUILD = {"build_id": "test-boundary"}
CASES = g.build_boundary()
DOC = {"schema": "t64_rdram_geometry_v3", "suite": "boundary", "seed": g.SEED,
       "reps": 7, "cases": CASES, "shuffled_count": len(CASES)}
ASSET_BASE = 0x10100234
SOURCE = (ASSET_BASE + 65535) & ~65535
ASSET = v.payload(393216)
REF = zlib.crc32(ASSET[SOURCE - ASSET_BASE:SOURCE - ASSET_BASE + v.PI_BYTES])


def log(change=None):
    lines = ["T64RDGEO,START,rom=t64_rdram_geometry_probe_v1,usb_log=1",
             f"T64RDGEO,META,schema=t64_rdram_geometry_v3,build_id=test-boundary,seed=0x{g.SEED:08x},"
             f"count_hz=46875000,memory_size=8388608,expanded=1,reps=7,cases={len(CASES)},dom1_boot=64/18/7/3,"
             "vi_control=3,vi_origin=100,vi_width=320,vi_v_current=4/5,vi_moving=1,mi_version=2",
             "T64RDGEO,ADDR,name=heap_end,phys=00060000",
             f"T64RDGEO,ADDR,name=pi_src_rom,phys={SOURCE:08x},asset_base={ASSET_BASE:08x},ref_crc32={REF:08x}"]
    for i in range(0, len(CASES), 6):
        lines.append(f"T64RDGEO,ORDER,start={i},names=" + ":".join(c["name"] for c in CASES[i:i+6]))
    lines += ["T64RDGEO,VIBLANK,before=00000003", "T64RDGEO,VIBLANK,after=00000000,v_current=0/0"]
    for which in ("boot", "end"):
        lines.append(f"T64RDGEO,STATE,snapshot={which},words=" + ":".join(["00000000"] * 30 + ["00000040", "00000012", "00000007", "00000003", "00000000"]))
    lines.append("T64RDGEO,ROWREG,map,slices=4,expected=4,ids=0/2/4/4")
    lines.extend("T64RDGEO,ROWREG,alias,touch_slice=2,read_chip=4" for _ in range(8))
    for c in CASES:
        # Include a Count wrap in each series; unsigned subtraction must hold.
        starts = [0xFFFFFFE0] * 7
        ends = [68] * 7
        series = lambda values: ":".join(map(str, values))
        row = f"T64RDGEO,CASE,name={c['name']},n={c['n']},reps=7,t=" + series([100] * 7)
        row += ",start=" + series(starts) + ",end=" + series(ends)
        if c["kind"] in ("SW", "PIDMA"):
            row += ",data_ok=1:1:1:1:1:1:1,guard_ok=1:1:1:1:1:1:1"
        if c["kind"] == "PIDMA":
            off = SOURCE - ASSET_BASE + c["c"]
            crc = zlib.crc32(ASSET[off:off + c["b"]])
            row += f",expected_crc={crc:08x},data_crc=" + series([crc] * 7)
        lines.append(row)
    checked = sum(7 for c in CASES if c["kind"] == "PIDMA")
    lines.append(f"T64RDGEO,PI,checked={checked},failed=0,ref_crc32={REF:08x},dom1_restored=1,dom1_after=64/18/7/3")
    if change:
        lines = change(lines)
    # Recompute transport CRC after corrupting semantics. Inner checks must fail.
    crc = 0
    for line in lines:
        if line.split(",")[1] in ("CASE", "ROWREG", "VIBLANK", "STATE"):
            crc = zlib.crc32((line + "\n").encode(), crc)
    lines.append(f"T64RDGEO,DONE,status=passed,cases={len(CASES)},crc32={crc:08x}")
    return lines


def replace_case(lines, kind, old, new):
    name = next(c["name"] for c in CASES if c["kind"] == kind)
    return [line.replace(old, new, 1) if line.startswith(f"T64RDGEO,CASE,name={name},") else line for line in lines]


class BoundaryTest(unittest.TestCase):
    def test_safe_matrix_controls_and_distinct_pi_axes(self):
        names = {c["name"] for c in CASES}
        self.assertEqual(len(CASES), 1089)
        self.assertEqual(len(names), len(CASES))
        for c in CASES:
            self.assertGreaterEqual(c["a"] - 16, 0x80000)
            self.assertLessEqual(c["a"] + c["bytes"] + 16, 0x7E0000)
            if c["kind"] != "PIDMA":
                self.assertIn(c["control"], names)
                self.assertEqual(c["n"] % 8, 0)
            elif c["axis"] == "cart_source2k":
                self.assertEqual(c["a"] % g.DEV, 0x80000)
                self.assertEqual(c["c"], 2048 + c["offset"])
            elif c["axis"] == "rdram_destination2k":
                self.assertEqual(c["c"], 0)
                self.assertEqual(c["a"] % g.DEV, 0x80800 + c["offset"])
        self.assertTrue(any(c["a"] < g.DEV < c["a"] + c["bytes"] for c in CASES))
        self.assertEqual(g.emit_header(CASES, "boundary").count("GK_PIDMA,"), 189)

    def test_valid_and_counter_wrap(self):
        result = v.verify(log(), BUILD, DOC)
        self.assertEqual(result["case_count"], 1089)
        self.assertEqual(result["count_conversion"], "nominal_unverified")

    def test_full_span_store_failure(self):
        with self.assertRaisesRegex(v.VerifyError, "data_ok failure"):
            v.verify(log(lambda ls: replace_case(ls, "SW", "data_ok=1", "data_ok=0")), BUILD, DOC)

    def test_pi_guard_failure(self):
        with self.assertRaisesRegex(v.VerifyError, "guard_ok failure"):
            v.verify(log(lambda ls: replace_case(ls, "PIDMA", "guard_ok=1", "guard_ok=0")), BUILD, DOC)

    def test_host_crc_defeats_forged_ok_flag(self):
        def forge(ls):
            name = next(c["name"] for c in CASES if c["kind"] == "PIDMA")
            result = []
            for line in ls:
                if line.startswith(f"T64RDGEO,CASE,name={name},"):
                    prefix, _, crc = line.partition(",data_crc=")
                    values = crc.split(":")
                    values[0] = str(int(values[0]) ^ 1)
                    line = prefix + ",data_crc=" + ":".join(values)
                result.append(line)
            return result
        with self.assertRaisesRegex(v.VerifyError, "host PI CRC mismatch"):
            v.verify(log(forge), BUILD, DOC)

    def test_endpoint_tampering(self):
        with self.assertRaisesRegex(v.VerifyError, "endpoint mismatch"):
            v.verify(log(lambda ls: replace_case(ls, "WALK_LD", "end=68", "end=69")), BUILD, DOC)

    def test_readable_state_tampering(self):
        with self.assertRaisesRegex(v.VerifyError, "readable state changed"):
            v.verify(log(lambda ls: [l.replace("snapshot=end,words=00000000", "snapshot=end,words=00000001") for l in ls]), BUILD, DOC)

    def test_pi_count_tampering(self):
        with self.assertRaisesRegex(v.VerifyError, "checked count"):
            v.verify(log(lambda ls: [l.replace("checked=1323", "checked=1322") for l in ls]), BUILD, DOC)

    def test_pi_restoration_tampering(self):
        with self.assertRaisesRegex(v.VerifyError, "boot tuple"):
            v.verify(log(lambda ls: [l.replace("dom1_after=64/18/7/3", "dom1_after=5/5/15/1") for l in ls]), BUILD, DOC)

    def test_missing_raw_endpoint(self):
        with self.assertRaises(v.VerifyError):
            v.verify(log(lambda ls: replace_case(ls, "WALK_LW", ",start=", ",unknown=")), BUILD, DOC)


if __name__ == "__main__":
    unittest.main()
