#!/usr/bin/env python3
"""Host-side tests for the console-suite case list and strict verifier.

The end-to-end test synthesizes a capture from the generated case list in the
same row format the guest emits, so a verifier/record-format drift fails here
before a console run is spent.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gen_cases  # noqa: E402
import verify_capture as vc  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def make_payload() -> bytes:
    return bytes(((i * 37) ^ (i >> 3)) & 0xFF for i in range(512 * 1024))


def make_manifest() -> dict:
    return {
        "schema": "t64_rdram_console_suite_cases_v1",
        "seed": gen_cases.SEED,
        "reps": gen_cases.REPS,
        "domain_bytes": gen_cases.DOMAIN_BYTES,
        "island_bytes": gen_cases.DOMAIN_BYTES,
        "offsets": gen_cases.OFF,
        "domains": gen_cases.DOMAINS,
        "selector_partner": {str(k): v for k, v in gen_cases.SEL_PARTNER.items()},
        "families": gen_cases.FAMILIES,
        "family_codes": {name: index for index, name in enumerate(gen_cases.FAMILIES)},
        "cases": gen_cases.build_cases(),
        "patterns": gen_cases.build_patterns(),
        "retention": gen_cases.build_retention(),
    }


def fmt_words(values) -> str:
    return ":".join(f"{value:08x}" for value in values)


def build_capture(manifest: dict, payload: bytes, build_id: str = "test-build") -> list[tuple[str, str]]:
    cases = manifest["cases"]
    vc.CASE_DOMAINS = manifest["domains"]
    vc.CASE_PARTNER = {int(k): v for k, v in manifest["selector_partner"].items()}
    patterns = manifest["patterns"]
    retention = manifest["retention"]
    reps = manifest["reps"]
    offset = 0x40
    rows: list[tuple[str, str]] = []
    rows.append(("START", "rom=t64_rdram_console_suite_v1"))
    rows.append(("META", "schema=t64_rdram_console_suite_v1,build_id=%s,seed=0x%08x,count_hz=%d"
                         ",memory_size=%d,expanded=1,reps=%d,cases=%d,patterns=%d,retention=%d"
                         ",usb_log=1,vi_before=00000000,mi_version=00000002"
                 % (build_id, manifest["seed"], vc.COUNT_HZ, 8 * vc.MIB, reps, len(cases),
                    len(patterns), len(retention))))
    for d in range(4):
        rows.append(("MAP", "domain=%d,base=%08x,bytes=%d,selector=%d,chip=%d,id=%d"
                     % (d, d * 2 * vc.MIB, 2 * vc.MIB, 2 * d, [0, 2, 4, 6][d], [0, 2, 4, 4][d])))
    for snapshot in ("boot", "end"):
        for d in range(4):
            fields = ["snapshot=%s,domain=%d,selector=%d,chip=%d,id=%d"
                      % (snapshot, d, 2 * d, [0, 2, 4, 6][d], [0, 2, 4, 4][d])]
            for reg, name, value in ((2, "delay", 0x0A), (3, "mode", 0x08), (4, "ref_interval", 0x1234),
                                     (5, "ref_row", 0x01), (6, "ras_interval", vc.RAS_RAW),
                                     (8, "addr_select", 0x0C), (9, "manuf", 0x01)):
                fields.append("r%d_%s=%08x" % (reg, name, value))
            rows.append(("REG", ",".join(fields)))
    for snapshot in ("boot", "end"):
        rows.append(("RI", "snapshot=%s,mode=00000000,config=00000000,current_load=00000000"
                           ",select=00000000,refresh=%08x,latency=00000000,rerror=00000000,werror=00000000"
                     % (snapshot, vc.EXPECTED_RI_REFRESH)))
        rows.append(("DOM1", "snapshot=%s,lat=64,pwd=18,pgs=7,rls=3" % snapshot))
        rows.append(("VI", "snapshot=%s,control=00000000" % snapshot))
    rows.append(("ADDR", "name=heap_end,phys=%08x,bytes=0,note=runtime_boundary" % 0x12345))
    rows.append(("ADDR", "name=stack,phys=%08x,bytes=0,note=runtime_boundary" % 0x1F0000))
    for d in range(4):
        rows.append(("ADDR", "name=domain%d,phys=%08x,bytes=%d,role=%s"
                     % (d, d * 2 * vc.MIB, 2 * vc.MIB, "island" if d == 0 else "test")))
    rows.append(("ADDR", "name=pi_source,phys=%08x,bytes=%d,asset_base=%08x"
                 % (0x100000 + offset, 256 * 1024, 0x100000)))
    rows.append(("PI_ASSET", "bytes=%d,transfer_bytes=%d,asset_size=%d,source_phys=%08x"
                             ",asset_phys=%08x,offset=%d,ref_crc32=%08x"
                 % (256 * 1024, 256 * 1024, len(payload), 0x100000 + offset, 0x100000, offset,
                    vc.crc32(payload[offset:offset + 256 * 1024]))))
    for phase in ("regions", "patterns", "retention"):
        rows.append(("ISLAND", "phase=%s,ok=1" % phase))
    for d in (1, 2, 3):
        sig = [(0xA11A5000 ^ (d * 0x01010101) ^ (w * 0x9E3779B9)) & 0xFFFFFFFF for w in range(16)]
        for e in (1, 2, 3):
            if e == d:
                continue
            rows.append(("ALIAS", "pair=%d-%d,addr_a=%08x,addr_b=%08x,own_ok=1,distinct=1"
                         % (d, e, d * 2 * vc.MIB + 0x1F0000, e * 2 * vc.MIB + 0x1F0000)))
        mirror = b"".join((~value & 0xFFFFFFFF).to_bytes(4, "big") for value in sig)
        rows.append(("ALIAS", "pair=%d-mirror800,addr_a=%08x,addr_b=%08x,own_ok=1,mirror_ok=1"
                              ",mirror_crc=%08x"
                     % (d, d * 2 * vc.MIB + 0x1F0000, d * 2 * vc.MIB + 0x1F0800,
                        vc.crc32(mirror))))
    for start in range(0, len(cases), 4):
        names = ":".join(case["name"] for case in cases[start:start + 4])
        rows.append(("ORDER", "start=%d,names=%s" % (start, names)))
    for case in cases:
        rows.append(("VICHECK", "case=%s,control=00000000" % case["name"]))
    for case in cases:
        digest = vc.expected_digest(case, cases, payload, offset)
        starts = [1000 + rep * 10000 for rep in range(reps)]
        ticks = [2000 + rep * 137 for rep in range(reps)]
        ends = [start + tick for start, tick in zip(starts, ticks)]
        rows.append(("CASE", "name=%s,family=%d,domain=%d,selector=%d,address=%08x,aux=%08x"
                             ",operations=%d,bytes=%d,transfer_bytes=%d,start=%s,end=%s"
                             ",ticks=%s,data_crc32=%s,status=%s"
                     % (case["name"], list(manifest["families"]).index(case["family"]), case["domain"],
                        case["selector"], case["address"], case["aux"], case["operations"],
                        case["bytes"], case["transfer_bytes"],
                        ":".join(str(value) for value in starts),
                        ":".join(str(value) for value in ends),
                        ":".join(str(value) for value in ticks),
                        fmt_words([digest] * reps),
                        ":".join("1" for _ in range(reps)))))
    for case in cases:
        if case["family"] not in ("staging_trace", "staging_overlap"):
            continue
        for rep in range(2):
            if case["family"] == "staging_trace":
                fields = ("case=%s,family=%d,domain=%d,rep=%d,pi_ticks=1000,sp_ticks=500"
                          ",gather_ticks=100,total_ticks=1600,sp_crc32=00000000"
                          % (case["name"], list(manifest["families"]).index(case["family"]),
                             case["domain"], rep))
            else:
                fields = ("case=%s,family=%d,domain=%d,rep=%d,pi_ticks=1000,sp_ticks=500"
                          ",gather_ticks=0,total_ticks=1000,sp_crc32=00000000"
                          % (case["name"], list(manifest["families"]).index(case["family"]),
                             case["domain"], rep))
            rows.append(("STAGE", fields))
    for spec in patterns:
        p = vc.PATTERN_NAMES.index(spec["name"])
        offset_words = spec["domain"] * 4096 if spec["name"] == "prng" else 0
        words = [vc.pattern_word(p, i + offset_words) for i in range(spec["bytes"] // 4)]
        rows.append(("PATTERN", "domain=%d,selector=%d,pattern=%s,address=%08x,words=%d"
                                ",mismatches=0,data_crc32=%08x"
                     % (spec["domain"], spec["selector"], spec["name"], spec["address"],
                        spec["bytes"] // 4, vc.crc_words(words))))
    for spec in retention:
        dwell_i = vc.DWELLS.index(spec["dwell_s"])
        words = [vc.retention_pattern(spec["domain"], i + dwell_i * 4096)
                 for i in range(spec["bytes"] // 4)]
        crc = vc.crc_words(words)
        rows.append(("RETENTION", "dwell_s=%d,domain=%d,selector=%d,address=%08x,bytes=%d"
                                  ",dwell_ticks=%d,crc_before=%08x,crc_after=%08x,mismatches=0"
                     % (spec["dwell_s"], spec["domain"], spec["selector"], spec["address"],
                        spec["bytes"], spec["dwell_s"] * vc.COUNT_HZ, crc, crc)))
    return rows


def render(rows: list[tuple[str, str]], build_id: str = "test-build") -> str:
    lines = [f"T64RDSUITE,{kind},{fields}" for kind, fields in rows]
    crc = 0
    for line in lines:
        kind = line[len("T64RDSUITE,"):].split(",", 1)[0]
        if kind in ("START", "META", "DONE"):
            continue
        crc = vc.crc32((line + "\n").encode(), crc)
    cases = sum(1 for kind, _ in rows if kind == "CASE")
    lines.append("T64RDSUITE,DONE,status=passed,cases=%d,crc32=%08x,rdram_regs_same=1"
                 ",ri_timing_same=1,ri_errors_same=1,dom1_same=1,vi_off=1,island_ok=1"
                 ",pattern_sink=00000000" % (cases, crc))
    return "\n".join(lines) + "\n"


class CaseListTest(unittest.TestCase):
    def test_generated_case_list_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cp = subprocess.run([sys.executable, str(HERE / "gen_cases.py"), "--outdir", str(out)],
                                text=True, capture_output=True, check=False)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            first = json.loads((out / "case_list.json").read_text(encoding="utf-8"))
            cp = subprocess.run([sys.executable, str(HERE / "gen_cases.py"), "--outdir", str(out)],
                                text=True, capture_output=True, check=False)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            second = json.loads((out / "case_list.json").read_text(encoding="utf-8"))
            self.assertEqual(first, second)
        self.assertEqual(first["seed"], 0x20261211)
        self.assertEqual(len(first["cases"]), 64)
        self.assertEqual(len(first["patterns"]), 24)
        self.assertEqual(len(first["retention"]), 9)
        loop = [case for case in first["cases"] if case["family"] == "loop_control"]
        self.assertEqual(len(loop), 1)
        self.assertEqual(loop[0]["domain"], 255)
        for case in first["cases"]:
            if case["domain"] == 255:
                continue
            base = case["domain"] * 2 * vc.MIB
            self.assertGreaterEqual(case["address"], base)
            self.assertLessEqual(case["address"] + case["bytes"], base + 2 * vc.MIB)
            self.assertEqual(case["selector"], 2 * case["domain"])
        names = [case["name"] for case in first["cases"]]
        self.assertEqual(len(names), len(set(names)))
        for family in first["families"]:
            self.assertIn(family, {case["family"] for case in first["cases"]})


class HelperTest(unittest.TestCase):
    def test_crc32_check_value(self) -> None:
        self.assertEqual(vc.crc32(b"123456789"), 0xCBF43926)
        self.assertEqual(vc.crc_words([0x01020304]), vc.crc32(b"\x01\x02\x03\x04"))

    def test_ras_raw_is_the_byteswap_of_the_tuple(self) -> None:
        self.assertEqual(vc.RAS_RAW, int.from_bytes(vc.EXPECTED_RAS.to_bytes(4, "big"), "little"))

    def test_sp_write_crc_is_repeated_chunk(self) -> None:
        chunk = b"".join(vc.sp_dmem_pattern(i).to_bytes(4, "big")
                         for i in range(vc.SP_XFER_BYTES // 4))
        self.assertEqual(vc.sp_write_region_crc(), vc.crc32(chunk * 64))

    def test_pi_digest_uses_source_offset(self) -> None:
        payload = make_payload()
        case = {"name": "p", "family": "pi_4k", "domain": 1, "bytes": 4096}
        expected = vc.crc32(payload[0x40:0x40 + 4096])
        self.assertEqual(vc.expected_digest(case, [], payload, 0x40), expected)

    def test_staging_gather_uses_source_offset(self) -> None:
        payload = make_payload()
        offset = 0x80
        case = {"name": "s", "family": "staging_trace", "domain": 2}
        gather = 0
        for i in range(256):
            gather ^= int.from_bytes(payload[offset + i * 16:offset + i * 16 + 4], "big")
        expected = (vc.crc32(payload[offset:offset + 8192]) ^
                    vc.sp_pattern_crc(2, 2048) ^ gather)
        self.assertEqual(vc.expected_digest(case, [], payload, offset), expected)


class VerifierEndToEndTest(unittest.TestCase):
    def run_verify(self, rows: list[tuple[str, str]], payload: bytes, manifest: dict,
                   mutate=None, pi=None) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            case_path = out / "case_list.json"
            case_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
            asset_path = out / "suite_pi.bin"
            asset_path.write_bytes(payload)
            text = render(rows)
            if mutate:
                text = mutate(text)
            log_path = out / "usb_guest_raw.txt"
            log_path.write_text(text, encoding="utf-8")
            receipt = {
                "schema": vc.RECEIPT_SCHEMA,
                "build_id": "test-build",
                "case_list_sha256": canonical_sha(manifest),
                "case_count": len(manifest["cases"]),
                "repetitions": manifest["reps"],
                "pi_asset_sha256": sha256(asset_path),
            }
            if pi:
                receipt.update(schema=vc.pi_profile.SCHEMA, build_id="test-build-" + pi,
                               pi=vc.pi_profile.describe(pi))
            receipt_path = out / "build_receipt.json"
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            return vc.verify(log_path, case_path, receipt_path, None, asset_path)

    def test_e3fix_end_to_end(self) -> None:
        manifest, payload = make_manifest(), make_payload()
        rows = build_capture(manifest, payload, "test-build-e3fix")
        windows = [("PIWINDOW", f"case={c['name']},rep={i},phase=000f0305,restore=03071240")
                   for c in manifest["cases"] for i in range(manifest["reps"])]
        good = self.run_verify(rows + windows, payload, manifest, pi="e3fix")
        self.assertTrue(good["passed"], good["errors"])
        self.assertEqual(good["checks"]["pi_windows"], len(windows))
        windows[0] = ("PIWINDOW", windows[0][1].replace("000f0305", "000f0405"))
        bad = self.run_verify(rows + windows, payload, manifest, pi="e3fix")
        self.assertFalse(bad["passed"])
        self.assertTrue(any("readback mismatch" in e for e in bad["errors"]), bad["errors"])

    def test_synthetic_capture_passes(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        summary = self.run_verify(build_capture(manifest, payload), payload, manifest)
        self.assertTrue(summary["passed"], summary["errors"])
        self.assertEqual(summary["checks"]["case_rows"], len(manifest["cases"]))
        self.assertEqual(summary["checks"]["pattern_rows"], len(manifest["patterns"]))
        self.assertEqual(summary["checks"]["retention_rows"], len(manifest["retention"]))

    def test_bad_case_status_fails(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        index = next(i for i, (kind, _) in enumerate(rows) if kind == "CASE")
        kind, fields = rows[index]
        rows[index] = (kind, fields.replace(",status=1", ",status=0", 1))
        summary = self.run_verify(rows, payload, manifest)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("status" in error for error in summary["errors"]))

    def test_wrong_output_crc_fails(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        def break_crc(text: str) -> str:
            head, tail = text.rsplit("crc32=", 1)
            return head + "crc32=deadbeef," + tail.split(",", 1)[1]

        summary = self.run_verify(rows, payload, manifest, mutate=break_crc)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("CRC-32" in error for error in summary["errors"]))

    @staticmethod
    def edit_row(rows, kind, pred, **changes):
        out = []
        hit = False
        for k, fields in rows:
            if k == kind and pred(fields):
                for key, value in changes.items():
                    import re
                    fields = re.sub(rf"(^|,){key}=[^,]*",
                                    lambda m: m.group(1) + f"{key}={value}", fields, count=1)
                hit = True
            out.append((k, fields))
        if not hit:
            raise AssertionError(f"no {kind} row matched")
        return out

    def test_cc_field_movement_is_accepted(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        rows = self.edit_row(rows, "REG", lambda f: "snapshot=boot" in f and "domain=1," in f,
                             r3_mode="0640c080")
        rows = self.edit_row(rows, "REG", lambda f: "snapshot=end" in f and "domain=1," in f,
                             r3_mode="0640c0c0")
        summary = self.run_verify(rows, payload, manifest)
        self.assertTrue(summary["passed"], summary["errors"])

    def test_non_cc_mode_change_fails(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        rows = self.edit_row(rows, "REG", lambda f: "snapshot=end" in f and "domain=1," in f,
                             r3_mode="06408000")
        summary = self.run_verify(rows, payload, manifest)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("r3_mode" in error for error in summary["errors"]))

    def test_ri_refresh_cursor_movement_is_accepted(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        rows = self.edit_row(rows, "RI", lambda f: "snapshot=end" in f, refresh="007f3634")
        summary = self.run_verify(rows, payload, manifest)
        self.assertTrue(summary["passed"], summary["errors"])

    def test_ri_refresh_config_change_fails(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        rows = self.edit_row(rows, "RI", lambda f: "snapshot=end" in f, refresh="007e3635")
        summary = self.run_verify(rows, payload, manifest)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("refresh config" in error for error in summary["errors"]))

    def test_missing_stage_row_fails(self) -> None:
        manifest = make_manifest()
        payload = make_payload()
        rows = build_capture(manifest, payload)
        rows = [row for row in rows if row[0] != "STAGE"]
        summary = self.run_verify(rows, payload, manifest)
        self.assertFalse(summary["passed"])
        self.assertTrue(any("STAGE" in error for error in summary["errors"]))


if __name__ == "__main__":
    unittest.main()
