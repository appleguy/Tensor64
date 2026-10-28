from __future__ import annotations

import hashlib
import json
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_cases
import verify_capture as verifier


ROOT = Path(__file__).resolve().parents[3]
PREDICTION_PATH = ROOT / "docs/research_notes/rdram_stock_timing_prediction_v1.json"


def _record(kind: str, fields: str = "") -> str:
    return f"T64RDRAMSTOCK,{kind}{',' + fields if fields else ''}\n"


def _case_digest(case: dict, pi_window: bytes) -> int:
    return verifier.expected_digest(case, pi_window)


def synthetic_capture() -> tuple[str, dict, dict, dict]:
    """Produce a clearly synthetic log with the same strict v1 record contract."""
    case_list = {
        "schema": "t64_rdram_stock_cases_v1",
        "seed": gen_cases.SEED,
        "reps": gen_cases.REPS,
        "slice_bytes": gen_cases.SLICE_BYTES,
        "slices": gen_cases.SLICES,
        "families": list(gen_cases.FAMILIES),
        "cases": gen_cases.build_cases(),
    }
    prediction = json.loads(PREDICTION_PATH.read_text(encoding="utf-8"))
    prediction["sha256"] = hashlib.sha256(PREDICTION_PATH.read_bytes()).hexdigest()
    case_hash = hashlib.sha256(json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    receipt = {
        "build_id": "synthetic-fixture",
        "rom_sha256": "1" * 64,
        "case_list_sha256": case_hash,
        "prediction_sha256": prediction["sha256"],
    }
    records = [_record("START", "rom=synthetic")]
    records.append(_record("META", f"schema=t64_rdram_stock_timing_v1,build_id={receipt['build_id']},"
                           f"seed=0x{gen_cases.SEED:08x},count_hz={verifier.COUNT_HZ},memory_size={8 * verifier.MIB},"
                           f"expanded=1,reps={gen_cases.REPS},cases={len(case_list['cases'])},usb_log=1,"
                           "vi_before=00000003,mi_version=00000002"))
    for s in case_list["slices"]:
        records.append(_record("MAP", f"slice={s['index']},base={s['base']:08x},bytes={s['bytes']},"
                               f"selector={s['selector']},chip={2 * s['index']},id={s['device_id']}"))
    records += [
        _record("ADDR", "name=heap_end,phys=00070000,bytes=0,note=runtime_boundary"),
        _record("ADDR", "name=stack,phys=007ff000,bytes=0,note=runtime_boundary"),
    ]
    for s in range(4):
        base = s * verifier.SLICE_BYTES
        records += [
            _record("ADDR", f"name=cpu_s{s},phys={base + 0x80000:08x},bytes={verifier.CPU_BYTES}"),
            _record("ADDR", f"name=write_s{s},phys={base + 0x90000:08x},bytes={verifier.CPU_BYTES}"),
            _record("ADDR", f"name=sp_s{s},phys={base + 0xA0000:08x},bytes={verifier.SP_BYTES}"),
            _record("ADDR", f"name=pi_s{s},phys={base + 0x100000:08x},bytes={verifier.PI_BYTES}"),
        ]
    for snapshot in ("boot", "end"):
        for s, entry in enumerate(case_list["slices"]):
            regs = ",".join(f"{n}={0x1000 + s * 0x100 + i:08x}" for i, n in enumerate(verifier.REG_NAMES))
            records.append(_record("REG", f"snapshot={snapshot},slice={s},selector={entry['selector']},"
                                   f"chip={2*s},id={entry['device_id']},{regs}"))
    for snapshot in ("boot", "end"):
        records.append(_record("RI", f"snapshot={snapshot},mode=00000001,config=00000002,current_load=00000003,"
                               "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00000000"))
        records.append(_record("DOM1", f"snapshot={snapshot},lat=5,pwd=5,pgs=15,rls=1"))
    records.append(_record("VI", "snapshot=boot,control=00000000"))
    base = 0x10001234
    offset = (0x10000 - (base & 0xFFFF)) & 0xFFFF
    source = base + offset
    window = verifier.payload(verifier.PI_ASSET_BYTES)[offset:offset + verifier.PI_BYTES]
    pi_crc = zlib.crc32(window) & 0xFFFFFFFF
    records.append(_record("ADDR", f"name=pi_source,phys={source:08x},bytes={verifier.PI_BYTES},asset_base={base:08x}"))
    records.append(_record("PI_ASSET", f"bytes={verifier.PI_BYTES},transfer_bytes={verifier.PI_BYTES},"
                           f"asset_size={verifier.PI_ASSET_BYTES},source_phys={source:08x},asset_phys={base:08x},"
                           f"offset={offset},ref_crc32={pi_crc:08x}"))
    for i in range(0, len(case_list["cases"]), 5):
        names = ":".join(c["name"] for c in case_list["cases"][i:i + 5])
        records.append(_record("ORDER", f"start={i},names={names}"))
    for case in case_list["cases"]:
        records.append(_record("VICHECK", f"case={case['name']},control=00000000"))
    records.append(_record("VI", "snapshot=end,control=00000000"))
    for ci, case in enumerate(case_list["cases"]):
        if case["family"] == "loop_control":
            ticks0 = 6144
        elif case["family"] == "row_hit":
            ticks0 = case["operations"] * 18
        elif case["family"] == "row_miss":
            ticks0 = case["operations"] * 22
        elif case["family"] == "cached_fill":
            ticks0 = case["operations"] * 19
        elif case["family"] == "uncached_seq_read":
            ticks0 = case["operations"] * 16
        elif case["family"] == "uncached_seq_write":
            ticks0 = case["operations"] * 6
        elif case["family"] == "pi_to_rdram":
            ticks0 = 820000
        elif case["family"] == "sp_rdram_to_dmem":
            ticks0 = 170 * case["operations"]
        else:
            ticks0 = 180 * case["operations"]
        ticks = [ticks0 + j for j in range(gen_cases.REPS)]
        start = [1000000 + ci * 10000000 + j * 2000000 for j in range(gen_cases.REPS)]
        end = [a + b for a, b in zip(start, ticks, strict=True)]
        digest = _case_digest(case, window)
        records.append(_record("CASE", f"name={case['name']},family={verifier.FAMILY_IDS[case['family']]},"
                               f"slice={case['slice']},selector={case['selector']},address={case['address']:08x},"
                               f"aux={case['aux']:08x},operations={case['operations']},bytes={case['bytes']},"
                               f"transfer_bytes={case['transfer_bytes']},start={':'.join(map(str, start))},"
                               f"end={':'.join(map(str, end))},ticks={':'.join(map(str, ticks))},"
                               f"checksum={':'.join(f'{digest:08x}' for _ in ticks)},status={':'.join('1' for _ in ticks)}"))
    crc = 0
    for line in records:
        kind = line[len(verifier.TOKEN):].split(",", 1)[0]
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            crc = zlib.crc32(line.encode(), crc)
    records.append(_record("DONE", f"status=passed,cases={len(case_list['cases'])},crc32={crc:08x},"
                           "rdram_regs_same=1,ri_timing_same=1,ri_errors_same=1,dom1_same=1,vi_off=1,pattern_sink=00000000"))
    return "".join(records), receipt, case_list, prediction


class VerifyCaptureTests(unittest.TestCase):
    def test_accepts_complete_synthetic_capture(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        result = verifier.verify(log, receipt, case_list, prediction, "SYNTHETIC")
        self.assertEqual(result["evidence_class"], "SYNTHETIC")
        self.assertEqual(len(result["cases"]), 33)
        self.assertEqual(result["pi_prediction_domain"], "in_domain")

    def test_rejects_modified_case_checksum(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        target = case_list["cases"][0]["name"]
        original = next(line for line in log.splitlines() if f"CASE,name={target}," in line)
        changed = original.replace("checksum=", "checksum=")
        fields = changed.split(",")
        for i, part in enumerate(fields):
            if part.startswith("checksum="):
                values = part.partition("=")[2].split(":")
                values[0] = f"{(int(values[0], 16) ^ 1):08x}"
                fields[i] = "checksum=" + ":".join(values)
                break
        altered = log.replace(original, ",".join(fields))
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(altered, receipt, case_list, prediction, "SYNTHETIC")

    def test_rejects_changed_timing_register(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace("snapshot=end,slice=0,selector=0,chip=0,id=0,mode=00001000",
                              "snapshot=end,slice=0,selector=0,chip=0,id=0,mode=00001001")
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction, "SYNTHETIC")

    def test_rejects_new_ri_error_status(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        changed = log.replace("snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
                              "select=00000004,refresh=00000005,latency=00000006,rerror=00000000,werror=00000000",
                              "snapshot=end,mode=00000001,config=00000002,current_load=00000003,"
                              "select=00000004,refresh=00000005,latency=00000006,rerror=00000001,werror=00000000")
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction, "SYNTHETIC")

    def test_rejects_missing_per_case_vi_check(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        target = case_list["cases"][0]["name"]
        line = next(line for line in log.splitlines() if f"VICHECK,case={target}," in line)
        changed = log.replace(line + "\n", "", 1)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction, "SYNTHETIC")

    def test_rejects_changed_done_crc(self) -> None:
        log, receipt, case_list, prediction = synthetic_capture()
        done = next(line for line in log.splitlines() if line.startswith("T64RDRAMSTOCK,DONE,"))
        fields = done.rsplit("crc32=", 1)
        crc_and_tail = fields[1].split(",", 1)
        bad_crc = int(crc_and_tail[0], 16) ^ 1
        changed_done = fields[0] + "crc32=" + f"{bad_crc:08x}" + ("," + crc_and_tail[1] if len(crc_and_tail) > 1 else "")
        changed = log.replace(done, changed_done)
        self.assertNotEqual(log, changed)
        with self.assertRaises(verifier.VerifyError):
            verifier.verify(changed, receipt, case_list, prediction, "SYNTHETIC")


if __name__ == "__main__":
    unittest.main()
