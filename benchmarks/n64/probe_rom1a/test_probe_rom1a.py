#!/usr/bin/env python3
"""Host tests for ROM 1a's strict telemetry verifier."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "verify_probe_rom1a", HERE / "verify_probe_rom1a.py"
)
verify_probe_rom1a = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(verify_probe_rom1a)
DMEM_SPEC = importlib.util.spec_from_file_location(
    "check_dmem_bounds", HERE / "check_dmem_bounds.py"
)
check_dmem_bounds = importlib.util.module_from_spec(DMEM_SPEC)
assert DMEM_SPEC and DMEM_SPEC.loader
DMEM_SPEC.loader.exec_module(check_dmem_bounds)
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def capture(*, corrupt_crc: bool = False, break_order: bool = False) -> bytes:
    cases = [entry["case_id"] for entry in MANIFEST["predictions"]]
    lines = [
        "META,schema=1,kind=probe_rom1a,probe_revision=2",
        "META,rom_build_id=t64rom1:test-build",
    ]
    repetitions = MANIFEST["repetitions"]["measured_samples_per_case"]
    for sample in range(repetitions):
        order = cases if sample % 2 == 0 else list(reversed(cases))
        if break_order and sample == 0:
            order = list(reversed(order))
        for pos, case_id in enumerate(order):
            rows, cols = (int(part) for part in case_id.rsplit("_", 1)[1].split("x"))
            k = (int(case_id.split("batchk", 1)[1].split("_", 1)[0])
                 if "batchk" in case_id else 1)
            start = 1000 + sample * 1000 + pos * 10
            crc = "0123abcd"
            output_crc = "ffffffff" if corrupt_crc and sample == 0 and pos == 0 else crc
            attrs = {
                "case_id": case_id,
                "sample": str(sample),
                "order_index": str(pos),
                "rows": str(rows),
                "cols": str(cols),
                "k": str(k),
                "macs": str(rows * cols * k),
                "compute_only_macs": str(8 * 64 * k),
                "input_crc": "89abcdef",
                "output_crc": output_crc,
                "oracle_crc": crc,
                "mismatches": "0",
                "output_guard_ok": "1",
                "dmem_canary_ok": "1",
                "dma_raw_start": str(start),
                "dma_raw_issue": str(start + 2),
                "dma_raw_end": str(start + 8),
                "dma_ticks": "8",
                "compute_raw_start": str(start + 20),
                "compute_raw_issue": str(start + 22),
                "compute_raw_end": str(start + 28),
                "compute_ticks": "8",
                "cpu_epilogue_ticks": "1",
            }
            fields = ",".join(f"{key}={value}" for key, value in attrs.items())
            lines.append(f"T64BENCH,ROM1A_SAMPLE,{fields}")
    lines.extend([
        "T64BENCH,ROM1A_DONE,1",
        "STATUS,probe_rom1a,passed",
    ])
    return ("\n".join(lines) + "\n").encode("utf-8")


class ProbeRom1aVerifierTests(unittest.TestCase):
    def test_shared_c_int64_oracle_contract(self):
        compiler = shutil.which("cc") or shutil.which("clang")
        if compiler is None:
            self.skipTest("host C compiler is unavailable")
        with tempfile.TemporaryDirectory(prefix="probe-rom1a-oracle-") as temp_dir:
            executable = Path(temp_dir) / "oracle_contract"
            subprocess.run([
                compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-I", str(HERE), str(HERE / "test_oracle_contract.c"),
                "-o", str(executable),
            ], check=True)
            subprocess.run([str(executable)], check=True)

    def test_frozen_case_table_matches_rom_case_ids(self):
        source = (HERE / "main.c").read_text(encoding="utf-8")
        manifest_ids = {entry["case_id"] for entry in MANIFEST["predictions"]}
        source_ids = set(re.findall(
            r'"((?:control_grouped|row_scale|int2_signed|batchk[248])_(?:32x64|512x512))"',
            source,
        ))
        self.assertIn("case_t cases[12]", source)
        self.assertEqual(source_ids, manifest_ids)

    def test_built_rsp_elf_dmem_ranges(self):
        probe_elf = os.environ.get("T64_PROBE_ROM1A_RSP_ELF")
        scaled_elf = os.environ.get("T64_PROBE_ROM1A_SCALED_RSP_ELF")
        nm = os.environ.get("T64_MIPS_NM")
        if not probe_elf or not scaled_elf or not nm:
            self.skipTest(
                "set T64_PROBE_ROM1A_RSP_ELF, T64_PROBE_ROM1A_SCALED_RSP_ELF, "
                "and T64_MIPS_NM to audit the freshly built RSP ELFs"
            )
        result = check_dmem_bounds.audit(
            Path(probe_elf), Path(scaled_elf), HERE / "manifest.json", nm
        )
        self.assertEqual(result["probe"]["case_count"], 12)
        self.assertEqual(result["probe"]["max_dma_bytes"], {
            "activation": 1024, "packed_weights": 256, "output": 264,
        })
        self.assertEqual(result["scaled_control"]["control_case_count"], 2)

    def test_built_rsp_elf_dmem_audit_rejects_buffer_overlap(self):
        probe_elf = os.environ.get("T64_PROBE_ROM1A_RSP_ELF")
        nm = os.environ.get("T64_MIPS_NM")
        if not probe_elf or not nm:
            self.skipTest("set T64_PROBE_ROM1A_RSP_ELF and T64_MIPS_NM for ELF mutation check")
        symbols = check_dmem_bounds.read_nm_symbols(Path(probe_elf), nm)
        symbols["P_PACK_BUF"] = symbols["P_ACT_BUF"] + 0x3F8
        with self.assertRaisesRegex(check_dmem_bounds.AuditError, "P_PACK_BUF"):
            check_dmem_bounds.check_probe_symbols(
                symbols, check_dmem_bounds.frozen_cases(HERE / "manifest.json")
            )

    def test_rspq_handlers_mask_command_id_from_a0_counts(self):
        # a0 holds the first command word, whose top byte is the overlay and
        # command id. Using it unmasked as a loop count crashed v2b/v2d.
        source = (HERE / "rsp_i4_probe.S").read_text(encoding="utf-8")
        compute = source.split("Probe_Compute:", 1)[1].split("\n\n", 1)[0]
        self.assertNotRegex(compute, r"move\s+s6,\s*a0\b")
        self.assertRegex(compute, r"andi\s+s6,\s*a0,\s*0xFF\b")

    def test_int2_unpack_avoids_vshift_macros(self):
        # .Lcompute overwrites $v30/$v31 (libdragon vshift/vshift8), so the
        # INT2 unpack must use its own vmudl constants (v2e INT2 failures).
        source = (HERE / "rsp_i4_probe.S").read_text(encoding="utf-8")
        unpack = source.split(".Lint2_unpack_loop:", 1)[1].split(".Ldecode_done:", 1)[0]
        self.assertNotRegex(unpack, r"\bvsrl8?\b")

    def test_complete_capture(self):
        result = verify_probe_rom1a.verify_capture(capture(), MANIFEST)
        self.assertEqual(result["status"], "validated_complete")
        self.assertEqual(result["sample_rows"], 60)
        self.assertEqual(result["cases"], 12)

    def test_repeated_identical_build_id_accepted_conflicting_rejected(self):
        payload = capture().decode("utf-8")
        line = "META,rom_build_id=t64rom1:test-build"
        self.assertEqual(verify_probe_rom1a.verify_capture(payload.replace(line, line + "\n" + line, 1))["status"],
                         verify_probe_rom1a.verify_capture(payload)["status"])
        with self.assertRaises(ValueError):
            verify_probe_rom1a.verify_capture(payload.replace(line, line + "\nMETA,rom_build_id=t64rom1:other", 1))

    def test_output_crc_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "output/oracle CRC mismatch"):
            verify_probe_rom1a.verify_capture(capture(corrupt_crc=True), MANIFEST)

    def test_alternating_order_violation_rejected(self):
        with self.assertRaisesRegex(ValueError, "frozen alternating case order"):
            verify_probe_rom1a.verify_capture(capture(break_order=True), MANIFEST)


if __name__ == "__main__":
    unittest.main()
