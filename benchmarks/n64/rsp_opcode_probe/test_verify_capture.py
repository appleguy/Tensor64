"""HOST tests for strict offline capture verification."""
import copy
import unittest
import zlib
from gen_cases import build_manifest, digest
import verify_capture as vc


def synthetic_capture(manifest, receipt, *, mutate_unknown=True):
    lines = [
        f"T64RSPOP,START,rom={manifest['rom']}",
        (
            f"T64RSPOP,META,schema=t64_rsp_opcode_capture_v1,build_id={receipt['build_id']},"
            f"manifest={receipt['case_list_sha256']},seed={manifest['seed']:08x},"
            f"cases={len(manifest['cases'])},reps={manifest['reps']},usb=1,vi_control=00000000,"
            f"clock=CP0_Count,interval=start_to_halt,source=UNBOUND"
        ),
    ]
    seq = 0
    tick = 1000
    for rep, order in enumerate(manifest["orders"]):
        for slot, cid in enumerate(order):
            c = manifest["cases"][cid]
            for pos, role in enumerate(manifest["role_orders"][rep][cid]):
                r = c["roles"][role]
                start = tick
                delta = 500 + (10 if role == "case" else 0)
                end = (start + delta) & 0xFFFFFFFF
                tick = end + 100
                vd = r["vd_hex"]
                ah = r["acc_h_hex"]
                am = r["acc_m_hex"]
                al = r["acc_l_hex"]
                vco = r["vco_hex"]
                vcc = r["vcc_hex"]
                vce = r["vce_hex"]
                obs_hash = r["output_fnv1a32"]
                if mutate_unknown and role == "case" and not c["oracle_known"]:
                    vd = "deadbeef" * 4
                    ah = "11112222" * 4
                    am = "33334444" * 4
                    al = "55556666" * 4
                    vco = "abcd"
                    vcc = "1234"
                    vce = "00ff"
                    obs_hash = "cafebabe"
                lines.append(
                    f"T64RSPOP,SAMPLE,seq={seq},rep={rep},slot={slot},case={cid},name={c['name']},"
                    f"role={role},order={pos},retired={c['retired_words']},start={start},end={end},ticks={delta},"
                    f"hash={obs_hash},expected={r['output_fnv1a32']},"
                    f"vd={vd},acc_h={ah},acc_m={am},acc_l={al},vco={vco},vcc={vcc},vce={vce},"
                    f"sp_status=00000003,pc={r['break_pc']:03x},load_ok=1,complete=1,timeout=0"
                )
                seq += 1
    crc = 0
    for line in lines:
        crc = zlib.crc32((line + "\n").encode("ascii"), crc)
    total_rows = len(manifest["cases"]) * manifest["reps"] * 2
    lines.append(f"T64RSPOP,DONE,status=passed,pairs={total_rows // 2},rows={total_rows},crc32={crc:08x}")
    return "\n".join(lines) + "\n"


def make_receipt(manifest):
    return {
        "schema": "t64_rsp_opcode_build_receipt_v1",
        "build_id": "test-build-1",
        "source_commit": "0" * 40,
        "rom_sha256": "1" * 64,
        "elf_sha256": "2" * 64,
        "case_list_sha256": digest(manifest),
    }


def recompute_crc(lines):
    crc = 0
    for line in lines[:-1]:
        crc = zlib.crc32((line + "\n").encode("ascii"), crc)
    parts = lines[-1].split(",")
    parts[-1] = f"crc32={crc:08x}"
    lines[-1] = ",".join(parts)
    return "\n".join(lines) + "\n"


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.manifest, _, _, _ = build_manifest()
        self.receipt = make_receipt(self.manifest)

    def test_accepts_synthetic_capture_with_novel_unknown_opcode_state(self):
        text = synthetic_capture(self.manifest, self.receipt, mutate_unknown=True)
        res = vc.verify(text, self.manifest, self.receipt)
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["cases"], len(self.manifest["cases"]))
        self.assertEqual(res["observed_states"]["vmulq_pos_acc"]["vd"], "deadbeef" * 4)
        self.assertTrue(res["observed_states"]["vmulq_pos_acc"]["deterministic_across_reps"])

    def test_rejects_missing_or_extra_rows(self):
        lines = synthetic_capture(self.manifest, self.receipt).splitlines()
        missing = recompute_crc(lines[:-2] + [lines[-1]])
        with self.assertRaisesRegex(vc.VerifyError, "missing/extra"):
            vc.verify(missing, self.manifest, self.receipt)
        extra = recompute_crc(lines[:-1] + [lines[2], lines[-1]])
        with self.assertRaisesRegex(vc.VerifyError, "missing/extra"):
            vc.verify(extra, self.manifest, self.receipt)

    def test_rejects_bad_crc(self):
        lines = synthetic_capture(self.manifest, self.receipt).splitlines()
        lines[0] = lines[0].replace("t64_rsp_opcode_probe_v1", "t64_rsp_opcode_probe_v2")
        with self.assertRaisesRegex(vc.VerifyError, "ROM/schema|CRC32"):
            vc.verify("\n".join(lines) + "\n", self.manifest, self.receipt)

    def test_rejects_known_oracle_state_mismatch(self):
        lines = synthetic_capture(self.manifest, self.receipt).splitlines()
        # Find a ref_vand case line and corrupt its vd
        for i, line in enumerate(lines):
            if "name=ref_vand,role=case," in line:
                idx = line.index("vd=") + 3
                lines[i] = line[:idx] + ("0" * 32) + line[idx + 32:]
                break
        with self.assertRaisesRegex(vc.VerifyError, "known-oracle vd mismatch"):
            vc.verify(recompute_crc(lines), self.manifest, self.receipt)

    def test_rejects_null_hash_mismatch(self):
        lines = synthetic_capture(self.manifest, self.receipt).splitlines()
        for i, line in enumerate(lines):
            if "role=null," in line:
                idx = line.index("hash=") + 5
                lines[i] = line[:idx] + "00000000" + line[idx + 8:]
                break
        with self.assertRaisesRegex(vc.VerifyError, "output hash mismatch"):
            vc.verify(recompute_crc(lines), self.manifest, self.receipt)

    def test_rejects_reordered_rows(self):
        lines = synthetic_capture(self.manifest, self.receipt).splitlines()
        lines[2], lines[3] = lines[3], lines[2]
        with self.assertRaisesRegex(vc.VerifyError, "reordered case/role/sequence rows"):
            vc.verify(recompute_crc(lines), self.manifest, self.receipt)


if __name__ == "__main__":
    unittest.main()
