"""Adversarial HOST tests for the read-only stability log verifier."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_stability_capture as v  # noqa: E402
import verify_capture as runner_verifier  # noqa: E402

BUILD_ID = "sco164-rdram-stability-test"
COMMIT = "a" * 40
ROM_SHA = "b" * 64
RECEIPT = {"build_id": BUILD_ID, "source_commit": COMMIT, "rom_sha256": ROM_SHA}


def capture(boot_number=1, mode="flat", legacy_ri_labels=False):
    first = (0xFE000000 + boot_number * 101) & 0xFFFFFFFF
    ticks = [(first + (v.COUNT_HZ * seq // (v.SNAPSHOTS - 1))) & 0xFFFFFFFF
             for seq in range(v.SNAPSHOTS)]
    samples = [[0x16000000 + index for index in range(len(v.WORDS))]
               for _ in range(v.SNAPSHOTS)]

    # Exercise dynamic, single-boot, and between-boot-only classifier paths.
    if mode == "dynamic" and boot_number in (1, 2):
        for seq in range(20, v.SNAPSHOTS):
            samples[seq][27] |= 1 << 16  # RI_REFRESH bit 16, test data only.
    if mode in ("single_boot", "combined") and boot_number == 3:
        for seq in range(12, v.SNAPSHOTS):
            samples[seq][26] ^= 1 << 4
    if mode in ("between_boots", "combined") and boot_number == 3:
        for row in samples:
            row[0] |= 1

    records = [
        "T64RDGEO,START,rom=t64_rdram_state_stability_v1,family=t64_rdram_geometry_probe_v1,usb_log=1",
        f"T64RDGEO,META,schema={v.SCHEMA},build_id={BUILD_ID},source_commit={COMMIT},"
        f"count_hz={v.COUNT_HZ},snapshots={v.SNAPSHOTS},words={len(v.WORDS)},"
        f"duration_ticks={v.COUNT_HZ},memory_size=8388608,expanded=1,cases=0,store_cases=0",
    ]
    for seq, (tick, row) in enumerate(zip(ticks, samples)):
        words = ":".join(f"{word:08x}" for word in row)
        records.append(f"T64RDGEO,SNAP,seq={seq},tick={tick:08x},words={words}")
    for index, (name, addr) in enumerate(v.WORDS):
        capture_name = v.LEGACY_WORD_NAMES.get(index, name) if legacy_ri_labels else name
        summary = []
        by_value = {}
        for tick, row in zip(ticks, samples):
            value = row[index]
            if value not in by_value:
                by_value[value] = [tick, 0]
                summary.append((value, by_value[value]))
            by_value[value][1] += 1
        encoded = "|".join(f"{value:08x}@{first_tick:08x}@{count}"
                            for value, (first_tick, count) in summary)
        records.append(f"T64RDGEO,SUMMARY,word={capture_name},addr={addr:08x},"
                       f"distinct={len(summary)},values={encoded}")
    span = (ticks[-1] - ticks[0]) & 0xFFFFFFFF
    records.append(f"T64RDGEO,DONE,status=passed,snapshots={v.SNAPSHOTS},summary_words={len(v.WORDS)},"
                   f"cases=0,store_cases=0,first_tick={ticks[0]:08x},last_tick={ticks[-1]:08x},span_ticks={span}")
    records.append("T64RDGEO,AUX_IDLE,ready=1,waiting_for_host_reboot=1")
    # The USB logger may prepend a timestamp; the parser must keep the record.
    return [f"2026-10-29T09:00:{i % 60:02d}Z {line}" for i, line in enumerate(records)]


class StabilityCaptureTest(unittest.TestCase):
    def verify(self, lines, boot_id="boot01"):
        return v.verify(lines, RECEIPT, boot_id)

    def test_valid_capture_and_wraparound(self):
        result = self.verify(capture())
        self.assertEqual(result["evidence_class"], "HOST")
        self.assertEqual(result["snapshot_count"], 64)
        self.assertEqual(result["count_span_ticks"], v.COUNT_HZ)
        self.assertEqual(len(result["words"]), 35)
        self.assertEqual(result["words"][26]["word"], "ri_select")
        self.assertEqual(result["words"][27]["word"], "ri_refresh")
        self.assertEqual(result["words"][28]["word"], "ri_latency")
        self.assertEqual(result["words"][29]["word"], "ri_error")

    def test_legacy_sco164_ri_labels_still_parse_at_the_same_addresses(self):
        result = self.verify(capture(legacy_ri_labels=True))
        for index, canonical_name in ((26, "ri_select"), (27, "ri_refresh"),
                                      (28, "ri_latency"), (29, "ri_error")):
            self.assertEqual(result["words"][index]["word"], canonical_name)
            self.assertTrue(result["words"][index]["legacy_label"])
        self.assertEqual(result["words"][27]["addr"], 0xA4700010)

    def test_geometry_runner_verifier_dispatches_stability_receipt(self):
        runner_receipt = {
            "probe_mode": "state_stability_v1",
            "build_id": BUILD_ID,
            "git_commit": COMMIT,
            "rom": {"sha256": ROM_SHA},
        }
        result = runner_verifier.verify_state_stability_capture(capture(), runner_receipt)
        self.assertEqual(result["schema"], v.SCHEMA)
        self.assertEqual(result["evidence_class"], "HOST")

    def test_geometry_runner_verifier_rejects_wrong_mode_or_malformed_log(self):
        runner_receipt = {
            "probe_mode": "matrix",
            "build_id": BUILD_ID,
            "git_commit": COMMIT,
            "rom": {"sha256": ROM_SHA},
        }
        with self.assertRaisesRegex(runner_verifier.VerifyError, "does not identify"):
            runner_verifier.verify_state_stability_capture(capture(), runner_receipt)
        runner_receipt["probe_mode"] = "state_stability_v1"
        malformed = capture()
        malformed[2] = malformed[2].replace("seq=0", "seq=01")
        with self.assertRaises(v.VerifyError):
            runner_verifier.verify_state_stability_capture(malformed, runner_receipt)

    def test_missing_snapshot_rejected(self):
        lines = capture()
        snap_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SNAP," in line)
        del lines[snap_at]
        with self.assertRaisesRegex(v.VerifyError, "record sequence"):
            self.verify(lines)

    def test_duplicated_snapshot_rejected(self):
        lines = capture()
        snap_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SNAP," in line)
        lines[snap_at + 1] = lines[snap_at]
        with self.assertRaisesRegex(v.VerifyError, "sequence mismatch"):
            self.verify(lines)

    def test_reordered_snapshots_rejected(self):
        lines = capture()
        snap_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SNAP," in line)
        lines[snap_at + 10], lines[snap_at + 11] = lines[snap_at + 11], lines[snap_at + 10]
        with self.assertRaisesRegex(v.VerifyError, "sequence mismatch"):
            self.verify(lines)

    def test_malformed_word_count_rejected(self):
        lines = capture()
        snap_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SNAP," in line)
        fields = lines[snap_at].split(",")
        fields[-1] = "words=" + ":".join(fields[-1].split("=", 1)[1].split(":")[:-1])
        lines[snap_at] = ",".join(fields)
        with self.assertRaisesRegex(v.VerifyError, "expected 35 words"):
            self.verify(lines)

    def test_malformed_word_hex_rejected(self):
        lines = capture()
        snap_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SNAP," in line)
        lines[snap_at] = lines[snap_at].replace("16000000", "1600000x", 1)
        with self.assertRaisesRegex(v.VerifyError, "eight lowercase hexadecimal"):
            self.verify(lines)

    def test_malformed_or_inconsistent_summary_rejected(self):
        lines = capture()
        summary_at = next(i for i, line in enumerate(lines) if "T64RDGEO,SUMMARY," in line)
        lines[summary_at] = lines[summary_at].replace("@64", "@63", 1)
        with self.assertRaisesRegex(v.VerifyError, "disagree with SNAP"):
            self.verify(lines)

    def test_three_boot_dynamic_rule_and_exact_transition_fields(self):
        captures = [v.verify(capture(n, "dynamic"), RECEIPT, f"boot0{n}") for n in (1, 2, 3)]
        result = v.classify_three_boots(captures)
        refresh = next(word for word in result["words"] if word["word"] == "ri_refresh")
        dynamic = refresh["bits"][16]
        self.assertEqual(dynamic["classification"], "dynamic")
        self.assertEqual(dynamic["changing_boots"], 2)
        self.assertEqual(len([x for x in dynamic["observed"] if x["first_transition"]]), 2)
        transition = dynamic["observed"][0]["first_transition"]
        self.assertEqual(set(transition), {"before", "after", "before_tick", "after_tick"})

    def test_single_boot_change_and_between_boot_difference_are_unresolved(self):
        captures = [v.verify(capture(n, "combined"), RECEIPT, f"boot0{n}")
                    for n in (1, 2, 3)]
        result = v.classify_three_boots(captures)
        rowpair = next(word for word in result["words"] if word["word"] == "ri_select")
        self.assertEqual(rowpair["bits"][4]["classification"], "unresolved")
        chip0 = next(word for word in result["words"] if word["word"] == "rdram_chip0_reg2")
        self.assertEqual(chip0["bits"][0]["classification"], "unresolved")

    def test_classifier_requires_three_distinct_boot_labels(self):
        captures = [v.verify(capture(), RECEIPT, "boot01") for _ in range(3)]
        with self.assertRaisesRegex(v.VerifyError, "distinct boot labels"):
            v.classify_three_boots(captures)


if __name__ == "__main__":
    unittest.main()
