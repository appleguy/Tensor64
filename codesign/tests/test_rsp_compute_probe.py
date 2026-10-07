from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_ASM = ROOT / "benchmarks/n64/rsp/rsp_gemv_i4v.S"
PROBE_ASM = ROOT / "benchmarks/n64/rsp/rsp_gemv_i4v_probe.S"


def body_between(text: str, start: str, end: str) -> list[str]:
    body = text.split(start, 1)[1].split(end, 1)[0]
    rows = []
    for raw in body.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.endswith(":"):
            continue
        rows.append(re.sub(r"(?:\.Lv_block|\.Probe_block)", ".Lv_block", line))
    return rows


class RspComputeProbeTests(unittest.TestCase):
    def test_probe_inner_vector_loop_matches_production(self):
        production_text = PRODUCTION_ASM.read_text()
        probe_text = PROBE_ASM.read_text()
        production = body_between(
            production_text,
            ".Lv_block:\n",
            "\n\n    move s0, s2",
        )
        probe = body_between(
            probe_text,
            ".Probe_block:\n",
            "\n    addiu s6, -1",
        )
        self.assertEqual(probe, production)

    def test_probe_compute_body_has_no_dma_calls(self):
        text = PROBE_ASM.read_text()
        body = text.split("GemvProbeCmd_Compute:", 1)[1].split(
            "GemvProbeCmd_Store:", 1
        )[0]
        for token in ("DMAIn", "DMAOut", "DMAWait"):
            self.assertNotIn(token, body)

    def test_probe_compute_masks_rspq_command_header_from_first_argument(self):
        text = PROBE_ASM.read_text()
        body = text.split("GemvProbeCmd_Compute:", 1)[1].split(
            ".Probe_repeat:", 1
        )[0]
        self.assertIn("andi s6, a0, 0xFFFF", body)
        self.assertNotIn("move s6, a0", body)


if __name__ == "__main__":
    unittest.main()
