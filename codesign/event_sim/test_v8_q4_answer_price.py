"""Exercise the ordinary SD whole-band receipt through the shared scorer."""
import unittest

from scripts.test_tinybrain_answer import receipt
from scripts.tinybrain_answer_log import verify_overlap, verify_q4, verify_serial
from .test_v6_answer_price import panel
from .v6_stream_price import PINS
from .v8_q4_answer_price import compare


class WholeBandPair(unittest.TestCase):
    def test_matched_callback_partition_and_idle(self):
        target = "tinybrain-answer-q4"
        rows = [line.replace("TBA,", "TBAQ,").replace("tbans28", "tbaq28") for line in receipt()]
        whole = dict(panel(), target=target, state=target, action="capture",
                     rom_zhash=PINS[target], terminal=rows[-1], result=verify_q4(rows))
        idle = dict(target="idle", action="restore", status="complete", evidence="physical-capture",
                    terminal="SAVE_DMA_COMPLETE,DONE", result={"idle": True},
                    readback_verified=True, sram_before="a", sram_after="a")
        result = compare(panel(), whole, idle)
        self.assertEqual(result["metrics"]["same_callback_totals"], 1)
        self.assertEqual(result["metrics"]["outside_read_saved_s"], 0)
        self.assertEqual(result["metrics"]["matching_ids"], 4)
        with self.assertRaisesRegex(ValueError, "verified idle"):
            compare(panel(), whole, dict(idle, sram_before="b"))
        with self.assertRaisesRegex(ValueError, "archived path"):
            compare(panel((7,), (b"",)), whole, idle)

    def test_r3_receipt_and_matched_overlap_entry(self):
        from .v8_q4_answer_price import compare_overlap, compare_serial

        q4 = "tinybrain-answer-q4"
        target = "tinybrain-answer-overlap"
        q4_lines = [r.replace("TBA,", "TBAQ,").replace("tbans28", "tbaq28") for r in receipt()]
        control = dict(panel(), target=q4, state=q4, rom_zhash=PINS[q4],
                       result=verify_q4(q4_lines))
        lines = [r.replace("TBA,", "TBAO,").replace("tbans28", "tbao28") for r in receipt()]
        meters = control["result"]["phases"]
        phases = [meters[key] for key in ("init", "prefill", "decode", "piece")]
        calls = sum(row["calls"] for row in phases)
        sectors = sum(row["sectors"] for row in phases)
        lines[-1:-1] = [
            "TBAO,MAP,scratch=0x02000000,page=131072,guard=512,max=254,enabled=1",
            "TBAO,CONFIG,rom=0x00000000,dd=0x00000000,isv=0x00000000",
            f"TBAO,IO,model={calls},sectors={sectors},sdk={calls-1},sdk_sectors={sectors-2},"
            "sd=1,sd_sectors=2,pi=1,pi_bytes=1024",
            "TBAO,EDGE,kind=local,offers=0,sd=0,pi=0",
            "TBAO,EDGE,kind=matrix,offers=0,sd=0,pi=0",
            "TBAO,EDGE,kind=expert,offers=1,sd=1,pi=1",
            "TBAO,WAIT,sd_polls=2,pi_polls=1,work=3,tail=4,drain=5",
            "TBAO,IDLE,checked=1,boot=0x03071240,terminal=0x03071240,guards=1,idle=1,error=0,denied=0",
        ]
        raw = "\n".join(lines)
        observed = verify_overlap(lines)
        candidate = dict(panel(), target=target, state=target, action="capture",
                         rom_zhash=PINS[target], terminal=lines[-1], result=observed)
        idle = dict(target="idle", action="restore", status="complete", evidence="physical-capture",
                    terminal="SAVE_DMA_COMPLETE,DONE", result={"idle": True},
                    readback_verified=True, sram_before="a", sram_after="a")
        result = compare_overlap(control, candidate, idle)
        self.assertEqual(result["metrics"]["same_callback_totals"], 1)
        self.assertEqual(result["metrics"]["edge_expert_pi"], 1)
        self.assertEqual(result["metrics"]["candidate_pi_bytes"], 1024)
        self.assertEqual(result["metrics"]["total_saved_s"], 0)
        self.assertNotIn("geometry_matched_s", result["metrics"])
        for good, bad in (("idle=1,error=0", "idle=0,error=0"),
                          ("guards=1", "guards=0"), ("isv=0x00000000", "isv=0x00000001"),
                          ("pi_bytes=1024", "pi_bytes=1023"),
                          ("drain=5", "drain=9999"), ("restored=1", "restored=0")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_overlap(raw.replace(good, bad, 1).splitlines())
        with self.assertRaises(ValueError):
            compare_overlap(control, candidate, dict(idle, readback_verified=False))
        bad_idle = dict(observed["overlap"]["idle"], guards=0)
        bad_result = dict(observed, overlap=dict(observed["overlap"], idle=bad_idle))
        with self.assertRaisesRegex(ValueError, "failed teardown"):
            compare_overlap(control, dict(candidate, result=bad_result), idle)

        serial_target = "tinybrain-answer-serial"
        serial_raw = raw.replace("TBAO,", "TBAZ,").replace("tbao28", "tbaz28")
        with self.assertRaisesRegex(ValueError, "unexpected asynchronous progress"):
            verify_serial(serial_raw.splitlines())
        serial_lines = serial_raw.replace("sd_polls=2,pi_polls=1,work=3,tail=4",
                                          "sd_polls=0,pi_polls=0,work=0,tail=0").splitlines()
        serial = dict(candidate, target=serial_target, state=serial_target,
                      rom_zhash=PINS[serial_target], terminal=serial_lines[-1],
                      result=verify_serial(serial_lines))
        triplet = compare_serial(control, serial, idle, candidate, idle)
        self.assertEqual(triplet["metrics"]["scheduling_total_saved_s"], 0)
        self.assertEqual(triplet["serial_transport"]["waits"]["work"], 0)
        other_lines = [r.replace("kind=expert,offers=1", "kind=expert,offers=2")
                       for r in serial_lines]
        with self.assertRaisesRegex(ValueError, "staging differ in edges"):
            compare_serial(control, dict(serial, result=verify_serial(other_lines)), idle,
                           candidate, idle)
