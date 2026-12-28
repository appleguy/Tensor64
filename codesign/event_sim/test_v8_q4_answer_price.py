"""Exercise the ordinary SD whole-band receipt through the shared scorer."""
import unittest

from scripts.test_tinybrain_answer import receipt
from scripts.tinybrain_answer_log import verify_q4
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
