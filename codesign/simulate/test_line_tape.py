"""Hand-worked tapes through the exact cache replay."""
import struct
import tempfile
import unittest
from pathlib import Path

import line_tape as lt

code = lambda line, busy=0, interrupt=0: line | busy << 28 | interrupt << 27
read = lambda line, busy=0: 1 << 30 | line | busy << 28
write = lambda line, busy=0: 2 << 30 | line | busy << 28
idle = lambda events: 3 << 30 | events
token = lambda index: 3 << 30 | 2 << 27 | index


class LineTape(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.tape = Path(folder.name) / "tape"

    def parts(self, *words, rows=()):
        self.tape.write_bytes(struct.pack(f"<{len(words)}I", *words))
        return lt.replay(self.tape, rows)["parts"]

    def test_lines_16_kb_apart_evict_each_other_until_one_moves(self):
        words = [code(1), code(513)] * 10
        self.assertEqual(sum(self.parts(*words)[0]["work"]["code"]), 20)
        self.assertEqual(sum(self.parts(*words, rows=[(513 * 32, 514 * 32, 514 * 32)])[0]["work"]["code"]), 2)

    def test_dirty_victims_are_written_back_once(self):
        part = self.parts(write(3), read(3 + 512, busy=2), read(3))[0]["work"]
        self.assertEqual((part["data"], part["writeback"]), ([2, 0, 1, 0], [0, 0, 1, 0]))

    def test_refills_in_a_wait_turn_or_interrupt_are_kept_apart(self):
        part = self.parts(code(1), code(2), idle(1), code(3, interrupt=1))[0]
        self.assertEqual([sum(part[name]["code"]) for name in ("work", "wait", "interrupt")], [1, 1, 1])

    def test_cache_survives_from_token_to_token(self):
        parts = self.parts(code(1), token(0), code(1), token(1), code(2))
        self.assertEqual([sum(part["work"]["code"]) for part in parts], [1, 0, 1])

    def test_price_charges_work_and_interrupts_but_not_waits(self):
        table = {f"{key}.{busy}": dict(lo_ns=1e6, ns=2e6, hi_ns=3e6) for key in lt.KINDS.values() for busy in lt.BUSY}
        part = self.parts(code(1), code(2), idle(1), code(3, interrupt=1))[0]
        self.assertEqual(lt.price(part, table), ([2, 4, 6], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
