"""Unit tests for Windows hybrid processor topology record parsing."""
import struct
import unittest

from experiments.t64_quality.w680_core_affinity import parse_processor_core_records


def processor_core_record(efficiency_class: int, mask: int, group: int = 0) -> bytes:
    record = bytearray(48)
    struct.pack_into("<II", record, 0, 0, len(record))
    record[9] = efficiency_class
    struct.pack_into("<H", record, 30, 1)
    struct.pack_into("<QH", record, 32, mask, group)
    return bytes(record)


class ProcessorTopologyTests(unittest.TestCase):
    def test_get_logical_processor_information_ex_efficiency_classes(self):
        records = processor_core_record(1, 0x0000FFFF) + processor_core_record(0, 0x00FF0000)
        self.assertEqual(
            parse_processor_core_records(records),
            {0: tuple(range(16, 24)), 1: tuple(range(16))},
        )

    def test_processor_group_is_preserved(self):
        self.assertEqual(
            parse_processor_core_records(processor_core_record(2, 0b11, group=1)),
            {2: (64, 65)},
        )

    def test_rejects_truncated_record(self):
        with self.assertRaisesRegex(ValueError, "record header"):
            parse_processor_core_records(b"\x00\x00")


if __name__ == "__main__":
    unittest.main()
