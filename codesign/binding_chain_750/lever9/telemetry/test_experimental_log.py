import struct
import unittest
import experimental_log

class ExperimentalLog(unittest.TestCase):
    def test_exported_record_and_loss(self):
        row = struct.pack('>8I', 0, 123, 16, 1 | (1 << 4) | (2 << 7), 5, 6, 7, 0).hex()
        header = 'L9PART,experimental=1,main=1,main_lost=0,irq=0,irq_lost=0\n'
        record = 'L9RAW,part=0,i=0,' + row + '\n'
        self.assertEqual(experimental_log.decode(header + record, 'A')['main'][0]['event'], 'issue')
        for text in (header, header + record + record, header.replace('main_lost=0', 'main_lost=1') + record):
            with self.assertRaises(ValueError): experimental_log.decode(text, 'A')
