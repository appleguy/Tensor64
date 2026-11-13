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

    def test_identity_binding(self):
        ident = 'a' * 64
        log = 'L9IDENT,id=' + ident + ',arm=A,mode=stamp\nL9PART,experimental=1,main=0,main_lost=0,irq=0,irq_lost=0\n'
        self.assertEqual(experimental_log.decode(log, 'A', ident, 'stamp')['main'], [])
        with self.assertRaises(ValueError): experimental_log.decode(log, 'A', 'b' * 64, 'stamp')
        with self.assertRaises(ValueError): experimental_log.decode(log + log, 'A', ident, 'stamp')

    def test_repeated_eligible_and_irq_done(self):
        def row(seq, event):
            return struct.pack('>8I', seq, 100 + seq, 16,
                               1 | (1 << 4) | (event << 7), 5, 6, 7, 0).hex()
        h = 'L9PART,experimental=1,main=2,main_lost=0,irq=1,irq_lost=0\n'
        log = h + ''.join('L9RAW,part=0,i=%d,%s\n' % (i, row(i, 1)) for i in range(2))
        log += 'L9RAW,part=1,i=0,' + row(0, 3) + '\n'
        data = experimental_log.decode(log, 'A')
        self.assertEqual([x['event'] for x in data['main']], ['eligible', 'eligible'])
        self.assertEqual(data['irq'][0]['event'], 'done')
