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

    def test_epoch_export_and_fail_closed(self):
        ident = 'a' * 64
        header = 'L9IDENT,id=' + ident + ',arm=A,mode=stamp\n'
        header += 'L9PART,experimental=1,clock=epoch,main=2,main_lost=0,irq=0,irq_lost=0\n'
        anchors = ''.join('L9ANCH,i=%d,hi=%08x,lo=%08x\n' % (i, (i * 50000000) >> 32, (i * 50000000) & 0xffffffff) for i in range(128))
        def row(seq, absolute, token):
            return 'L9RAW,part=0,i=%d,%s\n' % (seq, struct.pack('>8I', seq, absolute & 0xffffffff, token, 1 | (1 << 4) | (2 << 7), 5, 6, 7, absolute >> 32).hex())
        records = row(0, 800000000, 16) + row(1, 5600000000, 112)
        parsed = experimental_log.decode(header + anchors + records, 'A', ident, 'stamp')
        self.assertEqual([r['epoch_tick'] for r in parsed['main']], [800000000, 5600000000])
        self.assertTrue(parsed['epoch_unverified'])
        with self.assertRaises(ValueError): experimental_log.decode(header + anchors + records, 'A', require_chronology=True)
        for bad in (header + records, header + anchors + records + anchors,
                    header + anchors.replace('i=50,', 'i=49,') + records,
                    header + anchors + row(0, 5600000000, 16) + row(1, 800000000, 112)):
            with self.assertRaises(ValueError): experimental_log.decode(bad, 'A')
        zero_anchors = ''.join('L9ANCH,i=%d,hi=00000000,lo=00000000\n' % i for i in range(128))
        with self.assertRaises(ValueError): experimental_log.decode(header + zero_anchors + records, 'A')
        null_header = header.replace('mode=stamp', 'mode=null').replace('main=2', 'main=0')
        null_anchors = ''.join('L9ANCH,i=%d,hi=00000000,lo=00000000\n' % i for i in range(128))
        self.assertEqual(len(experimental_log.decode(null_header + null_anchors, 'A')['anchors']), 128)
        with self.assertRaises(ValueError): experimental_log.decode(null_header + anchors, 'A')
