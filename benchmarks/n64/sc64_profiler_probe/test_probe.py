import unittest
from decode import decode
from decode_multi import decode_multi, parse_tagged

class DecoderTest(unittest.TestCase):
    def test_capture(self):
        meta = 'T64PROF,META,mode=0,len=4096,count=1,status=0,records=1,loss=2,waits=3,failures=1,first_loss=7,last_loss=8\n'
        words = [0xe01,0,0x5678,0x1234,1,2,3,4,10,2,3,4,0x1234,0x1021,0x1000,0]
        rec = 'T64PROF,REC,0,' + ','.join(f'{w:04x}' for w in words) + '\n'
        r = decode(meta + rec + 'T64PROF,DONE\n')[0]
        self.assertEqual((r['sequence'], r['address'], r['bytes'], r['duration_ticks']), (0x12345678, 0x10211234, 4096, 9))
        self.assertEqual((r['wait'], r['failure'], r['write'], r['loss']), (True, True, True, 2))
        with self.assertRaises(ValueError): decode(meta + rec)
        with self.assertRaises(ValueError): decode(meta + 'T64PROF,DONE\n')

    def test_tagged_stream_requires_real_done_and_matching_record_tag(self):
        meta = 'T64PROF,META,tok=0,unit=akey,status=0,records=1,loss=0,waits=0,failures=0\n'
        words = [1, 0, 12, 0, 100, 0, 0, 0, 160, 0, 0, 0, 0x4000, 0x1000, 64, 0]
        rec = 'T64PROF,REC,tok=0,unit=akey,0,' + ','.join(f'{w:04x}' for w in words) + '\n'
        done = 'T64PROF,DONE\n'
        self.assertEqual(decode_multi(meta + rec + done)[0]['tag'], {'tok': '0', 'unit': 'akey'})
        for malformed in (meta + rec, meta + rec + done.rstrip(), meta + rec + done + done,
                          meta + done + rec, meta + rec.replace('unit=akey', 'unit=avalue') + done,
                          meta.replace('records=1', 'records=0') + rec + done,
                          meta.replace('status=0', 'status=2') + rec + done,
                          meta + rec + 'T64PROF,SUMMARY,armed=0\n' + done):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                decode_multi(malformed)

    def test_zero_record_unit_remains_distinct_from_missing_unit(self):
        capture = ('T64PROF,META,tok=0,unit=norm,status=0,records=0,loss=0,waits=0,failures=0\n'
                   'T64PROF,SUMMARY,armed=1,skipped=0\nT64PROF,DONE\n')
        parsed = parse_tagged(capture, require_summary=True)
        self.assertEqual(len(parsed.samples), 1)
        self.assertFalse(parsed.windows)

    def test_lossless_4k_summary(self):
        meta = ('T64PROF,META,mode=0,len=4096,count=1,status=0,records=1,'
                'loss=0,waits=0,failures=0,first_loss=0,last_loss=0\n')
        words = [2, 0, 8, 0, 0x1234, 1, 0, 0, 0x2345, 1, 0, 0,
                 0, 0x1021, 4096, 0]
        rec = 'T64PROF,REC,0,' + ','.join(f'{w:04x}' for w in words) + '\n'
        capture = meta + rec + 'T64PROF,DONE\n'
        decoded = decode(capture)[0]
        self.assertEqual(decoded['schema'], 'sc64_profiler_summary_v2')
        self.assertEqual((decoded['window_count'], decoded['bytes'], decoded['loss']),
                         (8, 4096, 0))
        self.assertNotIn('sequence', decoded)
        with self.assertRaises(ValueError):
            decode(capture.replace('loss=0', 'loss=1', 1))
        with self.assertRaises(ValueError):
            decode(capture.replace('REC,0,0002,0000,0008', 'REC,0,0002,0000,0000'))

if __name__ == '__main__': unittest.main()
