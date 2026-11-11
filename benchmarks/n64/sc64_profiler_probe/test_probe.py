import unittest
from decode import decode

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

if __name__ == '__main__': unittest.main()
