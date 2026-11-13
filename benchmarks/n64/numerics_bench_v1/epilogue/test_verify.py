import unittest
import zlib
from verify import SCALES, expected_hashes, verify
class VerifyTest(unittest.TestCase):
    def test_good_and_corruption(self):
        data=b'T64EPI,START,n=128,loops=64,reps=21,scales=3,usb=1,emu=0\n'
        for scale in SCALES:
            h=':'.join(f'{x:08x}' for x in expected_hashes(scale))
            data+=b''.join(f'T64EPI,SAMPLE,scale={scale},rep={i},t=10:20:30:40,h={h}\n'.encode() for i in range(21))
        data+=f'T64EPI,DONE,errors=0,crc32={zlib.crc32(data):08x}\n'.encode()
        self.assertEqual(verify(data)['1259513']['control_subtracted']['fixed_to_float']['median'],30)
        for bad in (data[:-1],data.replace(b'rep=5,',b'rep=6,'),data.replace(b't=10:',b't=11:',1)):
            with self.assertRaises(ValueError): verify(bad)
        # A valid CRC alone cannot bless incorrect output, timing or ordering.
        body = data[:data.index(b'T64EPI,DONE,')]
        for forged in (body.replace(b'usb=1',b'usb=0',1),
                       body.replace(b'rep=5,',b'rep=6,',1),
                       body.replace(b't=10:',b't=0:',1),
                       body.replace(h.encode()[:8],b'00000000',1)):
            transcript=forged+f'T64EPI,DONE,errors=0,crc32={zlib.crc32(forged):08x}\n'.encode()
            with self.assertRaises(ValueError): verify(transcript)
if __name__=='__main__': unittest.main()
