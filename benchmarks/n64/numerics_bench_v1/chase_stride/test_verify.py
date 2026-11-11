import unittest,zlib
from verify import verify,first_random


def capture():
    lines=[b'T64STRIDE,START,reps=7,nodes=1024,strides=64:4\n']
    for i in range(56):
        m=i%8; first=first_random() if m&1 else 0
        lines.append(f'T64STRIDE,SAMPLE,seq={i},rep={i//8},mode={m},start=4294967290,end=10,first={first},last={first},ok=1\n'.encode())
    b=b''.join(lines);return b+f'T64STRIDE,DONE,rows=56,errors=0,crc32={zlib.crc32(b):08x}\n'.encode()


class TestVerify(unittest.TestCase):
    def test_wrap(self):self.assertEqual(verify(capture())['median_count_by_mode']['0'],16)
    def test_corruption(self):
        for b in (capture()[:-1],capture().replace(b'ok=1',b'ok=0',1)):
            with self.assertRaises(ValueError):verify(b)


if __name__=='__main__':unittest.main()
