import unittest
import zlib
from verify import verify


def log():
    lines=[b'T64QUEUE,START,reps=31\n']
    for i in range(31):
        lines.append(f'T64QUEUE,SAMPLE,rep={i},t0=4294967290,t1=5,t2=10,t3=11,t4=15,t5=30,busy1=1,full1=0,busy2=1,full2=1,polls=2,ok=1\n'.encode())
    return b''.join(lines)+f'T64QUEUE,DONE,samples=31,errors=0,crc32={zlib.crc32(b"".join(lines)):08x}\n'.encode()


class VerifyTest(unittest.TestCase):
    def test_wrap(self):
        result=verify(log()); self.assertEqual(result['full_after_second'],31); self.assertEqual(result['samples'][0]['issue1'],11)
    def test_reject(self):
        raw=log()
        for bad in (raw.replace(b'ok=1',b'ok=0',1),raw.replace(b'rep=0,',b'rep=1,',1),raw[:-1]):
            with self.assertRaises(ValueError): verify(bad)


if __name__=='__main__': unittest.main()
