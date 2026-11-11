import unittest
import zlib
from verify import verify


def log():
    lines=[b'T64CONTEND,START,reps=7,pi_bytes=65536,sp_bytes=4096\n']
    for seq in range(21):
        mode=seq%3
        lines.append(f'T64CONTEND,SAMPLE,seq={seq},rep={seq//3},mode={mode},p0=4294967290,p1=5,s0={4294967292 if mode else 0},s1={2 if mode else 0},transfers={2 if mode else 0},busy=1,ok=1\n'.encode())
    return b''.join(lines)+f'T64CONTEND,DONE,samples=21,errors=0,crc32={zlib.crc32(b"".join(lines)):08x}\n'.encode()


class VerifyTest(unittest.TestCase):
    def test_wrap(self): self.assertEqual(verify(log())['pi_median_count_by_mode']['0'],11)
    def test_interval_outside_pi_with_valid_crc(self):
        data=log().replace(b's0=4294967292,s1=2', b's0=4294967292,s1=20', 1)
        body=data[:data.rfind(b'T64CONTEND,DONE,')]
        data=body+f'T64CONTEND,DONE,samples=21,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()
        with self.assertRaisesRegex(ValueError, 'outside PI observation'): verify(data)

    def test_invalid(self):
        b=log()
        for x in (b.replace(b'busy=1',b'busy=0',1),b.replace(b'seq=0',b'seq=1',1),b[:-1]):
            with self.assertRaises(ValueError): verify(x)


if __name__=='__main__': unittest.main()
