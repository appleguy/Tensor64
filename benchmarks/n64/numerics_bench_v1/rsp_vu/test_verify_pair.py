import unittest
import zlib
from pair_cases import cases
from check_function import fixture
from images import image
from oracle import execute
from verify_pair import verify


def capture():
    cs=cases(); lines=[f'T64VU,START,cases={len(cs)},reps=7,words=128,oracle=none\n'.encode()]
    for rep in range(7):
        for i,c in enumerate(cs):
            for role,body in enumerate((c.body,c.control)):
                d=execute(image(body),fixture()).dmem; out=(d[0x400:0x480]+d[0x500:0x530]).hex()
                lines.append(f'T64VU,SAMPLE,rep={rep},id={i},name={c.name},role={role},start=4294967290,end=10,status=3,pc=338,out={out}\n'.encode())
    body=b''.join(lines)
    return body+f'T64VU,DONE,rows={len(cs)*14},errors=0,crc32={zlib.crc32(body):08x}\n'.encode()


class GapVerifyTest(unittest.TestCase):
    def test_valid(self): self.assertEqual(verify(capture())['samples'],84)
    def test_invalid(self):
        raw=capture(); body=raw[:raw.rfind(b'T64VU,DONE,')].replace(b'pc=338',b'pc=339',1)
        bad=body+f'T64VU,DONE,rows=84,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()
        with self.assertRaises(ValueError): verify(bad)


if __name__=='__main__': unittest.main()
