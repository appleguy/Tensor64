import unittest
import zlib
from cases import cases
from verify import control_output, verify


def capture():
    cs=cases()
    lines=[f'T64VU,START,cases={len(cs)},reps=7,words=128,oracle=none\n'.encode()]
    for rep in range(7):
        for i,c in enumerate(cs):
            for role in range(2):
                out=control_output() if role else '0'*352
                lines.append(f'T64VU,SAMPLE,rep={rep},id={i},name={c.name},role={role},start=4294967290,end=10,status=3,pc=338,out={out}\n'.encode())
    body=b''.join(lines)
    return body+f'T64VU,DONE,rows={len(cs)*14},errors=0,crc32={zlib.crc32(body):08x}\n'.encode()


def re_crc(data):
    body=data[:data.rfind(b'T64VU,DONE,')]
    return body+f'T64VU,DONE,rows={len(cases())*14},errors=0,crc32={zlib.crc32(body):08x}\n'.encode()


class VerifyTest(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(verify(capture())['samples'],406)
    def test_corruption_and_control(self):
        raw=capture()
        for bad in (raw[:-1],raw.replace(b'pc=338',b'pc=339',1),re_crc(raw.replace(control_output().encode(),b'0'*352,1)),re_crc(raw.replace(b'role=0',b'role=1',1))):
            with self.assertRaises(ValueError): verify(bad)


if __name__ == '__main__': unittest.main()
