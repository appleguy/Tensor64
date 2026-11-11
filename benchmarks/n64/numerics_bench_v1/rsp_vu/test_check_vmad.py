import unittest
from check_vmad import OPS, check, model
from test_verify import capture, re_crc


def valid_capture():
    lines=capture().splitlines(keepends=True)
    for i,line in enumerate(lines):
        for op in OPS:
            for dep in (False,True):
                name=f'name={op}_e0_{"dependent" if dep else "stream"},role=0,'.encode()
                if name in line: lines[i]=line.replace(b'out='+b'0'*352,b'out='+model(op,dep).encode())
    return re_crc(b''.join(lines))


class ModelTest(unittest.TestCase):
    def test_capture(self): self.assertEqual(check(valid_capture()),42)
    def test_known_lane(self):
        # v4 is last written on iteration 121 of the eight-register stream.
        product=453*889
        self.assertEqual(int(model('vmadl',False)[:4],16),((product>>16)*121)&65535)
        self.assertEqual(int(model('vmadm',False)[:4],16),(product*121)>>16)
        self.assertEqual(int(model('vmadn',False)[:4],16),(product*121)&65535)
    def test_wrong_values_valid_crc(self):
        bad=re_crc(valid_capture().replace(model('vmadm',False).encode(),b'0'*352))
        with self.assertRaisesRegex(ValueError,'VMAD mismatch'): check(bad)
    def test_invalid_op(self):
        with self.assertRaises(ValueError): model('vmudh',False)


if __name__=='__main__': unittest.main()
