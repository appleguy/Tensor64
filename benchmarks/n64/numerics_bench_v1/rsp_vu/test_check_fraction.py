import unittest
from check_fraction import OPS, check, model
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
        product=453*889*2
        self.assertEqual(int(model('vmulu',False)[:4],16),(product+0x8000)>>16)
        self.assertEqual(int(model('vmacf',False)[:4],16),(product*121)>>16)
        self.assertEqual(int(model('vmacu',False)[:4],16),(product*121)>>16)
    def test_wrong_values_valid_crc(self):
        bad=re_crc(valid_capture().replace(model('vmacf',False).encode(),b'0'*352))
        with self.assertRaisesRegex(ValueError,'fractional mismatch'): check(bad)
    def test_invalid_op(self):
        with self.assertRaises(ValueError): model('vmudh',False)


if __name__=='__main__': unittest.main()
