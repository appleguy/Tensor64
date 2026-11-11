import unittest
from check_vmulf import check, model
from test_verify import capture, re_crc


def valid_capture():
    lines=capture().splitlines(keepends=True)
    for i,line in enumerate(lines):
        if b'name=vmulf_e0_stream,role=0,' in line:
            lines[i]=line.replace(b'out='+b'0'*352,b'out='+model(False).encode())
        if b'name=vmulf_e0_dependent,role=0,' in line:
            lines[i]=line.replace(b'out='+b'0'*352,b'out='+model(True).encode())
    return re_crc(b''.join(lines))


class ModelTest(unittest.TestCase):
    def test_capture(self): self.assertEqual(check(valid_capture()),14)
    def test_wrong_values_valid_crc(self):
        bad=re_crc(valid_capture().replace(model(False).encode(), b'0'*352))
        with self.assertRaisesRegex(ValueError,'VMULF mismatch'): check(bad)
    def test_known_first_lane(self):
        # v1 lane 0 = 453; v2 lane 0 = 889, rounded fractional result 12.
        self.assertEqual(model(False)[:4], '000c')


if __name__=='__main__': unittest.main()
