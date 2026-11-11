import unittest
from cases import cases
from check_function import SUPPORTED, check, expected_output
from test_verify import capture, re_crc


def supported_capture():
    lines = capture().splitlines(keepends=True)
    cs=cases()
    for j,line in enumerate(lines):
        if not line.startswith(b'T64VU,SAMPLE,'): continue
        fields=dict(field.split(b'=',1) for field in line.strip().split(b',')[2:])
        i,role=int(fields[b'id']),int(fields[b'role'])
        if role==0 and cs[i].name.split('_',1)[0] in SUPPORTED:
            lines[j]=line.replace(b'out='+b'0'*352,b'out='+expected_output(cs[i]).encode())
    return re_crc(b''.join(lines))


class CheckTest(unittest.TestCase):
    def test_supported(self):
        result=check(supported_capture())
        self.assertEqual(result['checked_rows'],49)
        self.assertEqual(len(result['unsupported_cases']),22)
    def test_arithmetic_corruption_with_valid_crc(self):
        raw=supported_capture()
        c=next(x for x in cases() if x.name=='vmudh_e0_stream')
        raw=re_crc(raw.replace(expected_output(c).encode(),b'0'*352))
        with self.assertRaisesRegex(ValueError,'arithmetic mismatch'): check(raw)


if __name__ == '__main__': unittest.main()
