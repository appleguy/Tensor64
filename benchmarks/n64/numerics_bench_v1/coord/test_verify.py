import unittest
from verify import verify


def log():
    lines = ['T64COORD,BOOT', 'T64COORD,LOADED', 'T64COORD,START,reps=31,polls=256,usb=1,emu=0']
    for i in range(31):
        lines.append(f'T64COORD,SAMPLE,rep={i},baseline=4294967290:5,launch=10:40,signal=10:50,poll=10:90,empty=10:20,status=899,ok=1')
    lines.append('T64COORD,DONE,errors=0')
    return ('\n'.join(lines)+'\n').encode()


class VerifyTest(unittest.TestCase):
    def test_wrap(self):
        x=verify(log())
        self.assertEqual(x['launch_minus_baseline']['median'],19)
        self.assertEqual(x['signal_minus_baseline']['median'],29)
        self.assertEqual(x['poll_minus_empty']['median'],70)

    def test_bad_status_order_or_done(self):
        raw=log()
        for b in (raw.replace(b'status=899',b'status=3',1),
                  raw.replace(b'rep=0,',b'rep=1,',1),
                  raw.replace(b'errors=0',b'errors=1'),
                  raw.replace(b'T64COORD,SAMPLE',b'CORRUPT,SAMPLE',1)):
            with self.assertRaises(ValueError): verify(b)


if __name__ == '__main__': unittest.main()
