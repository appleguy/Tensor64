import unittest
from verify_irq import verify_irq


def log():
    return ''.join(f'T64IRQ,SAMPLE,rep={i},start=4294967290,end=5,ready=1,seen=1,halted=1\n' for i in range(31)).encode()


class VerifyIRQTest(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(verify_irq(log())['median'], 11)

    def test_reject_failure_and_missing(self):
        for data in (log().replace(b'seen=1',b'seen=0',1), log().replace(b'rep=0,',b'rep=1,',1), log().replace(b'T64IRQ,',b'LOST,',1)):
            with self.assertRaises(ValueError): verify_irq(data)


if __name__ == '__main__': unittest.main()
