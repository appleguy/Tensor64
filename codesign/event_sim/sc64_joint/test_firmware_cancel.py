"""Rejected job contents and stale HEAD values are not permission to read."""
import unittest

from .firmware_cancel import validate


def sample(kind,st=0x40000001):
    return dict(case=kind,kind=kind,sectors=25,status=st,observed=905,
                inject=200,polls=1,stores_at=6376,acks_at=6379,
                acks=6380,stores=6376,fill=3,state=8)


class CancellationTest(unittest.TestCase):
    def test_partial(self):
        r=sample(4)
        validate(r,4)
        self.assertEqual((r["event"],r["discarded"]),("nmi_partial",4))
        with self.assertRaisesRegex(ValueError,"collector"):
            validate(dict(sample(4),acks=6384),4)

    def test_complete_before_reset(self):
        r=dict(sample(9,0x00010001),stores_at=6400,acks_at=6400,stores=6400,acks=6400)
        validate(r,9)
        self.assertEqual(r["head"],1)
        with self.assertRaisesRegex(ValueError,"enabled"):
            validate(dict(r,status=0x80010001),9)

    def test_timeout_is_not_crc(self):
        validate(sample(2,0xef000001),2)
        with self.assertRaisesRegex(ValueError,"fault|failed"):
            validate(sample(2,0xdf000001),2)
        with self.assertRaisesRegex(ValueError,"failed"):
            validate(sample(0,0xdf010001),0)

    def test_busy_is_not_idle(self):
        with self.assertRaisesRegex(ValueError,"unsettled"):
            validate(sample(8,0x8001),8)
