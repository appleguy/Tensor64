"""A paid list post changes one exclusive foreground interval only."""
import unittest
from dataclasses import replace

from ..v8_native_buffers import Call
from .firmware_list_fee import fixed, tariff


def data():
    row=Call(0,0,204,32,64,"within",((12,100,200,90),(14,91,192,88)))
    clocks={204:[dict(charges=dict(fast=dict(tag_setup=2,sector_set=cost,sd_issue=1)))
                 for cost in (9,11)]}
    return {"p":[row]},{"p":dict(wall_by_order=[500,502])},clocks,{}


class FeeTest(unittest.TestCase):
    def test_rebase(self):
        original=data()
        (parts,control,_,_),budget=tariff(original,4)
        self.assertEqual(budget["p"]["net"],[6,8])
        self.assertEqual(control["p"]["wall_by_order"],[494,494])
        self.assertEqual(parts["p"][0].costs,((6,100,200,90),(6,91,192,88)))
        self.assertEqual(original[1]["p"]["wall_by_order"],[500,502])
        self.assertEqual(tariff(original,20)[1]["p"]["net"],[-10,-8])

    def test_no_double_discount(self):
        src=data()
        src[0]["p"][0]=replace(src[0]["p"][0],costs=((10,100,200,90),(12,91,192,88)))
        with self.assertRaisesRegex(ValueError,"discounted"):
            tariff(src,4)

    def test_budget_does_not_buy_wire(self):
        old=dict(phases={"p":[dict(exposed=50,wire=10)]})
        new=dict(phases={"p":[dict(exposed=45,wire=10)]})
        fixed(old,new,{"p":dict(net=[5])})
        new["phases"]["p"][0]["wire"]=9
        with self.assertRaisesRegex(ValueError,"wire"):
            fixed(old,new,{"p":dict(net=[5])})
