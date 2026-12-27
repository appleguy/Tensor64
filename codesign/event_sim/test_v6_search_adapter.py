import unittest

from .v6_schedule import K144, Service
from .v6_search_adapter import Model, SHARED, STORAGE
from .v6_trace import Prediction
from .v6_window import ATTENTION, END, PI_PAGE_BYTES, fragments, ring_cuts


def model(**kw):
    s = Service("resident1", tuple(1000*n for n in K144)*4, (100,)*40,
                (60000,)*112, (71000,)*4, (1600,)*7, {}, 150, 50)
    pi = dict(slope=.913, launch=74, after_length=4, join=38)
    prompts = [[Prediction(index, index+1, (tuple(range(k, k+4)),)*12)
                for index in (0, 1, 2)] for k in (0, 4, 8)]
    return Model(prompts, [s], {s.name:pi}, **kw)


class AdapterTest(unittest.TestCase):
    def test_attention_offsets_page_limits_two_buffers(self):
        address = ATTENTION
        for i in range(12):
            for _, parts in fragments(i):
                self.assertEqual(sum(n for a,n in parts), 52224)
                for a,n in parts:
                    self.assertEqual(address, a)
                    self.assertLessEqual(a%PI_PAGE_BYTES+n, PI_PAGE_BYTES)
                    address += n
        self.assertEqual(address, END)
        c = model().costs("resident1")
        self.assertEqual([len(a["transfers"]) for a in c["attention"]], [43,45,45,45]*3)
        self.assertEqual(len(c["prefix"]), 81)
        self.assertEqual(len(c["body"][0]), 9)
        self.assertEqual(c["budgets"], {"full_usb":77, "bounded_usb":132})
        self.assertEqual(SHARED+STORAGE["table128"], 20320)
        for a in c["attention"]:
            pieces = a["transfers"]
            self.assertTrue(all(p["hi"] <= q["lo"] for p,q in zip(pieces,pieces[1:])))
            self.assertGreaterEqual(pieces[-1]["hi"], a["actors"]["av"][1])

    def test_excluded_prompt_and_future_cannot_change_the_first_slate(self):
        m = model()
        def slate():
            return m.fold(0, (0,)*12, exclude=1)["steps"][0]["layers"][0]["slates"]
        before = slate()
        m.prompts[1] = []
        m.prompts[0][1:] = m.prompts[2][1:]
        self.assertEqual(before, slate())
        self.assertNotIn("oracle", before)
        self.assertEqual({c//2 for c in before["freq"]}, set(range(8,12)))

    def test_conditional_counts_lookup_and_ring(self):
        m = model()
        f = m.fold(0, (1,)*12)
        plan = dict(pool="full_usb", methods=["table32","freq"]*6, first=62,
                    counts=[8]*12, counts_by_step=[[7,6]*6,[0]*12])
        replay = m.replay(f, plan, "resident1")
        first = replay["layers"][0][0]
        self.assertEqual(first["prefetch"], [(62,2),(0,5)])
        self.assertEqual(ring_cuts(64, 7), [(0,7)])
        self.assertEqual(first["observed_before_demand"], 69)
        self.assertEqual(replay["posted"], replay["observed"])
        self.assertEqual(replay["pages"], 20)
        self.assertEqual(replay["menu_ticks"][0] - f["steps"][0]["lookup"]["table32"],
                         sum(s["ticks"] for s in replay["layers"][0]) -
                         (replay["ticks"][0]-replay["menu_ticks"][0]))
        self.assertEqual(replay["ticks"][1], sum(s["ticks"] for s in replay["layers"][1])+512)
        plan["counts_by_step"][0][0] = 9
        with self.assertRaisesRegex(ValueError, "reservation"):
            m.replay(f, plan, "resident1")

    def test_oracle_is_explicit_and_capacity_checked(self):
        m = model()
        plan = dict(pool="full_usb", counts=[8]*12, methods=["oracle"]*12)
        f = m.fold(0,(0,)*12, oracle=True)
        with self.assertRaisesRegex(ValueError, "oracle"):
            m.replay(f, plan, "resident1")
        plan["oracle"] = True
        self.assertEqual(m.replay(f,plan,"resident1")["wasted_bytes"],0)
        with self.assertRaisesRegex(ValueError, "capacity"):
            m.replay(m.fold(0,(63,)*12, oracle=True), plan, "resident1")

    def test_independent_media_overrides_and_drain(self):
        m = model(media={"resident1":{"7":[1,2,3,4,5,6,3000000]}})
        c = m.costs("resident1")
        self.assertEqual(c["windows"][0][7]["ready"], 6)
        self.assertGreater(c["windows"][0][7]["drain"], 0)
        self.assertEqual(c["windows"][0][8]["ready"], 8)
        self.assertEqual(c["windows"][0][0]["polls"], 0)
        self.assertEqual(c["body"][0][0], c["attention"][0]["count"])
        self.assertEqual(model(early=True).costs("resident1")["windows"][0][7]["early"],True)
