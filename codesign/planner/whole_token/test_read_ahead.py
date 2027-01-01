import unittest

from read_ahead import ReadAhead, remaining_before


def case(bands, destinations, cart, rates, **price):
    jobs = [dict(id=f"o{i}", resource="RSP", serial_bytes=n)
            for i,n in enumerate(bands)]
    jobs.append(dict(id="route",resource="CPU",after=[j["id"] for j in jobs]))
    jobs.append(dict(id="head",resource="CPU",after=["route"]))
    description = dict(jobs=jobs,certain_reads=destinations,cart_reservations=cart,
                       serial_upper_MBps=rates)
    prices = dict(sector_bytes=512,sector_ns=8496,start_ns=273067,jump_ns=120000,
                  post_ns=14230,restart_ns=393067,max_sectors=128)
    prices.update(price)
    return ReadAhead(description,prices)


def choose(policy, **state):
    options = dict(deadline="route",started=(),observed=(),prefix={},
                   card_idle=True,demand_pending=False,free_credits=1,cold_first=True)
    return policy.choose(**(options | state))


class ReadAheadTest(unittest.TestCase):
    def test_v6_claim3speed_first_admission(self):
        # First eligible claim3speed trace snapshot: 208 untouched output bands.
        # The preview is one of the two linked cartridge ranges.
        dest = dict(id="preview",bytes=1992*512,source=19530713*512,
                    destination=0x11b40000,last_use="head")
        home = dict(owner="preview",base=dest["destination"],bytes=dest["bytes"],through="head")
        policy = case([24576]*208,[dest],[home],{"RSP":500})
        self.assertEqual(remaining_before(policy.jobs,"route",set(),policy.serial_rates),10223616)
        read = choose(policy)
        self.assertEqual((read["sectors"],read["source"]//512,read["destination"]),
                         (128,19532577,297963520))
        policy.posted(read)
        self.assertEqual(policy.prefix_limit("preview"),1864)
        self.assertIsNone(choose(policy))
        policy.completed()
        self.assertEqual(choose(policy,prefix={"preview":1864}),None)
        self.assertEqual(choose(policy)["offset"],1736)

    def test_n1_descriptor_geometry(self):
        # N1 recorded-token description, the four 66,048-byte fragments of
        # load 21533. An extent is eligible only if admitted as certain.
        extent = dict(id="known",bytes=66048,source=0x100000,destination=0x200000,last_use="head")
        home = dict(owner="known",base=0x200000,bytes=66048,through="head")
        policy = case([66048]*4,[extent],[home],{"RSP":100},max_sectors=129)
        read = choose(policy)
        self.assertEqual((read["sectors"],read["offset"],read["destination"]),(129,0,0x200000))
        self.assertIsNone(choose(case([66048]*4,[],[],{"RSP":100})))

    def test_no_window(self):
        policy = case([24576],[],[],{"RSP":500})
        self.assertEqual(remaining_before(policy.jobs,"route",{"o0"},policy.serial_rates),0)
        self.assertIsNone(choose(policy,started=("o0",)))
        self.assertIsNone(choose(policy,deadline="unknown"))

    def test_refuses_demand_lease_and_overrun(self):
        read = dict(id="head",bytes=65536,source=0x100000,destination=0x200000,last_use="read")
        home = dict(owner="head",base=0x200000,bytes=65536,through="read",after="ready")
        policy = case([24576]*60,[read],[home],{"RSP":500})
        self.assertIsNone(choose(policy))
        for state in (dict(demand_pending=True),dict(fixed_window_ns=400000),
                      dict(free_credits=0),dict(cold_first=False)):
            self.assertIsNone(choose(policy,observed=("ready",),**state))
        self.assertEqual(choose(policy,observed=("ready",),fixed_window_ns=1000000,
                                shorten=True)["sectors"],23)

    def test_overlapping_ownership_refused(self):
        piece = dict(id="head",bytes=65536,source=0x100000,destination=0x200000,last_use="read")
        home = dict(owner="head",base=0x200000,bytes=65536,through="read")
        other = dict(owner="other",base=0x200000+512,bytes=512,through="read")
        policy = case([24576]*60,[piece],[home,other],{"RSP":500})
        self.assertIsNone(choose(policy))


if __name__ == "__main__":
    unittest.main()
