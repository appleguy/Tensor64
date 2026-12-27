"""Independent product enumerations for small allocations and schedule menus."""
import itertools
import random
import unittest

from .buffer_search import Lease, Option, optimize, optimize_windows, place


def brute(bands, caps, setup):
    charges = {f.name:f for f in setup}
    feasible = []
    for path in itertools.product(*bands):
        if (path[0].enter is not None or path[-1].leave is not None or
                any(a.leave != b.enter for a, b in zip(path, path[1:]))):
            continue
        active = path + tuple(charges[k] for k in {k for o in path for k in o.uses})
        leases = [s for o in active for s in o.leases]
        if all(sum(s.units for s in leases if s.pool == p and s.begin <= t < s.end) <= cap
               for p, cap in caps.items() for t in {s.begin for s in leases}):
            feasible.append(sum(o.cost for o in active))
    return min(feasible, default=None)


class Search(unittest.TestCase):
    def test_exact_intervals_and_global_setup(self):
        rng = random.Random(327)
        for case in range(48):
            setup = (Option("common", 3, (Lease("host", 0, 3),)),)
            bands = []
            for i in range(4):
                band = [Option("fallback", 90)]
                for k in range(4):
                    begin = rng.randrange(6)
                    live = (Lease(rng.choice(("cart", "host")), begin, begin+rng.randrange(1, 6),
                                  rng.randrange(1, 3)),)
                    band.append(Option(str(k), rng.randrange(80), live,
                                       ("common",) if k & 1 else (), None if i == 0 or k < 2 else k,
                                       None if i == 3 or rng.randrange(2) else 2))
                bands.append(band)
            caps = {"host":2, "cart":3}
            ref = brute(bands, caps, setup)
            result = optimize(bands, caps, setup)
            self.assertEqual(result.cost, ref, case)
            self.assertEqual(result.lower_bound, ref)
            loc = place(result, {"host":[1,2], "cart":[3,4,5]}, setup)
            self.assertTrue(all(len(set(v)) == len(v) for v in loc.values()))

    def test_fast_path_and_pruning(self):
        rng = random.Random(706)
        for i in range(48):
            setup = [Option(x, rng.randrange(20)) for x in ("a", "b", "c")]
            bands = [[Option("floor", 130)] for _ in range(4)]
            for j, b in enumerate(bands):
                for k in range(4):
                    used = tuple(f.name for f in setup if rng.randrange(2))
                    b.append(Option(str(k), rng.randrange(40), (
                        Lease("cart",-1,4,rng.randrange(1,4)),
                        Lease("cart",j,j+1,rng.randrange(1,4))), used))
            cap = i%12
            opt = brute(bands, {"cart":cap}, setup)
            r = optimize_windows(bands, "cart", cap, setup)
            self.assertEqual(r.cost, opt, i)
            self.assertEqual(optimize(bands, {"cart":cap}, setup).cost, opt, i)
            beam = optimize(bands, {"cart":cap}, setup, width=4)
            self.assertLessEqual(beam.lower_bound, opt)
            self.assertGreaterEqual(beam.cost, opt)

    def test_reuse_at_ack_and_fragmented_addresses(self):
        menus = [[Option("first",1,(Lease("cart",0,2,2),))],
                 [Option("second",1,(Lease("cart",2,4),))]]
        r = optimize(menus, {"cart":2})
        self.assertEqual(place(r, {"cart":[100,201]}), {(0,0):(100,201), (1,0):(100,)})
        with self.assertRaises(ValueError):
            place(r, {"cart":[100,100]})
        with self.assertRaises(ValueError):
            optimize_windows(menus, "cart", 2)
        menus[1] = [Option("early", 0, (Lease("cart",1,4),))]
        with self.assertRaises(ValueError):
            optimize(menus, {"cart":2})

    def test_switch_partial_state(self):
        arms = [[Option("busy",0,leave="writing"), Option("done",2,leave="ready")],
                [Option("reader",3,enter="ready"), Option("wait",12,enter="writing")]]
        self.assertEqual(optimize(arms,{}).cost, 5)
        limited = optimize(arms,{},width=1)
        self.assertEqual((limited.cost, limited.lower_bound), (12, 5))

    def test_intersecting_pools_and_separate_buses(self):
        r = optimize([[Option("x",1,(Lease("A",0,1),Lease("B",0,1)))]], {"A":1,"B":1})
        with self.assertRaises(ValueError):
            place(r, {"A":[0], "B":[63]}, atom_bytes={"A":64})
        self.assertEqual(place(r, {"A":[0], "B":[64]}, atom_bytes={"A":64})[0,1], (64,))
        mapping = place(r, {"A":[0], "B":[0]}, address_spaces={"A":"ram", "B":"cart"})
        self.assertEqual(mapping[0,1], mapping[0,0])


if __name__ == "__main__":
    unittest.main()
