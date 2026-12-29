"""No file inputs. Exercise the common selector output on small fixed plans."""
from unittest import TestCase
from codesign.tick_e2e import joint_residency as jr, whole_token
from codesign.tick_e2e.test_joint_residency import decision, A, B, ticks


class TestWholeToken(TestCase):
    @classmethod
    def setUpClass(cls):
        fixed = jr.Policy(mode="fixed")
        cls.cold = decision("route", (A,), fixed)
        keep = jr.Policy(mode="hindsight", keep=(("cart", A.id),))
        init = decision("pin", (A,), keep)
        cls.hit = decision("hit", (A,), keep, init.next_carry)

    def test_fixed_projection(self):
        a = self.cold
        b = decision("other", (B,), jr.Policy(mode="fixed"))
        x = whole_token.join([("a", a, None), ("b", b, "a")],
                             after={"a": [("unpriced", None), ("router", ticks(7))]})
        self.assertEqual(x.verify(x.witness), a.result.makespan + b.result.makespan + 7)
        self.assertEqual(x.cuts["b"].admission, x.cuts["a"].done)
        self.assertEqual(len(x.markers), 1)
        self.assertEqual(len(x.streams), 2)
        self.assertEqual(len(x.reservations), 4)
        shifted = dict(x.witness)
        shifted[x.cuts["b"].first_use] = shifted[x.cuts["a"].first_use]
        with self.assertRaises(ValueError):
            x.verify(shifted)
        with self.assertRaises(ValueError):
            whole_token.join([("b", b, "a")])
        with self.assertRaises(ValueError):
            whole_token.join([("a", a, None), ("b", b, None)], advance=("b",))

    def test_open_preserves_ticket_and_alias_order(self):
        h = self.hit
        x = whole_token.join([("a", h, None), ("b", h, None)], advance=("b",))
        events = {e.id: e for e in x.model.graph.events}
        self.assertFalse(x.cuts["b"].closed)
        self.assertIn("0/" + h.transfers[-1].events["ram_ready"], events["1/hit.begin"].prerequisites)
        r, = (r for r in h.reservations if r.space == "rdram")
        self.assertIn("0/" + r.release, events["1/" + r.acquire].prerequisites)
        self.assertIn(x.cuts["a"].done, events["1/" + h.transfers[0].events["pi_join"]].prerequisites)
        self.assertIn(x.cuts["a"].done, events[x.cuts["b"].first_use].prerequisites)

    def test_retained_catalog_not_rebound(self):
        with self.assertRaisesRegex(ValueError, "catalog"):
            whole_token.join([("a", self.hit, None), ("b", self.cold, None)])


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
