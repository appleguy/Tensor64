"""An optional read-only backing consumes a prior reservation in both links."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from joint_decision_v8 import Memory, plan_read_only_arena, verify_read_only_arena
from test_token_inputs import example


class ReadOnlyArenaTest(unittest.TestCase):
    def setUp(self):
        self.inputs = replace(example(), attention_cart=(0x11000000, 0x11100000),
                              head_cart=(0x11200000, 0x11300000),
                              native_cart=(0x11400000, 0x11410000))
        self.nm = dict(jp_landing_arena=(0x80100000, 0x80110840),
                       hp_second=(0x80100000, 0x80110000),
                       scratch=(0x80120000, 0x80130080),
                       buffer=(0x80200000, 0x80219a00))
        self.pos = SimpleNamespace(landing=self.nm['hp_second'],
                                   arena=self.nm['jp_landing_arena'])
        self.span = 0x80061010, 0x80061410
        self.exclusions = [(0x80000000, self.span[0]), (self.span[1], 0x80800000)]
        self.layout = [list(x) for x in self.inputs.landings(self.nm)[1][0][1]]
        self.base = self.inputs.memory(self.layout)

    def test_optional_reservation_and_matched_arms(self):
        self.assertNotIn('read_only_arena', self.base)
        plain = Memory.bind(self.base, self.layout, self.pos)
        self.assertIsNone(plain.read_only_arena)
        requested = self.inputs.with_read_only_arena(arena=self.span, occupied=self.exclusions)
        self.assertEqual(requested.landings(self.nm), self.inputs.landings(self.nm))
        doc = json.loads(json.dumps(requested.memory(self.layout)))
        self.assertEqual(doc, dict(self.base, read_only_arena=list(self.span)))
        self.assertEqual(Memory.bind(doc, self.layout, self.pos),
                         replace(plain, read_only_arena=self.span))
        for arm, occupied in [('pad', self.exclusions), ('table', list(self.nm.values()))]:
            with self.subTest(arm=arm):
                self.assertEqual(verify_read_only_arena(doc, linked=self.span,
                                                        occupied=occupied), self.span)
        with self.assertRaises(ValueError):
            plan_read_only_arena(doc, arena=self.span, occupied=self.exclusions)

    def test_final_fold_cannot_allocate_from_a_symbol(self):
        import joint_imem_v8 as imem
        import joint_token_v8 as token
        from linked_pages_v8 import V_PAIRED
        fold = imem.Binding((), None, v_kernel=imem.V_FOLD, v_fold_table=self.span)
        bare = replace(fold, v_fold_table=None)
        self.assertIsNone(imem.bind_value_arena(bare, None, scout=True).arena)
        memory = SimpleNamespace(read_only_arena=self.span)
        self.assertEqual(imem.bind_value_arena(fold, memory).arena, self.span)
        pad = replace(bare, v_kernel=V_PAIRED)
        self.assertEqual(imem.bind_value_arena(pad, memory).arena, self.span)
        self.assertIsNone(imem.bind_value_arena(pad, None).arena)
        for binding, declared in ((bare, memory), (fold, None),
                                  (fold, SimpleNamespace(read_only_arena=(0x80001000, 0x80001400)))):
            with self.assertRaisesRegex(ValueError, "V (table|fold)"):
                imem.bind_value_arena(binding, declared)
        doc = dict(self.base, read_only_arena=list(self.span))
        for omit in range(3):
            declarations = [doc]*3
            declarations[omit] = None
            mixed, wave, precision = declarations
            source = SimpleNamespace(read_text=lambda: json.dumps(dict(memory=wave)))
            with self.assertRaisesRegex(ValueError, "V arena"):
                token.load(source, True, SimpleNamespace(memory=precision), True, True, memory=mixed)

    def test_requested_extent_is_independent_of_the_kernel(self):
        small = self.span[0], self.span[0]+256
        request = self.inputs.with_read_only_arena(arena=small, occupied=self.exclusions)
        doc = request.memory(self.layout)
        self.assertEqual(Memory.bind(doc, self.layout, self.pos).read_only_arena, small)
        self.assertEqual(verify_read_only_arena(doc, linked=small, occupied=self.exclusions),
                         small)
        with self.assertRaises(ValueError):
            verify_read_only_arena(doc, linked=self.span, occupied=self.exclusions)

    def test_no_inference_from_link_or_drift(self):
        occupied = list(self.nm.values())
        with self.assertRaises(ValueError):
            verify_read_only_arena(self.base, linked=self.span, occupied=occupied)
        doc = plan_read_only_arena(self.base, arena=self.span, occupied=occupied)
        for bad in [(a+16 for a in self.span), (0x80061020, 0x80061420),
                    (0x80061010, 0x80061400), (0x80061011, 0x80061411),
                    (0xa0061010, 0xa0061410), None]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_read_only_arena(doc, linked=bad, occupied=occupied)
        for stale in [[], None, [(self.span[0]-1, self.span[0]+1)],
                      [(self.span[1]-1, self.span[1]+1)], [self.span]]:
            with self.subTest(stale=stale), self.assertRaises(ValueError):
                plan_read_only_arena(self.base, arena=self.span, occupied=stale)
            with self.assertRaises(ValueError):
                verify_read_only_arena(doc, linked=self.span, occupied=stale)

    def test_landing_envelopes_and_guards(self):
        for name, start in [('scratch', self.nm['scratch'][0]),
                            ('buffer', self.nm['buffer'][1]-16),
                            ('jp_landing_arena', self.nm['hp_second'][1])]:
            slot = start, start+1024
            candidate = self.inputs.with_read_only_arena(arena=slot, occupied=[self.span])
            with self.subTest(name=name), self.assertRaises(ValueError):
                candidate.landings(self.nm)
        # Selected B is disjoint but the whole arena also has to stay free.
        doc = dict(self.base, read_only_arena=list(slot))
        with self.assertRaises(ValueError):
            Memory.bind(doc, self.layout, self.pos)
        with self.assertRaises(ValueError):
            Memory.bind(dict(self.base, unknown=list(self.span)), self.layout, self.pos)


# Author · active_runtime · Codex GPT-6 · session ID unavailable · trial-r79.1
