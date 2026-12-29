"""Exercise the streamed diagnostic, including early STOP and nested clocks."""
from pathlib import Path
import unittest

import joint_controller_cost as hooks
import whole_v6_cost_receipt as cost
from test_whole_v6_cost_receipt import sample


def instrumented(tokens=(31928, 21661, 25, 7)):
    raw = sample(tokens)
    report = cost.validate(raw, rom_zhash=cost.COST_ROM)
    lines = []
    for p in report['phases']:
        for idx, (name, w) in enumerate(p['operators'].items()):
            if w['chunks']:
                rest = name == 'rest'
                fields = (p['i'], idx, p['copies'] if rest else 0, p['bytes'] if rest else 0,
                          w['rail'] + 1 if rest else 0, 0, 0, 0, w['chunks'],
                          int(w['pi'] > 0), w['pi'], w['pi'])
                lines.append('TBDS,CPU,' + ','.join(f'{k}={v}' for k,v in
                             zip(cost.CPU_FIELDS.split(), fields, strict=True)))
    return raw.replace('TBDS,PLAN_DONE,', '\n'.join(lines) + '\nTBDS,PLAN_DONE,')


class ControllerCost(unittest.TestCase):
    def test_paid_join_and_callback(self):
        for tokens in ((7,), (31928, 7), (31928, 21661, 25, 7)):
            raw = instrumented(tokens)
            report = cost.validate(raw, rom_zhash=cost.CONTROLLER_ROM)
            paired = cost.validate(raw, rom_zhash=cost.CONTROLLER_PAIR_ROM)
            self.assertEqual(paired['rom_zhash'], cost.CONTROLLER_PAIR_ROM)
            self.assertEqual(paired['phases'], report['phases'])
            for p in report['phases']:
                self.assertEqual(p['controller']['rest']['disjoint']['callback_other'], 1)
                for key, row in p['controller'].items():
                    self.assertEqual(sum(row['disjoint'].values()), p['operators'][key]['wall'])
            with self.assertRaises(ValueError):
                cost.validate(raw, rom_zhash=cost.COST_ROM)
            with self.assertRaises(ValueError):
                cost.validate(sample(tokens), rom_zhash=cost.CONTROLLER_ROM)

    def test_attribution_mismatch(self):
        raw = instrumented()
        for old, new in [(',pending=1', ',pending=0'), ('joins=2,', 'joins=1,'),
                         (',cb=', ',cb=999'), ('op=0,n=2,', 'op=0,n=3,'),
                         ('routes=0', 'routes=1'), ('poll=', 'poll=999')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.assertIn(old, raw)
                cost.validate(raw.replace(old, new, 1), rom_zhash=cost.CONTROLLER_ROM)

    def test_router_and_residual(self):
        p = dict(i=2, copies=24, bytes=884736, calls=24, operators=dict(router=dict(
            wall=150, reader=50, rail=25, sd=12, pi=10, chunks=24, sectors=1740, copy=20)))
        r = dict(i=2, op=0, n=24, bytes=884736, cb=27, routes=12, dot=95, sel=3,
                 joins=24, pending=22, poll=9, busy=8)
        d = cost.controller_windows(p, [r])['router']['disjoint']
        self.assertEqual((d['reader_other'], d['outside_other'], d['pi_other']), (3,2,1))
        for change in [dict(cb=31), dict(cb=24), dict(dot=98), dict(busy=10), dict(bytes=884735)]:
            with self.assertRaises(ValueError):
                cost.controller_windows(p, [dict(r, **change)])

    def test_no_new_mmio_reads(self):
        core = Path(__file__).resolve().parent.parent / 'tinybrain'
        source = '\n'.join((core / f'v8_image_c{k}.h').read_text() for k in ('','_roll','_head_pi'))
        after = hooks.payload_wait(source)
        self.assertEqual(after.count('jcpu_poll(idle-wait_start,waited);'), 4)
        # One copy of the idle function, called instead of the original
        # at each payload join. No PIO call site is changed.
        self.assertEqual(after.count('v8c_idle(c);'), source.count('v8c_idle(c);') - 4)
        helper = after.split('uint32_t jcpu_idle(',1)[1].split('\n}',1)[0]
        self.assertEqual(helper.count('*PI_STATUS'),1)
        self.assertIn('v8c_retain(c,100)', helper)
        self.assertIn('v8c_retain(c,101)', helper)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
