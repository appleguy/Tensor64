import copy
import unittest
import parse_trace as p


def fixture(arm):
    identity = dict(arm=arm, mode='stamp', source_sha256='a'*64, rom_sha256='b'*64, telemetry_sha256='c'*64)
    tokens = [dict(index=i, id=i, crc='12345678') for i in range(128)]
    rows = []
    for token in p.TOKENS:
        for load in range(10):
            for phase in (('shared', 'expert') if arm == 'A' else ('q', 't', 'expert')):
                for event in ('eligible', 'issue', 'done', 'poll', 'final_reader'):
                    n = len(rows)
                    rows.append(dict(seq=n, offset=n*32, tick=(0xffffff00+n) % 2**32, token=token, load=load, phase=phase, event=event, pi_status=0, sp_status=0, irq_status=0))
    trace = dict(schema='lever9-staged-trace-v1', identity=identity, tokens=tokens, guards=list(range(255)),
                 result=dict(errors=0, mismatches=0, fifo_ok=True, ownership_ok=True, max_pi_in_flight=1, pi_in_flight_end=0, highwater_bytes=8265128),
                 lost=dict(main=0, irq=0), records=dict(main=rows, irq=[]))
    return trace, identity, tokens


class TraceTests(unittest.TestCase):
    def test_both_arms_and_wrap(self):
        for arm, groups in [('A', 160), ('B', 240)]:
            t, i, x = fixture(arm)
            result = p.validate(t, i, x)
            self.assertEqual(result['groups'], groups)
            self.assertEqual(result['intervals'][0]['issue_to_done_ticks'], 1)

    def test_fail_closed(self):
        t, identity, tokens = fixture('B')
        cases = []
        def change(fn):
            c = copy.deepcopy(t); fn(c); cases.append(c)
        change(lambda c: c['guards'].pop())
        change(lambda c: c['records']['main'].pop())
        change(lambda c: c['records']['irq'].extend([{}] * 257))
        change(lambda c: c['guards'].__setitem__(3, 2))
        change(lambda c: c['tokens'][0].__setitem__('crc', 'bad'))
        change(lambda c: c['lost'].__setitem__('irq', 1))
        change(lambda c: c['records']['main'][1].__setitem__('seq', 0))
        change(lambda c: c['records']['main'][1].__setitem__('offset', 33))
        change(lambda c: c['records']['main'][1].__setitem__('tick', 0xfffffe00))
        change(lambda c: c['records']['main'][1].__setitem__('event', 'done'))
        change(lambda c: c['records']['main'][0].__setitem__('phase', 'shared'))
        change(lambda c: c['identity'].__setitem__('rom_sha256', 'd'*64))
        change(lambda c: c['result'].__setitem__('highwater_bytes', p.HARD_LIMIT+1))
        change(lambda c: c['result'].__setitem__('max_pi_in_flight', 2))
        change(lambda c: c['result'].__setitem__('ownership_ok', False))
        for c in cases:
            with self.subTest(case=cases.index(c)), self.assertRaises(ValueError): p.validate(c, identity, tokens)


if __name__ == '__main__': unittest.main()
