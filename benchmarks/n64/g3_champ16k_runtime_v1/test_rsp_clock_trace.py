import unittest

from rsp_clock_trace import analyze, parse_group_log, parse_captured_windows, parse_cpu_events, unwrap_command_windows, MODULUS


class ClockTraceTest(unittest.TestCase):
    def test_same_capture_windows_and_prefetch(self):
        log = ('T64RSPTRACE,CHUNK,index=0,groups=2,prefetch=00ffffff\n'
               'T64RSPTRACE,GROUP,index=0,start=00fffffe,end=00000003\n'
               'T64RSPTRACE,GROUP,index=1,start=00000004,end=00000008\n'
               'T64RSPTRACE,META,count=2,capacity=11,expected=2\n'
               'T64RSPTRACE,COMMAND_META,count=1,lost=0\n'
               'T64RSPTRACE,COMMAND,index=0,start=100,end=120,groups=2\n')
        groups = parse_group_log(log, expected=2)['groups']
        result = parse_captured_windows(log, groups, 3, 4)
        self.assertEqual(result['weight_prefetch_issues'][0]['offset_from_group_start'], 1)
        self.assertEqual(result['commands'][0]['groups'][1]['duration_ticks'], 4)
        for bad in (log.replace('lost=0', 'lost=1'), log.replace('groups=2,prefetch', 'groups=3,prefetch'),
                    log.replace('prefetch=00ffffff', 'prefetch=00000009')):
            with self.assertRaises(ValueError):
                parse_captured_windows(bad, groups, 3, 4)

    def test_cpu_events_pair_and_reject(self):
        rows = [(0, 0, 4294967290), (2, 1, 4294967294), (3, 1, 2), (4, 0, 3), (5, 0, 13), (1, 0, 20)]
        def log(r, lost=0):
            return ('T64RSPTRACE,CPUEV_META,count=%d,lost=%d,capacity=8\n' % (len(r), lost) +
                    ''.join('T64RSPTRACE,CPUEV,index=%d,kind=%d,arg=%d,tick=%d\n' % (i, k, a, t)
                            for i, (k, a, t) in enumerate(r)))
        r = parse_cpu_events(log(rows), 1000)
        self.assertEqual(r['token_ticks'], 26)
        self.assertEqual([(x['event'], x['ticks']) for x in r['intervals']],
                         [('rsp_submit', 4), ('syncpoint_wait', 10)])
        self.assertAlmostEqual(r['token_ms'], 26.0)
        for bad in (log(rows, 1), log(rows[:2] + rows[3:]), log(rows[1:]),
                    log(rows[:2] + rows[1:2] + rows[2:])):
            with self.assertRaises(ValueError):
                parse_cpu_events(bad, 1000)

    def test_cpu_op_spans(self):
        def log(r):
            return ('T64RSPTRACE,CPUEV_META,count=%d,lost=0,capacity=16\n' % len(r) +
                    ''.join('T64RSPTRACE,CPUEV,index=%d,kind=%d,arg=%d,tick=%d\n' % (i, k, a, t)
                            for i, (k, a, t) in enumerate(r)))
        rows = [(0, 0, 0), (10, 11, 1), (10, 2, 2), (11, 2, 5), (4, 0, 6), (5, 0, 8), (11, 11, 12), (1, 0, 20)]
        r = parse_cpu_events(log(rows), 1000)
        self.assertEqual([(o['op'], o['ticks']) for o in r['ops']], [('head_input_decode', 3), ('engram', 11)])
        self.assertEqual(len(r['intervals']), 1)
        for bad in (rows[:3] + rows[4:], rows[:2] + [(10, 11, 3)] + rows[2:], [(0, 0, 0), (10, 99, 1), (11, 99, 2), (1, 0, 3)]):
            with self.assertRaises(ValueError):
                parse_cpu_events(log(bad), 1000)

    def test_command_bounds_allow_wrap_and_reject_ambiguity(self):
        groups = [{'start_clock': MODULUS - 4, 'end_clock': 1},
                  {'start_clock': 3, 'end_clock': 8}]
        window = [{'cpu_start': 0xfffffff8, 'cpu_end': 12, 'groups': 2}]
        result = unwrap_command_windows(groups, window, 3, 4)
        self.assertEqual([g['duration_ticks'] for g in result['commands'][0]['groups']], [5, 5])
        self.assertEqual(result['commands'][0]['groups'][1]['start_relative_ticks'], 7)
        for bad in ([{'cpu_start': 0, 'cpu_end': MODULUS, 'groups': 2}],
                    [{'cpu_start': 0, 'cpu_end': 2, 'groups': 2}],
                    [{'cpu_start': 0, 'cpu_end': 20, 'groups': 1}]):
            with self.assertRaises(ValueError):
                unwrap_command_windows(groups, bad, 3, 4)

    def test_group_log_rejects_loss_and_decodes_wrap(self):
        log = ('T64RSPTRACE,META,count=1,capacity=2,expected=1\n'
               'T64RSPTRACE,GROUP,index=0,start=01fffffe,end=00000003\n')
        row = parse_group_log(log, expected=1)['groups'][0]
        self.assertEqual(row['duration_mod_ticks'], 5)
        self.assertTrue(row['start_busy'])
        self.assertFalse(row['end_busy'])
        with self.assertRaises(ValueError):
            parse_group_log(log.replace('count=1', 'count=0'), expected=1)
        with self.assertRaises(ValueError):
            parse_group_log(log.replace('index=0', 'index=1'), expected=1)

    def test_wrap_and_sampled_transition(self):
        data = {'clock_bits': 24, 'max_gap_ticks': 20, 'lost': 0, 'events': [
            {'kind': 'group_start', 'group': 3, 'tick': MODULUS - 5},
            {'kind': 'dma_issue', 'class': 'weight', 'tick': MODULUS - 3},
            {'kind': 'dma_sample', 'busy': 1, 'tick': MODULUS - 1},
            {'kind': 'group_end', 'group': 3, 'tick': 3},
            {'kind': 'dma_sample', 'busy': 0, 'tick': 7},
        ]}
        result = analyze(data)
        self.assertEqual(result['groups'][0]['duration_ticks'], 8)
        self.assertEqual(result['dma_sample_transitions'][0]['uncertainty_ticks'], 8)
        self.assertEqual(result['dma_issues'][0]['tick'], 2)

    def test_rejects_loss_and_unfinished_groups(self):
        base = {'clock_bits': 24, 'max_gap_ticks': 10, 'lost': 0,
                'events': [{'kind': 'group_start', 'group': 1, 'tick': 1}]}
        with self.assertRaises(ValueError):
            analyze(base)
        base['lost'] = 1
        with self.assertRaises(ValueError):
            analyze(base)

    def test_rejects_gap_and_bad_samples(self):
        base = {'clock_bits': 24, 'max_gap_ticks': 2, 'lost': 0,
                'events': [{'kind': 'dma_sample', 'busy': 1, 'tick': 1},
                           {'kind': 'dma_sample', 'busy': 0, 'tick': 4}]}
        with self.assertRaises(ValueError):
            analyze(base)
        base['events'][1]['tick'] = 2
        base['events'][1]['busy'] = True
        with self.assertRaises(ValueError):
            analyze(base)


if __name__ == '__main__':
    unittest.main()
