import unittest

from edge_trace import parse_ring_probe


class RingProbeTest(unittest.TestCase):
    def capture(self):
        geometry = ''.join(
            f'T64EDGE,RING_GEOMETRY,group={g},layer={l},shared_bytes=100,expert_bytes=20,descriptors=2\n'
            for g in range(5) for l in range(2))
        rows = [(4294967294, 83, 126, 0, 0), (4294967295, 65, 1262, 0, 1),
                (0, 84, 126, 0, 0), (1, 83, 127, 0, 0),
                (2, 66, 1262, 0, 1), (3, 84, 127, 0, 0)]
        edges = ''.join(f'T64EDGE,EVENT,tick={t},event={e},id={i},detail={d},irq={s}\n'
                        for t,e,i,d,s in rows)
        return geometry + 'T64EDGE,META,timer=0,main=4,irq=2,lost_main=0,lost_irq=0\n' + edges

    def test_geometry_bytes_and_tick_wrap(self):
        result = parse_ring_probe(self.capture())
        issues = [e for e in result['events'] if e['event'] in (65, 66)]
        self.assertEqual([(e['step'], e['group'], e['layer'], e['bytes']) for e in issues],
                         [(126, 1, 0, 100), (126, 1, 0, 20)])

    def test_reject_loss_truncation_and_missing_boundaries(self):
        capture = self.capture()
        for bad in (capture.replace('lost_main=0', 'lost_main=1'),
                    capture.replace('main=4', 'main=5'),
                    capture.replace('event=84,id=127', 'event=84,id=128')):
            with self.assertRaises(ValueError):
                parse_ring_probe(bad)


if __name__ == '__main__':
    unittest.main()
