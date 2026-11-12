import unittest
from run_sustained_physical import parse_stall_capture


def valid_log():
    lines = [f'T64EDGE,CHAIN,index={i},isr_issued=1,poll_issued=1,isr_completed=1,poll_completed=1,isr_stale=0,max_in_flight=1' for i in range(128)]
    for i in range(3):
        lines.append(f'T64EDGE,STALL_META,index={i},main=8,irq=0,lost_main=0,lost_irq=0')
        for event in (1, 2, 10, 11, 65, 66, 67, 68):
            lines.append(f'T64EDGE,STALL_EVENT,index={i},tick={event},event={event},id=0,detail=0,irq=0')
    return '\n'.join(lines)


class StallCaptureTest(unittest.TestCase):
    def test_complete_capture(self):
        parsed = parse_stall_capture(valid_log())
        self.assertEqual([len(t) for t in parsed['events']], [8, 8, 8])
        self.assertEqual(len(parsed['chains']), 128)

    def test_loss_or_truncation_is_rejected(self):
        log = valid_log()
        for bad in (log.replace('lost_irq=0', 'lost_irq=1', 1),
                    log.replace('event=68,id=0,detail=0,irq=0', 'event=67,id=0,detail=0,irq=0', 1),
                    '\n'.join(log.splitlines()[:-1])):
            with self.assertRaises(ValueError):
                parse_stall_capture(bad)


if __name__ == '__main__':
    unittest.main()
