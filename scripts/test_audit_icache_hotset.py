import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import audit_icache_hotset as a

ELF = Path('/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/captures/20261019_v22_r1p2_s1/heldout_c_moe_v1.elf')


class T(unittest.TestCase):
    def test_lines_of_wraps_at_16k(self):
        self.assertEqual(a.lines_of(0x80000870, 4), a.lines_of(0x80004870, 4))
        self.assertEqual(len(a.lines_of(0x80000000, 33)), 2)

    @unittest.skipUnless(ELF.exists(), 'private MoE v2.2 ELF not available')
    def test_v22_attention_lrintf_is_call_edge_conflict(self):
        r = a.audit(ELF, a.DEFAULT_ROOTS)
        self.assertTrue(any({c['a'], c['b']} == {'attention', 'lrintf'} and c['call_edge'] for c in r['conflicts']))


if __name__ == '__main__':
    unittest.main()
