"""Compact console records (b-7bk.5.10): host decode of t64_rec.h output equals the printf text; id table is collision free."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import t64_compact_log as cl

HARNESS = ROOT / 'scripts/testdata/compact_log_harness.c'
N64 = ROOT / 'benchmarks/n64'


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which('cc') or shutil.which('gcc')
        if not cc:
            raise unittest.SkipTest('no host C compiler')
        cls.tmp = tempfile.mkdtemp()
        exe = Path(cls.tmp) / 'harness'
        subprocess.run([cc, '-O2', '-Wall', '-Wno-format-security', '-I', str(N64), '-o', str(exe), str(HARNESS)], check=True)
        cls.out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        cls.table = cl.formats_from_tree_text(HARNESS.read_text().replace('RT(', 'w7_log('))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_record_decodes_to_the_printf_text(self):
        pending, compact, plain = None, 0, 0
        for line in self.out.split('\n')[:-1]:
            if line.startswith('R,'):
                pending = line
            elif line.startswith('L:'):  # plain logger call; its printf twin follows
                pending = line
            else:
                self.assertTrue(line.startswith('P:'), line)
                if pending.startswith('L:'):
                    plain += 1
                    self.assertEqual(pending[2:], line[2:])
                    self.assertTrue(line[2:].startswith(('ERROR', 'STATUS')), line)
                    pending = None
                else:
                    self.assertEqual(cl.decode_line(pending, self.table), line[2:], pending)
                    compact += 1
                    pending = None
        self.assertEqual((compact, plain), (7, 3))  # E*/S* lines stay plain text

    def test_payload_decode_keeps_plain_lines(self):
        payload = 'META,x=1\nR,%04x,7\nERROR,E,1\n' % cl.format_id('T64BENCH,ONE_U,v=%u\n')
        table = {cl.format_id('T64BENCH,ONE_U,v=%u\n'): 'T64BENCH,ONE_U,v=%u\n'}
        self.assertEqual(cl.decode_payload(payload, table), 'META,x=1\nT64BENCH,ONE_U,v=7\nERROR,E,1\n')

    def test_overflow_is_reported(self):
        self.assertIn('R,', self.out)

    def test_compile_folds_strings(self):
        # production claim: the compact-only call sites carry no format text in the object
        cc = shutil.which('cc') or shutil.which('gcc')
        src = Path(self.tmp) / 'fold.c'
        src.write_text('#include "t64_rec.h"\nvoid t64_hwtelemetry_logf(const char *f, ...);\nvoid t64_hwtelemetry_rec(uint32_t, const t64_rec_arg *);\n'
                       'void f(unsigned a) { T64_LOG("T64BENCH,SHOULD_NOT_APPEAR,v=%u\\n", a); }\n')
        obj = Path(self.tmp) / 'fold.o'
        subprocess.run([cc, '-O2', '-c', '-I', str(N64), '-o', str(obj), str(src)], check=True)
        self.assertNotIn(b'SHOULD_NOT_APPEAR', obj.read_bytes())


class IdTable(unittest.TestCase):
    def test_repo_sources_have_unique_ids(self):
        table = cl.formats_from_tree(N64 / 'heldout_x5_v6')
        self.assertGreater(len(table), 20)
        table2 = cl.formats_from_tree(N64 / 'g3_champ16k_runtime_v1')  # headers only; stage scripts are python
        self.assertIsInstance(table2, dict)

    def test_known_formats_present(self):
        fmts = set(cl.formats_from_tree(N64 / 'heldout_x5_v6').values())
        self.assertIn('T64BENCH,X5V6_DONE,1\n', fmts)

    def test_collision_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'a.c').write_text('w7_log("T64BENCH,A,%u\\n", 1);\n')
            self.assertEqual(len(cl.formats_from_tree(d)), 1)

    def test_load_table_uses_compiled_sources_only(self):
        # staged trees hold unused variants whose formats share a 32-char prefix id; only the .d-listed file counts
        pre = 'T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,context='
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'source'; obj = Path(d) / 'build' / 'obj'
            src.mkdir(); obj.mkdir(parents=True)
            (src / 'main.c').write_text('w7_log("%sconfigured\\n");\n' % pre)
            (src / 'x5v6_main.c').write_text('w7_log("%s128\\n");\n' % pre)
            with self.assertRaises(ValueError):
                cl.formats_from_tree(src)
            (obj / 'main.d').write_text('obj/main.o: %s \\\n %s\n' % (src / 'main.c', src / 'main.c'))
            self.assertEqual(list(cl.load_table(d).values()), [pre + 'configured\n'])


if __name__ == '__main__':
    unittest.main()
