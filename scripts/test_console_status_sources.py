"""Guard the currently migrated console entry points and their status linkage."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
N64 = ROOT / 'benchmarks/n64'
# Active entry points currently migrated; expand as the remaining ROMs migrate.
SOURCES = (
    'sc64_park/main.c',
    'sc64_profiler_probe/main.c',
    'heldout_x5_v6/x5v6_main.c',
    'g3_champ16k_runtime_v1/sd_file_verify/main.c',
    'g3_champ16k_runtime_v1/sd_free/main.c',
    'g3_champ16k_runtime_v1/sd_release/main.c',
    'g3_codec_command_probe/main.c',
    'synthetic_token_pipeline_v1/main.c',
)


def status_at_entry(source):
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    return bool(re.search(r'\bint\s+main\s*\(\s*(?:void)?\s*\)\s*\{\s*'
                          r't64_crash_recovery_install\s*\(\s*\)\s*;\s*'
                          r't64_status_init\s*\(', source))


class ConsoleStatusSources(unittest.TestCase):
    def test_entry_and_link(self):
        for relative in SOURCES:
            path = N64 / relative
            with self.subTest(source=relative):
                self.assertTrue(status_at_entry(path.read_text()), relative)
                self.assertIn('t64_status.o', (path.parent / 'Makefile').read_text())

    def test_rejects_missing_or_late_init(self):
        self.assertFalse(status_at_entry('int main(void) { t64_crash_recovery_install(); }'))
        self.assertFalse(status_at_entry('int main(void) { t64_crash_recovery_install(); work(); t64_status_init("x", "y"); }'))
        self.assertFalse(status_at_entry('int main(void) { /* t64_crash_recovery_install(); t64_status_init("x", "y"); */ work(); }'))


if __name__ == '__main__':
    unittest.main()
