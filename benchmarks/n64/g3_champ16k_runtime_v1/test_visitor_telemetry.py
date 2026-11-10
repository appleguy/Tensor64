"""Exercise the production log transformation against the real telemetry source."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from build_visitor_demo import compact_visitor_telemetry

SOURCE = Path(__file__).resolve().parents[1] / 'hardware_telemetry.c'

class VisitorTelemetryTest(unittest.TestCase):
    def test_bounded_log_keeps_reporting_errors_after_truncation(self):
        original = SOURCE.read_text()
        source = compact_visitor_telemetry(original)
        crash = 'bool t64_hwtelemetry_crash_record('
        self.assertEqual(source.split(crash, 1)[1].split('\n}', 1)[0],
                         original.split(crash, 1)[1].split('\n}', 1)[0])
        self.assertIn('#define HW_LOG_BYTES 4096u', source)
        self.assertIn('#define HW_PAYLOAD_CAP (HW_LOG_BYTES - HW_HEADER_BYTES)', source)
        function = source.split('void t64_hwtelemetry_logf(const char *fmt, ...)\n', 1)[1].split('\nvoid t64_hwtelemetry_flush(', 1)[0]
        harness = r'''
#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#define HW_LOG_BYTES 4096u
#define HW_HEADER_BYTES 32u
#define HW_PAYLOAD_CAP (HW_LOG_BYTES-HW_HEADER_BYTES)
static uint8_t hw_log[HW_LOG_BYTES];
static uint32_t hw_log_len;
static bool hw_log_truncated;
static char output[256];
static void debugf(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vsnprintf(output, sizeof output, fmt, ap); va_end(ap);
}
void t64_hwtelemetry_logf(const char *fmt, ...)
''' + function + r'''
int main(void) {
    char msg[5000]; memset(msg, 'x', sizeof(msg)-1); msg[sizeof(msg)-1]=0;
    t64_hwtelemetry_logf("%s", msg);
    assert(hw_log_truncated && hw_log_len <= HW_PAYLOAD_CAP);
    t64_hwtelemetry_logf("ERROR,code=%u", 42);
    assert(!strcmp(output, "ERROR,code=42"));
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'test.c'
            path.write_text(harness)
            subprocess.run(['cc', '-fsanitize=address', '-O1', str(path), '-o', str(Path(d)/'test')], check=True)
            subprocess.run([str(Path(d)/'test')], check=True)

    def test_rejects_source_drift(self):
        source = SOURCE.read_text().replace('#define HW_LOG_BYTES 32768u', '#define HW_LOG_BYTES 123u')
        with self.assertRaises(ValueError):
            compact_visitor_telemetry(source)

if __name__ == '__main__':
    unittest.main()
