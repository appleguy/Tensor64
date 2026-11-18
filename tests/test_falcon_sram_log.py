"""Test the exact formatter used before Falcon SRAM DMA."""
from pathlib import Path
import subprocess


def test_falcon_sram_log(tmp_path):
    header_dir = Path(__file__).resolve().parents[1] / "benchmarks/n64"
    src = tmp_path / "log.c"
    exe = tmp_path / "log"
    src.write_text(r'''
#include "falcon_sram_log.h"
#include <assert.h>

static bool append(falcon_sram_log_t *log, char *buf, size_t size,
    const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    bool failed = falcon_sram_log_append(log, buf, size, fmt, ap);
    va_end(ap);
    return failed;
}

int main(void)
{
    char buf[128];
    const char error[] = "T64BENCH,SMOL_ERROR,sram_log_truncated,0\n";
    falcon_sram_log_t log = {0};
    memset(buf, 'G', sizeof(buf));
    assert(!append(&log, buf + 1, 80, "good\n%s", "partial"));
    assert(!append(&log, buf + 1, 80, "%s", " continued"));
    assert(append(&log, buf + 1, 80, "%01000d", 0));
    assert(log.truncated && log.length == 5 + strlen(error));
    assert(!memcmp(buf + 1, "good\n", 5));
    assert(!strcmp(buf + 6, error));
    assert(buf[0] == 'G' && buf[81] == 'G');
    assert(!append(&log, buf + 1, 80, "T64BENCH,SMOL_RUN_DONE,1\n"));
    assert(!strcmp(buf + 6, error));

    log = (falcon_sram_log_t){0};
    const size_t cap = 100;
    const int max_normal = cap - sizeof(error);
    assert(!append(&log, buf, cap, "%0*d\n", max_normal - 1, 0));
    assert(log.length == (size_t)max_normal);
    assert(append(&log, buf, cap, "x"));
    assert(log.length == cap - 1);
    assert(!strcmp(buf + max_normal, error));
    return 0;
}
''')
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(header_dir),
         str(src), "-o", str(exe)], check=True,
    )
    subprocess.run([str(exe)], check=True)
