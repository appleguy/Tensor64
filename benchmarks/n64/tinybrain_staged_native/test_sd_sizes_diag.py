"""Offline TBZD faults in the TBZS register model, including actual raster stores."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from sd_sizes_diag import build, instrument, once, probe
from test_sd_sizes import HERE, MODEL, validate


def host_unit():
    base = (HERE/"expert_list_model.c").read_text().split('#include "v8_image_c.h"')[0]
    start = base.index("static _Noreturn void v8c_retain")
    base = base[:start] + base[base.index("static uint32_t v8c_clock", start):]
    base = once(base, "if (pi_status) pi_status=0;", """
    if (fault==11 && pi_status==2 && on) pi_status=4;
    else if (pi_status) pi_status=0;""")
    base = base.replace("n==28672", "n<=1048576")
    with patch.object(build, "CONTROLLER", probe.PIN):
        driver = (build.CORE/"v8_image_c_sd_probe.h").read_text().replace(
            '#include "v8_image_c.h"', build.source(build.CORE/"v8_image_c.h"))
    header = (HERE/"sd_concurrent.h").read_text().replace('#include "v8_image_c_sd_probe.h"', driver)
    guest = (HERE/"sd_sizes.c").read_text().split('#include "sd_concurrent.h"')[1]
    model = MODEL.replace('#include "sd_concurrent.h"', '').replace("54425a53", "54425a44")
    model = once(model, "pi_status=1;", """pi_status=1;
    if (arm==1 && reads==1 && fault>=8 && fault<=10) pi_status=(unsigned[]){0,8,4}[fault-8];""")
    # Compile the real retain body for the host, stopping at its permanent loop.
    unit = instrument(header + model + guest)
    unit = once(unit, "static __attribute__((noreturn)) void v8c_retain",
                "#endif\nstatic __attribute__((noreturn)) void v8c_retain")
    unit = once(unit, 'for (;;) __asm__ volatile("nop" ::: "memory");\n}\n#endif',
                'longjmp(failed,reason);\n}')
    return base + unit + CHECK


CHECK = r"""
#undef main
static uint16_t surface[128*320];
volatile uint16_t *zd_surface(void) { return surface; }

static void verify_strip(bool faulted) {
    static const unsigned glyphs[]={
        075557,026227,071747,071717,055711,074717,074757,071111,
        075757,075717,075755,065656,074447,065556,074747,074744
    };
    for (unsigned y=0;y<128;y++) for (unsigned x=0;x<320;x++) {
        unsigned row=(y-48)/19, col=x/160, dx=x%160-20, dy=(y-48)%19;
        if (y<48 || row>=4 || dx>=120 || dy>=15) {
            assert(surface[320*y+x]==0);
            continue;
        }
        unsigned word=2*row+col, k=dx/12;
        unsigned digit=k<2 ? word : (zd_words[word]>>(4*(9-k)))&15;
        bool ink=k!=1 && dx%12<9 && (glyphs[digit] & (1u<<(14-3*(dy/3)-(dx%12)/3)));
        assert(surface[320*y+x]==(ink ? (k ? 0xffff : 0xffc1) : (faulted ? 0x8001 : 0x0201)));
    }
}

int main(int argc,char **argv) {
    assert(argc==2);
    fault=atoi(argv[1]); tick=0xffffffe0;
    int why=setjmp(failed);
    if (!why) guest_main();
    if (!fault) {
        assert(why==999 && !on && irq && pi_irq && !c.active && !c.acquired && c.quiesced);
        for (unsigned i=0;i<8;i++) assert(zd_words[i]==(i&1 ? 0x89abcdef : 0x01234567));
    } else {
        assert(c.acquired && !c.quiesced && !irq && !pi_irq && on);
        assert(zd_words[1]==why && why==c.failure && zd_words[5]==V8C_FIRST);
        if (fault==5) {
            assert(why==285 && zd_words[0]==0x06020001 && zd_words[4]==0x80450004);
        } else if (fault==11) {
            assert(why==100 && zd_words[0]==0x07000001 && zd_words[2]==1);
            assert(zd_words[3]==4 && zd_words[6]==0x00110010 && zd_words[7]==2);
            assert(tuple==V8C_PWD0 && pi_status==4);
        } else {
            unsigned sample=fault==8 ? 0 : fault==9 ? 8 : 4;
            assert(why==271 && zd_words[0]==0x07000001 && zd_words[2]==sample);
            assert(zd_words[6]==0x00110010 && zd_words[7]==1);
            assert(tuple==V8C_PWD0 && pi_status==sample);
        }
    }
    verify_strip(fault!=0);
    return 0;
}
"""


class TestStrip(unittest.TestCase):
    def test_retain(self):
        folder = Path(os.environ.get("T64_TEST_DIR", HERE))
        exe = folder/f"tbzd-{os.getpid()}"
        self.addCleanup(exe.unlink, missing_ok=True)
        subprocess.run(["cc", "-std=c11", "-Werror", "-x", "c", "-", "-o", str(exe)],
                       input=host_unit(), check=True, text=True, env=dict(os.environ,TMPDIR=str(folder)))
        for case in (0, 5, 8, 9, 10, 11):
            with self.subTest(case=case):
                log = subprocess.check_output([str(exe), str(case)], text=True, timeout=10)
                if case:
                    self.assertEqual(log.splitlines(), ["TBZD,READY,aux=54425a44", "TBZD,START,aux=54425a44"])
                else:
                    # Compare only synthetic host success to the existing TBZS model.
                    validate(log.replace("TBZD,", "TBZS,").replace("tbzd29", "tbzs29")
                             .replace("54425a44", "54425a53"))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
