"""The table activation, compiled from the text the build inserts, against expf."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import activation_table

OLD = """static bool exec_down(void *ctx, const struct v8x_batch *batch) {
        for (int i = 0; i < HIDDEN; ++i) {
            float a = gate[i], t = fabsf(a) > 80.0f ? 0.0f : expf(-fabsf(a));
            up[i] *= a * ((a >= 0.0f ? 1.0f : t) / (1.0f + t));
        }
        jobs[j] = (struct matvec){.in=up, .out=tile[c->tile].ffn.result[c->rank]};
"""
MAIN = r"""
#include <stdio.h>
int main(void) {
    float gate[HIDDEN],up[HIDDEN];
    double worst=0;
    for (int block=0;block<2000;block++) {
        for (int i=0;i<HIDDEN;i++) { gate[i]=(block*HIDDEN+i-512000)*(block%2 ? 25e-6f : 0.01f); up[i]=1; }
        act_gate(gate,up);
        for (int i=0;i<HIDDEN;i++) {
            double a=gate[i],want=a/(1+exp(-a)),off=fabs(up[i]-want)/(fabs(a)+1e-9);
            if (off>worst) worst=off;
        }
    }
    printf("%g\n",worst);
    return worst>5e-5;
}
"""


class TestActivation(unittest.TestCase):
    def test_table(self):
        text = activation_table.apply(Path("tinybrain.c"), OLD)
        code = "#include <math.h>\nenum { HIDDEN=512 };\n" + text[:text.index("static bool exec_down")] + MAIN
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            source = Path(folder) / "act.c"
            source.write_text(code)
            subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-o", str(source.with_suffix("")), str(source)], check=True)
            subprocess.run([str(source.with_suffix(""))], check=True)


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
