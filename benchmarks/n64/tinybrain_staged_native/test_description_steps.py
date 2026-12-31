"""The guest's band lookup gives every band's address, in the packed and read-order layouts."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import expert_order as eo
import joint_description_v8 as jd

HERE = Path(__file__).resolve().parent
SCRATCH = Path("/Volumes/sNVM/agent-work/t64-kernels")
MAIN = """
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
/* MR_DESCRIPTION_BINDING */
int main(void)
{
    struct mrd_transfer t;
    for (unsigned l=0;l<MRD_LAYERS;++l)
        for (unsigned e=0;e<MRD_EXPERTS;++e)
            for (unsigned i=0;mrd_lookup(l,e,i,&t);++i)
                printf("%u %u %u %u %u\\n",l,e,(unsigned)t.role,(unsigned)t.lba,(unsigned)t.sectors);
}
"""


class TestSteps(unittest.TestCase):
    def test_both_layouts(self):
        old = json.loads((HERE / "development/v6/description_v8.json").read_text())
        for desc in (old, eo.reorder(old, 20_000_000, True)):
            with tempfile.TemporaryDirectory(dir=SCRATCH) as work:
                exe = Path(work) / "lookup"
                subprocess.run(["clang", "-std=c11", "-Wall", "-Werror", "-Wno-unused-function", "-x", "c", "-", "-o", exe],
                               input=jd.bind(MAIN, desc), text=True, check=True)
                got = [tuple(map(int, line.split())) for line in
                       subprocess.check_output([exe], text=True).splitlines()]
            want = [(key[0], key[1], jd.ROLES.index(key[2]), lba, sectors)
                    for key, lba, sectors, _ in eo.bands(desc) if key[1] is not None]
            self.assertEqual(len(want), 12 * 24 * 28)
            self.assertEqual(got, want)

    def test_load(self):
        from mixed_build import deployed_lookup
        path = HERE / "development/v6/description_v8.json"
        old = jd.load(path, deployed_lookup())
        with tempfile.TemporaryDirectory(dir=SCRATCH) as work:
            new = Path(work) / "new.json"
            desc = eo.reorder(old, 20_000_000, True)
            new.write_text(json.dumps(desc))
            self.assertEqual(jd.load(new, deployed_lookup()), desc)
            desc["expert_layers"][3]["roles"]["up"]["band_step"] += 1
            new.write_text(json.dumps(desc))
            with self.assertRaises(ValueError):
                jd.load(new, deployed_lookup())


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
