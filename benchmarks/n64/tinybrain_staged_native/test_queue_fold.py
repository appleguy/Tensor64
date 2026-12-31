"""Every folded band's old sector leads to its new one, and nothing else moves."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import expert_order
import queue_fold

DESC = json.loads((Path(__file__).resolve().parent / "development/v6/description_v8.json").read_text())
AREA = 17510656
POST = """static inline void v8c_roll_post(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                 uint32_t source,bool hint)
{
"""
GIVE = """    for (unsigned tile=0;tile<s->tiles;tile++)
        for (unsigned j=s->offset;j<s->stride;j+=16) SC_LINE(ram+tile*s->stride+j);
"""


class Fold(unittest.TestCase):
    def test_card_reads(self):
        new = expert_order.reorder(DESC, AREA, fold=True)
        text = queue_fold.native(POST + "}\n/*" + GIVE + "*/", DESC, new)
        rows, want = [], []
        for (_, lba, n, _), (_, to, _, matrix) in zip(expert_order.bands(DESC), expert_order.bands(new)):
            rows.append(f"{{{lba},{n}}}")
            want.append(to if matrix["format"] == expert_order.Q4_FOLD else lba)
        code = f"""#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
struct v8_image_c {{ int x; }};
static void v8c_retain(struct v8_image_c *c,int code) {{ (void)c; printf("%d\\n",code); exit(3); }}
{text}
static const uint32_t rows[][2]={{{",".join(rows)}}};
int main(int n,char **v) {{
    (void)v;
    if (n>1) vf_card(0,rows[0][0]+1,rows[0][1]);
    for (unsigned i=0;i<sizeof rows/sizeof *rows;i++) printf("%u\\n",vf_card(0,rows[i][0],rows[i][1]));
    printf("%u\\n",vf_card(0,{AREA},8));
    v8c_roll_post(0,0,0,0,0);
}}
"""
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            subprocess.run(["cc", "-std=c11", "-o", folder + "/t", "-x", "c", "-"], input=code, text=True, check=True)
            got = subprocess.check_output([folder + "/t"], text=True).split()
            self.assertEqual([int(v) for v in got], want + [AREA])
            split = subprocess.run([folder + "/t", "split"], stdout=subprocess.PIPE, text=True)
        self.assertEqual((split.returncode, split.stdout), (3, "246\n"))
        self.assertEqual(sum(a != int(b[1:].split(",")[0]) for a, b in zip(want, rows)), 12 * 28 + 24 * (12 * 16 + 6 * 12))


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
