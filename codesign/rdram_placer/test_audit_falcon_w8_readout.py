import tempfile
from pathlib import Path
import unittest

from audit_falcon_w8_readout import host_rows, lpv, POS_LIMIT


class ReadoutAuditTest(unittest.TestCase):
    def test_signed_wrap_boundary(self):
        self.assertEqual(lpv(POS_LIMIT), 2147483392)
        self.assertEqual(lpv(POS_LIMIT + 1), -2147483648)
        self.assertEqual(lpv(-POS_LIMIT - 1), -2147483648)
        self.assertEqual(lpv(-POS_LIMIT - 2), 2147483392)

    def test_host_artifacts_cannot_disagree_or_omit_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "native.stderr"
            oracle = root / "expected_128.txt"
            oracle.write_text("".join(f"{i} 7 00000000\n" for i in range(128)))
            prefix = ("T64BENCH,SMOL_INIT,ctx=192,max_prompt=1,heap_used=0,rdram=8388608\n"
                      "T64BENCH,SMOL_PROMPT,index=1,tokens=1,label=test\n"
                      + "".join(f"T64BENCH,FALCON_TOKEN,n={i},id=7,logits_crc=00000000\n"
                                for i in range(128)))
            log.write_text(prefix)
            with self.assertRaises(ValueError):
                host_rows(root)
            log.write_text(prefix + "T64BENCH,SMOL_RUN_DONE,1\n")
            self.assertEqual(host_rows(root)[-1], (127, 7, "00000000"))
            oracle.write_text(oracle.read_text().replace("7 00000000", "8 00000000"))
            with self.assertRaisesRegex(ValueError, "exactly match"):
                host_rows(root)


if __name__ == "__main__":
    unittest.main()
