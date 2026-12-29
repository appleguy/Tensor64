import unittest

import v8_tbat as tbat


class AttentionPath(unittest.TestCase):
    def test_full_tbat_with_native_weights(self):
        code = tbat.build()
        for marker in ("#define TB_PK_HOST_TEST", "#define TB_ALL_PROMPT_ROWS",
                       "tb_pk_kv_append(histories+layer", "tb_pk_attend(&host_sp",
                       "visits[l]!=(unsigned)position", "TABLE_TYPE = Q6_K",
                       "return layer < 9 && layer % 3 ? Q4_K : Q6_K;",
                       'BIND(v, "attn_v", Q8_0', "SELECTED==4"):
            self.assertIn(marker, code)
        self.assertLess(code.index("#define TB_CACHE_ATTENTION"), code.index("if (TB_CACHE_ATTENTION"))
        self.assertNotIn("live_ranks", code)
        self.assertIn("TB_PK_HOST_TEST", tbat.program({}, reader=code))
