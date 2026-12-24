"""Host-build the guest GRU step and check the candidate Q7 upper limit."""
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.neural_composer import neural_events
from experiments.neural_composer.fixedpoint import (
    FixedPointModel,
    build_export,
    export_c_source,
)

N64 = Path(__file__).resolve().parents[1] / "n64"

# The RSP kernel is replaced by its host reference.
HARNESS = r"""
#include <stdio.h>
#include "fixedpoint_gru.h"
#include "rsp_i8.h"

bool nc_rsp_i8_run(const int16_t xp[NC_RSP_K], const int16_t wp[NC_RSP_WEIGHTS],
                   uint16_t output[2*NC_RSP_N])
{
    int8_t x[NC_RSP_K], w[NC_RSP_WEIGHTS];
    int32_t out[NC_RSP_N];
    for (int i = 0; i < NC_RSP_K; i++) x[i] = (int8_t)xp[i];
    for (int i = 0; i < NC_RSP_WEIGHTS; i++) w[i] = (int8_t)wp[i];
    nc_rsp_i8_reference(x, w, out);
    for (int n = 0; n < NC_RSP_N; n++) {
        output[n] = (uint16_t)(uint32_t)out[n];
        output[n + NC_RSP_N] = (uint16_t)((uint32_t)out[n] >> 16);
    }
    return true;
}

int main(void)
{
    const uint8_t notes[4] = {60, 64, 67, 36}, runs[4] = {1, 2, 3, 4};
    int8_t hidden[2][64];
    int32_t change[4], pitch[4][128];
    for (int l = 0; l < 2; l++)
        for (int u = 0; u < 64; u++) hidden[l][u] = -128;
    if (!nc_fixedpoint_gru_step(notes, runs, hidden, change, pitch)) return 1;
    for (int l = 0; l < 2; l++)
        for (int u = 0; u < 64; u++) printf("%d\n", hidden[l][u]);
    return 0;
}
"""


@unittest.skipUnless(shutil.which("cc"), "host C compiler required")
class GruCandidateLimitTests(unittest.TestCase):
    def test_saturated_candidate_matches_reference(self):
        net = neural_events.build(hidden=64)
        state = net.state_dict()
        for name, value in state.items():
            if name.startswith("gru."):
                value.zero_()
                if name.startswith("gru.bias_ih"):
                    value[128:] = 10.0  # candidate tanh saturates at 32767
        export = build_export(state, hashlib.sha256(b"candidate limit").hexdigest())
        # Zero reset/update gives update = 0.5; old state -128 exposes the candidate.
        old = [[-128] * 64 for _ in range(2)]
        expected = FixedPointModel(export).step([60, 64, 67, 36], [1, 2, 3, 4], old)["hidden"]
        self.assertEqual(expected, [[-1] * 64 for _ in range(2)])

        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            (work / "model.c").write_text(export_c_source(export))
            (work / "harness.c").write_text(HARNESS)
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-O1", f"-I{N64}",
                 str(work / "harness.c"), str(work / "model.c"),
                 *(str(N64 / name) for name in
                   ("fixedpoint_gru.c", "fixedpoint_math.c", "rsp_i8_ref.c")),
                 "-o", str(work / "gru")], check=True)
            printed = subprocess.run([str(work / "gru")], check=True,
                                     capture_output=True, text=True).stdout.split()
        actual = [int(v) for v in printed]
        self.assertEqual([actual[:64], actual[64:]], expected)


if __name__ == "__main__":
    unittest.main()
