"""Host oracle: the C check functions (wc_checks.h) against independent Python references, plus the predicted detection matrix.
Run from this directory: python3 -m pytest test_weight_check_probe.py --basetemp=<NVM path>"""
import re
import subprocess
from pathlib import Path

import pytest

import gen_payload as G

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    d = tmp_path_factory.mktemp("wc")
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(d / "host_oracle"), str(HERE / "host_oracle.c")], check=True)
    payload = [G.pack_bytes(p) for p in range(G.PACKS)]
    (d / "payload.bin").write_bytes(b"".join(payload))
    out = subprocess.run([str(d / "host_oracle"), str(d / "payload.bin")], check=True, capture_output=True, text=True).stdout
    return payload, out


def test_check_values_match_independent_references(oracle):
    payload, out = oracle
    rows = [l for l in out.splitlines() if l.startswith("PACK ")]
    assert len(rows) == G.PACKS
    for p, line in enumerate(rows):
        m = re.fullmatch(r"PACK (\d+) crc32=([0-9a-f]{8}) s1=([0-9a-f]{16}) s2=([0-9a-f]{16}) sig=(.*)", line)
        assert int(m[1]) == p
        s1, s2 = G.fl64(payload[p])
        assert int(m[2], 16) == G.crc32(payload[p])
        assert (int(m[3], 16), int(m[4], 16)) == (s1, s2)
        assert tuple(int(x, 16) for x in m[5].split(",")) == G.sig16(payload[p])


def test_checks_bin_entry_layout():
    e = G.entry(G.pack_bytes(0))
    assert len(e) == 64 and int.from_bytes(e[:4], "big") == G.crc32(G.pack_bytes(0)) and e[4:8] == b"\0\0\0\0"


def test_detection_matrix_matches_the_note_prediction(oracle):
    payload, out = oracle
    seen = {}
    for l in out.splitlines():
        m = re.fullmatch(r"INJ pack=(\d) mode=(\d) crc32=(\d) fl64=(\d) sig16=(\d)", l)
        if m:
            seen[(int(m[1]), int(m[2]))] = tuple(int(m[i]) for i in (3, 4, 5))
    assert len(seen) == 9
    for (p, mode), got in seen.items():
        # bit flip and stale word: all three detect; swap of words 16 B apart: sig16 misses by construction
        want = (1, 1, 0) if mode == 3 else (1, 1, 1)
        assert got == want, (p, mode, got)
        # the Python reference agrees on detection for every cell
        b = bytearray(payload[p]); G.inject(b, mode, p); b = bytes(b)
        assert got == (int(G.crc32(b) != G.crc32(payload[p])), int(G.fl64(b) != G.fl64(payload[p])), int(G.sig16(b) != G.sig16(payload[p])))
