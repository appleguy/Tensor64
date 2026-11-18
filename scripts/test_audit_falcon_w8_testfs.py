import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import audit_falcon_w8_testfs as a

INIT = "T64BENCH,SMOL_INIT,ctx=64,max_prompt=1,heap_used=123,rdram=8388608"
TOKENS = [f"{a.TOKEN_PREFIX}n={i},id={i + 100},logits_crc=10abcdef" for i in range(a.ROWS)]
ORACLE = "".join(f"{i} {i + 100} 10ABCDEF\n" for i in range(a.ROWS)).encode()
DONE = a.DONE + "1"


def save(lines):
    log = ("\n".join(lines) + "\n").encode()
    return (b"T64LOG01" + len(log).to_bytes(4, "big") + b"\0" * 4 + log).ljust(32768, b"\xff")


def verify(s):
    return a.compare(s, ORACLE, context=64, max_prompt=1)


def test_exact_complete():
    got = verify(save([a.TESTFS, INIT, *TOKENS, DONE]))
    assert (got["ids_match"], got["crc_match"], got["first_divergence"]) == (32, 32, None)


def test_crc_drift_does_not_become_id_parity_pass():
    toks = TOKENS[:]
    toks[1] = toks[1].replace("10abcdef", "ffabcdef")
    got = verify(save([a.TESTFS, INIT, *toks, DONE]))
    assert (got["ids_match"], got["crc_match"], got["first_divergence"]["row"]) == (32, 31, 1)


@pytest.mark.parametrize("lines", [
    [a.TESTFS, INIT],
    [a.TESTFS, INIT, *TOKENS],
    [a.TESTFS, INIT, *TOKENS[:-1], DONE],
    [a.TESTFS, INIT, *TOKENS, a.DONE + "10"],
    [a.TESTFS, INIT, *TOKENS, DONE, a.DONE + "0"],
    [a.TESTFS, INIT, *TOKENS[:-1], DONE, TOKENS[-1]],
    [a.TESTFS, INIT, *TOKENS, "T64BENCH,SMOL_ERROR,head_failed,0", DONE],
    [a.TESTFS, INIT, TOKENS[0], *TOKENS, DONE],
    [a.TESTFS, INIT, *TOKENS[:-1], TOKENS[-1] + "ff", DONE],
    [a.TESTFS, INIT, *TOKENS[:-1], TOKENS[-1].replace("131", "32768"), DONE],
    [a.TESTFS, INIT.replace("ctx=64", "ctx=160"), *TOKENS, DONE],
    [INIT, *TOKENS, DONE],
])
def test_reject_incomplete_or_wrong_run(lines):
    with pytest.raises(ValueError):
        verify(save(lines))


def test_oracle_cannot_be_truncated_at_compare_time():
    with pytest.raises(ValueError):
        a.compare(save([a.TESTFS, INIT, *TOKENS, DONE]),
                  ORACLE + b"32 132 10ABCDEF\n", context=64, max_prompt=1)


def test_cli_requires_capture_pin(tmp_path):
    argv = [sys.executable, str(Path(a.__file__)), "--context", "64", "--max-prompt", "1"]
    for name, data in {"sram": save([a.TESTFS, INIT, *TOKENS, DONE]),
                       "oracle": ORACLE, "rom": b"fixture"}.items():
        p = tmp_path / name
        p.write_bytes(data)
        argv += ["--" + name, str(p), "--" + name + "-sha256", hashlib.sha256(data).hexdigest()]
    p = subprocess.run(argv, capture_output=True, check=True)
    assert json.loads(p.stdout)["rows"] == 32
    (tmp_path / "sram").write_bytes(b"changed after pinning")
    p = subprocess.run(argv, capture_output=True, check=False)
    assert p.returncode == 2 and not p.stdout and b"hash differs" in p.stderr
