import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import audit_falcon_w8_testfs as a

SLAB = (a.SLAB_PREFIX +
        "start=0x806a0000,end=0x8078e800,heap_top=0x80790000,stack_floor=0x807f0000")
INIT = "T64BENCH,SMOL_INIT,ctx=64,max_prompt=1,heap_used=123,rdram=8388608"
MARK = a.PROMPT_PREFIX + "index=1,tokens=1,label=What is gravity?"
CRC_TOKENS = [f"{a.TOKEN_PREFIX}n={i},id={i + 100},logits_crc=10abcdef" for i in range(a.ROWS)]
EMIT_TOKENS = [f"{a.EMIT_PREFIX}n={i},id={i + 100},pos={i + 1},logit_milli=-1,hex=20"
               for i in range(a.ROWS)]
TOKENS = [line for pair in zip(EMIT_TOKENS, CRC_TOKENS) for line in pair]
TOKENS.append(a.TEXT_DONE + "generated=32,prompt_tokens=1")
ORACLE = "".join(f"{i} {i + 100} 10ABCDEF\n" for i in range(a.ROWS)).encode()
DONE = a.DONE + "1"


def save(lines):
    log = ("\n".join(lines) + "\n").encode()
    return (b"T64LOG01" + len(log).to_bytes(4, "big") + b"\0" * 4 + log).ljust(32768, b"\xff")


def verify(s):
    return a.compare(s, ORACLE, context=64, max_prompt=1, prompt_index=1, prompt_tokens=1)


def test_exact_complete():
    got = verify(save([a.TESTFS, SLAB, INIT, MARK, *TOKENS, DONE]))
    assert got["prompt_marker"] == {"index": 1, "tokens": 1}
    assert (got["ids_match"], got["crc_match"], got["first_divergence"]) == (32, 32, None)


def test_crc_drift_does_not_become_id_parity_pass():
    toks = TOKENS[:]
    toks[1] = toks[1].replace("10abcdef", "ffabcdef")
    got = verify(save([a.TESTFS, SLAB, INIT, MARK, *toks, DONE]))
    assert (got["ids_match"], got["crc_match"], got["first_divergence"]["row"]) == (32, 31, 0)


@pytest.mark.parametrize("lines", [
    [a.TESTFS, SLAB, INIT],
    [a.TESTFS, INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, INIT, SLAB, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB, SLAB, INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB.replace("806a0000", "806a0001"), INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB.replace("8078e800", "8078e7ff"), INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB.replace("80790000", "8078e7ff"), INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB.replace("80790000", "807f0010"), INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB.replace("807f0000", "80800000"), INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS[:-1], DONE],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS, a.DONE + "10"],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS, DONE, a.DONE + "0"],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS[:-1], DONE, TOKENS[-1]],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS, "T64BENCH,SMOL_ERROR,head_failed,0", DONE],
    [a.TESTFS, SLAB, INIT, MARK, TOKENS[0], *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS[:-2], TOKENS[-2] + "ff", TOKENS[-1], DONE],
    [a.TESTFS, SLAB, INIT, MARK, *TOKENS[:-2], TOKENS[-2].replace("131", "32768"), TOKENS[-1], DONE],
    [a.TESTFS, SLAB, INIT.replace("ctx=64", "ctx=160"), MARK, *TOKENS, DONE],
    [INIT, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, MARK, MARK, *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, TOKENS[0], MARK, *TOKENS[1:], DONE],
    [a.TESTFS, SLAB, INIT, MARK.replace("index=1", "index=2"), *TOKENS, DONE],
    [a.TESTFS, SLAB, INIT, MARK.replace("tokens=1", "tokens=2"), *TOKENS, DONE],
])
def test_reject_incomplete_or_wrong_run(lines):
    with pytest.raises(ValueError):
        verify(save(lines))


def test_oracle_cannot_be_truncated_at_compare_time():
    with pytest.raises(ValueError):
        a.compare(save([a.TESTFS, SLAB, INIT, MARK, *TOKENS, DONE]),
                  ORACLE + b"32 132 10ABCDEF\n", context=64, max_prompt=1, prompt_index=1, prompt_tokens=1)


def test_cli_requires_capture_pin(tmp_path):
    argv = [sys.executable, str(Path(a.__file__)), "--context", "64", "--max-prompt", "1",
            "--prompt-index", "1", "--prompt-tokens", "1"]
    for name, data in {"sram": save([a.TESTFS, SLAB, INIT, MARK, *TOKENS, DONE]),
                       "oracle": ORACLE, "rom": b"fixture"}.items():
        p = tmp_path / name
        p.write_bytes(data)
        argv += ["--" + name, str(p), "--" + name + "-sha256", hashlib.sha256(data).hexdigest()]
    p = subprocess.run(argv, capture_output=True, check=True)
    assert json.loads(p.stdout)["rows"] == 32
    (tmp_path / "sram").write_bytes(b"changed after pinning")
    p = subprocess.run(argv, capture_output=True, check=False)
    assert p.returncode == 2 and not p.stdout and b"hash differs" in p.stderr


@pytest.mark.parametrize("edit", [
    lambda tape: [tape[0].replace("id=100", "id=110"), *tape[1:]],
    lambda tape: [tape[0].replace("pos=1", "pos=2"), *tape[1:]],
    lambda tape: [tape[1], tape[0], *tape[2:]],
    lambda tape: [tape[2], tape[1], tape[0], *tape[3:]],
    lambda tape: tape[:-1] + [tape[-1].replace("generated=32", "generated=31")],
    lambda tape: tape[:-1] + [tape[-1].replace("prompt_tokens=1", "prompt_tokens=2")],
    lambda tape: [r for r in tape if not r.startswith(a.EMIT_PREFIX)],
])
def test_reject_crc_tape_inconsistent_with_emissions(edit):
    with pytest.raises(ValueError, match="emitted|completion"):
        verify(save([a.TESTFS, SLAB, INIT, MARK, *edit(TOKENS), DONE]))
