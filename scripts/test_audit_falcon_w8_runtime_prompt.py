import pytest

from scripts import audit_falcon_w8_runtime_prompt as audit
from scripts import audit_falcon_w8_testfs as base
from scripts.test_audit_falcon_w8_testfs import DONE, ORACLE, SLAB, save

INIT = base.INIT_PREFIX + "ctx=64,max_prompt=19,heap_used=123,rdram=8388608"
PROMPT = base.PROMPT_PREFIX + "index=1,tokens=14,label=What is gravity?"
CART = (audit.CART_PREFIX + "index=1,ids=14,base=1006a2a0,extent=1506868,"
        "init_reads=2,init_bytes=40,encode_reads=116,encode_bytes=42116,"
        "sp=807ffa58,stack_free=64088")
ROWS = [line for n in range(32) for line in
        (f"{base.EMIT_PREFIX}n={n},id={n + 100},pos={n + 14},logit_milli=-1,hex=20",
         f"{base.TOKEN_PREFIX}n={n},id={n + 100},logits_crc=10abcdef")]
ROWS.append(base.TEXT_DONE + "generated=32,prompt_tokens=14")


def tape(*markers, rows=ROWS):
    return save([base.TESTFS, SLAB, INIT, *markers, *rows, DONE])


def test_complete():
    r = audit.check_output(tape(CART, PROMPT), ORACLE)
    assert (r["ids_match"], r["crc_match"], r["runtime_cart"]["fresh_ids_matched"]) == (32, 32, 14)


@pytest.mark.parametrize("markers", [
    (PROMPT,), (PROMPT, CART), (CART, CART, PROMPT),
    (CART.replace("116", "115"), PROMPT),
    (CART.replace("1006a2a0", "1006a2b0"), PROMPT),
    (CART.replace("807ffa58", "807f0a58").replace("64088", "2648"), PROMPT),
    (CART.replace("64088", "64087"), PROMPT),
])
def test_reject_bad_startup(markers):
    with pytest.raises(ValueError, match="cart|stack"):
        audit.check_output(tape(*markers), ORACLE)


def test_reject_startup_only_and_late_parity_failure():
    with pytest.raises(ValueError):
        audit.check_output(save([base.TESTFS, SLAB, INIT, CART, PROMPT]), ORACLE)
    rows = ROWS[:]
    rows[-2] = rows[-2].replace("10abcdef", "00abcdef")
    with pytest.raises(ValueError, match="parity mismatch"):
        audit.check_output(tape(CART, PROMPT, rows=rows), ORACLE)


def test_reject_wrong_terminal():
    start = {"launch_sha256": audit.LAUNCH, "pid": 83834}
    terminal = dict(start, rc=0, timed_out=False, elapsed_seconds=1450, sram_sha256="fixture")
    audit.check_lifecycle(start, terminal, "fixture")
    for field, value in (("pid", 5), ("rc", 8), ("timed_out", True),
                         ("elapsed_seconds", 1950), ("sram_sha256", "wrong")):
        with pytest.raises(ValueError):
            audit.check_lifecycle(start, terminal | {field: value}, "fixture")
