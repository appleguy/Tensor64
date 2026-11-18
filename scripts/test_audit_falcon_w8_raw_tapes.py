"""Synthetic transcripts only; these fixtures are not console evidence."""
import hashlib

import pytest

from scripts import audit_falcon_w8_raw_tapes as raw
from scripts import audit_falcon_w8_testfs as t
from scripts.test_audit_falcon_w8_testfs import DONE, ORACLE, SLAB, save


BANK_LOG = (
    "T64BENCH,FALCON_SD_VERIFY_START,build=fixture,lba=10000000,bytes=103346176\n"
    "T64BENCH,FALCON_SD_EXTENT,index=0,lba=10000000,sectors=201848\n"
    f"T64BENCH,FALCON_SD_SHA256,{raw.BANK}\n"
    "T64BENCH,FALCON_SD_DONE,sha_match=1,release=0,reopen=0\n"
).encode()


def fixture(tmp_path, *, markers=(t.RAW,), bank_log=BANK_LOG, drift=False):
    rows = [*markers, SLAB, t.INIT_PREFIX + "ctx=64,max_prompt=19,heap_used=123,rdram=8388608",
            t.PROMPT_PREFIX + "index=1,tokens=14,label=What is gravity?"]
    for i in range(32):
        rows.append(f"{t.EMIT_PREFIX}n={i},id={i+100},pos={i+14},logit_milli=-1,hex=20")
        crc = "11111111" if drift and i == 8 else "10abcdef"
        rows.append(f"{t.TOKEN_PREFIX}n={i},id={i+100},logits_crc={crc}")
    rows += [t.TEXT_DONE + "generated=32,prompt_tokens=14", DONE]
    data = dict(bank_log=bank_log, rom=b"decoder fixture", verifier_rom=b"verifier fixture",
                sram=save(rows), oracle=ORACLE)
    paths = {n: tmp_path / n for n in data}
    for n, payload in data.items():
        paths[n].write_bytes(payload)
    return paths, {n: hashlib.sha256(payload).hexdigest() for n, payload in data.items()}


def test_exact_pinned_transcript_but_not_physical_evidence(tmp_path):
    result = raw.audit(*fixture(tmp_path))
    assert result["ids_match"] == result["crc_match"] == 32
    assert result["first_divergence"] is None
    assert not result["capture_origin_verified"]
    assert not result["card_identity_verified"]
    assert not result["exclusive_admission_verified"]


@pytest.mark.parametrize("markers", [
    (),
    (t.TESTFS,),
    (t.TESTFS, t.RAW),
    (t.RAW, t.RAW),
    (t.RAW.replace("lba=10000000", "lba=9400000"),),
    (t.RAW.replace("sectors=201848", "sectors=201849"),),
])
def test_reject_bad_raw_markers(tmp_path, markers):
    with pytest.raises(ValueError, match="transport marker"):
        raw.audit(*fixture(tmp_path, markers=markers))


@pytest.mark.parametrize("bad", [
    BANK_LOG[:-1],
    BANK_LOG.replace(b"103346176", b"103345920"),
    BANK_LOG.replace(raw.BANK.encode(), b"a" * 64),
    BANK_LOG.replace(b"release=0", b"release=-1"),
    BANK_LOG + b"T64BENCH,FALCON_SD_VERIFY_ERROR,failed\n",
])
def test_bad_bank_never_reaches_decoder_comparison(tmp_path, bad):
    with pytest.raises((ValueError, RuntimeError)):
        raw.audit(*fixture(tmp_path, bank_log=bad))


def test_hash_mismatch_and_crc_drift(tmp_path):
    paths, pins = fixture(tmp_path, drift=True)
    result = raw.audit(paths, pins)
    assert result["ids_match"] == 32 and result["crc_match"] == 31
    assert result["first_divergence"]["row"] == 8
    paths["sram"].write_bytes(b"unbound capture")
    with pytest.raises(ValueError, match="sram"):
        raw.audit(paths, pins)
