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


CART = raw.CART_PREFIX + ("index=1,ids=14,base=1006a3b0,extent=1506868,init_reads=2,"
                          "init_bytes=40,encode_reads=116,encode_bytes=42116,"
                          "sp=807ffa58,stack_free=64088")


def profile_triple(n, *, prefill=False):
    stage = "PREFILL" if prefill else "STEP"
    payload, sector = (110739456, 110873600) if prefill else (103071744, 103199232)
    return [
        f"T64BENCH,SMOL_{stage},n={n},total_ticks=5000,dma_ticks=4000,rsp_ticks=0,"
        f"epilogue_ticks=0,quant_ticks=0,attn_ticks=0,norm_act_ticks=0,rom_bytes={payload},heap_used=123",
        f"T64BENCH,SD_PI_RAW,n={n},bytes={sector},raw_ticks=3900,raw_ms=0",
        "T64BENCH,SMOL_PREFILL_HEAD,head_ticks=1500" if prefill
        else f"T64BENCH,SMOL_STEP_SPLIT,n={n},fwd=3500,head=1500",
    ]


def fixture(tmp_path, *, markers=(t.RAW,), bank_log=BANK_LOG, drift=False, cart=(),
            profile=False, miswindow=False, bytes_drift=False, cadence=()):
    rows = [*markers, SLAB, t.INIT_PREFIX + "ctx=64,max_prompt=19,heap_used=123,rdram=8388608",
            *cart,
            t.PROMPT_PREFIX + "index=1,tokens=14,label=What is gravity?"]
    for i in range(32):
        if profile and i == 0:
            rows.extend(profile_triple(14, prefill=True))
        if profile and i in (1, 2, 10, 20, 30):
            triple = profile_triple(i)
            if i == 10 and bytes_drift:
                triple[1] = triple[1].replace("103199232", "103199744")
            if i == 10 and miswindow:
                rows[-2:-2] = triple  # Put step 10 before the preceding emitted token.
            else:
                rows.extend(triple)
        rows.append(f"{t.EMIT_PREFIX}n={i},id={i+100},pos={i+14},logit_milli=-1,hex=20")
        crc = "11111111" if drift and i == 8 else "10abcdef"
        rows.append(f"{t.TOKEN_PREFIX}n={i},id={i+100},logits_crc={crc}")
    rows += [*cadence, t.TEXT_DONE + "generated=32,prompt_tokens=14", DONE]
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


def set_fixture_pins(monkeypatch, pins):
    monkeypatch.setattr(raw, "RUNTIME_ROM", pins["rom"])
    monkeypatch.setattr(raw, "RUNTIME_ORACLE", pins["oracle"])


def test_runtime_profile_cannot_be_downgraded_and_requires_pin(tmp_path, monkeypatch):
    paths, pins = fixture(tmp_path, cart=(CART,))
    with pytest.raises(ValueError, match="fixture pins"):
        raw.audit(paths, pins, runtime_prompt=True)
    with pytest.raises(ValueError, match="requires the runtime"):
        raw.audit(paths, pins)
    set_fixture_pins(monkeypatch, pins)
    result = raw.audit(paths, pins, runtime_prompt=True)
    assert result["runtime_cart"]["fresh_ids_matched"] == 14
    assert result["runtime_cart"]["base"] == "0x1006a3b0"
    assert not result["capture_origin_verified"]


@pytest.mark.parametrize(("cart", "error"), [
    ((), "one raw runtime"),
    ((CART, CART), "one raw runtime"),
    ((CART.replace("1006a3b0", "1006a2a0"),), "linked PI replay"),
    ((CART.replace("encode_reads=116", "encode_reads=115"),), "linked PI replay"),
    ((CART.replace("64088", "64087"),), "stack reserve"),
    ((CART.replace("807ffa58,stack_free=64088", "807f7ff8,stack_free=32760"),),
     "stack reserve"),
])
def test_runtime_marker_fails_closed(tmp_path, monkeypatch, cart, error):
    paths, pins = fixture(tmp_path, cart=cart)
    set_fixture_pins(monkeypatch, pins)
    with pytest.raises(ValueError, match=error):
        raw.audit(paths, pins, runtime_prompt=True)


def test_runtime_cart_wrong_position(tmp_path, monkeypatch):
    args = fixture(tmp_path, markers=(t.RAW, CART))
    set_fixture_pins(monkeypatch, args[1])
    with pytest.raises(ValueError, match="between init and prompt"):
        raw.audit(*args, runtime_prompt=True)


def test_runtime_raw_profile_preserves_nested_timing_scope(tmp_path, monkeypatch):
    args = fixture(tmp_path, cart=(CART,), profile=True)
    set_fixture_pins(monkeypatch, args[1])
    assert "profile" not in raw.audit(*args, runtime_prompt=True)
    profile = raw.audit(*args, runtime_prompt=True, profile=True)["profile"]
    assert [r["index"] for r in profile["rows"]] == [14, 1, 2, 10, 20, 30]
    assert profile["rows"][0]["sector_request_bytes"] == 110873600
    assert profile["rows"][1]["raw_read_bracket_ticks"] == 3900
    assert not profile["speed_gate_verified"]


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"profile": False}, "missing or duplicate"),
    ({"profile": True, "miswindow": True}, "emitted-token window"),
    ({"profile": True, "bytes_drift": True}, "pinned C read plan"),
    ({"profile": True, "drift": True}, "divergent C sampler"),
])
def test_reject_unjoined_or_unmatched_profile(tmp_path, monkeypatch, kwargs, error):
    args = fixture(tmp_path, cart=(CART,), **kwargs)
    set_fixture_pins(monkeypatch, args[1])
    with pytest.raises(ValueError, match=error):
        raw.audit(*args, runtime_prompt=True, profile=True)


CADENCE_CART = CART.replace("1006a3b0", "1006a5b0").replace("reads=116", "reads=118")
CADENCE_BURST = [
    f"{raw.CADENCE_PREFIX}_START,hz=46875000,ticks={2**32 - 20000000}",
    *(f"{raw.CADENCE_PREFIX},n={i},ticks={2**32 + i*35156250}" for i in range(32)),
]


def set_cadence_pin(monkeypatch, pins):
    monkeypatch.setattr(raw, "CADENCE_ROM", pins["rom"])
    monkeypatch.setattr(raw, "RUNTIME_ORACLE", pins["oracle"])


def test_cadence_bound_to_distinct_rom_and_complete_matching_tape(tmp_path, monkeypatch):
    args = fixture(tmp_path, cart=(CADENCE_CART,), cadence=CADENCE_BURST, profile=True)
    set_cadence_pin(monkeypatch, args[1])
    with pytest.raises(ValueError, match="requires the cadence profile"):
        raw.audit(*args)
    with pytest.raises(ValueError, match="fixture pins"):
        raw.audit(*args, runtime_prompt=True)
    result = raw.audit(*args, runtime_prompt=True, cadence=True, profile=True)
    assert result["runtime_cart"]["encode_reads"] == 118
    measured = result["cadence"]
    assert measured["accepted_to_first_status_ticks"] == 20000000
    assert measured["steady_intervals_ticks"] == [35156250]*31
    assert measured["steady_mean_ms_nominal"] == measured["steady_max_ms_nominal"] == 750
    assert measured["steady_intervals_over_nominal_750ms"] == 0
    assert not measured["speed_gate_verified"]
    joined = result["cadence_profile_join"]
    assert joined["unsampled_steady_intervals"] == 26
    assert not joined["physical_elapsed_verified"]
    assert [row["emitted_index"] for row in joined["sampled_intervals"]] == [0, 1, 2, 10, 20, 30]
    for i, row in enumerate(joined["sampled_intervals"]):
        expected = 20000000 if i == 0 else 35156250
        assert row["status_interval_ticks"] == expected
        assert row["raw_read_bracket_ticks"] == 3900
        assert row["other_bank_wrapper_ticks"] == 100
        assert row["compute_outside_bank_wrapper_ticks"] == 1000
        assert row["outside_profiled_compute_ticks"] == expected - 5000


@pytest.mark.parametrize("token", [0, 1, 10, 30])
def test_cadence_rejects_compute_outside_matching_interval(tmp_path, monkeypatch, token):
    cadence = CADENCE_BURST.copy()
    following = int(cadence[token+1].split("ticks=")[1])
    cadence[token] = cadence[token].split("ticks=")[0] + f"ticks={following-4999}"
    args = fixture(tmp_path, cart=(CADENCE_CART,), cadence=cadence, profile=True)
    set_cadence_pin(monkeypatch, args[1])
    with pytest.raises(ValueError, match=f"exceed status cadence for emitted token {token}"):
        raw.audit(*args, runtime_prompt=True, cadence=True, profile=True)


@pytest.mark.parametrize(("edit", "error"), [
    (lambda b: b[:-1], "complete deferred"),
    (lambda b: b[:2] + ["unexpected line"] + b[2:], "contiguous"),
    (lambda b: [b[0].replace("46875000", "1000"), *b[1:]], "reference clock"),
    (lambda b: [b[0], b[1], b[1], *b[3:]], "ordered indices"),
    (lambda b: [*b[:-1], "T64BENCH,W8_CADENCE,n=31,ticks=0"], "strictly increasing"),
    (lambda b: [*b[:-1], f"T64BENCH,W8_CADENCE,n=31,ticks={2**64}"], "out of range"),
])
def test_cadence_rejects_incomplete_or_invalid_burst(tmp_path, monkeypatch, edit, error):
    args = fixture(tmp_path, cart=(CADENCE_CART,), cadence=edit(CADENCE_BURST))
    set_cadence_pin(monkeypatch, args[1])
    with pytest.raises(ValueError, match=error):
        raw.audit(*args, runtime_prompt=True, cadence=True)


def test_cadence_rejects_divergent_parity(tmp_path, monkeypatch):
    args = fixture(tmp_path, cart=(CADENCE_CART,), cadence=CADENCE_BURST, drift=True)
    set_cadence_pin(monkeypatch, args[1])
    with pytest.raises(ValueError, match="divergent C sampler"):
        raw.audit(*args, runtime_prompt=True, cadence=True)
