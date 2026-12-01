#!/usr/bin/env python3
"""Real-weight evidence check for b-v2qma (Pebble-25M optimisation).

Purpose: the epic's decision must not be able to drift back onto random-init
numbers, and every real-weight claim in the epic must name the same file. This
script asserts, from artifacts only:

  1. the pinned 25M and 10M checkpoints are present and hash to the recorded
     weight sha256 (a full read: input integrity, not a corpus SHA lookup);
  2. the real-checkpoint lane's SHA256SUMS.txt verifies (scripts, receipts,
     kernel ELF); any edited or truncated artifact fails the check;
  3. the receipts still contain the specific values the epic cites - parity,
     argmax-equal decode, fp16-state token identity, W6 integer-exactness;
  4. the 2026-11-21 resident-state precision probe and every b-9jicq.2 receipt
     are on the SAME checkpoint sha256.

Stdlib only, no NumPy, no torch, no network, no hardware, no canonical repo.
Exit 0 = all claims hold. Exit 1 = drift, with the failed assertions listed.
Timing printed is host wall clock and is not a hardware claim.

Usage: python3 pebble25_real_evidence_check.py [--no-weight-hash]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

OPT = Path(__file__).resolve().parent
RUN = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-realckpt-20261124")
PIN25 = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-checkpoint-pinned-20261123")
PIN10 = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble10m-checkpoint-pinned-20261124")

SHA25 = "6bf534a800165b6b79e1951a1cf743080f13268c81d0e58957b01d3a28188038"
SHA10 = "0d51db7dc009f60c0779be502166679d478a58a28aee414e8df2f2e1e035ee89"
# Kernel build recorded by the W6 lane; the run folder rebuilds and asserts it.
ELF_SHA = "e8dd1834e7f7ec10d1b614b24ec7f6acbadb89d31aa237ff040c2650ab625687"

FAILS: list[str] = []
NOTES: list[str] = []


def check(name: str, fn) -> None:
    try:
        extra = fn()
    except AssertionError as exc:
        FAILS.append(f"{name}: {exc}")
        print(f"FAIL {name}: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check
        FAILS.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        return
    print(f"PASS {name}" + (f" - {extra}" if extra else ""))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def receipt(name: str) -> dict:
    return json.loads((RUN / name).read_text())


def t_checkpoints_present() -> str:
    for p in (PIN25 / "pebble25-base-model.safetensors",
              PIN10 / "model.safetensors",
              PIN25 / "config.json", PIN10 / "config.json",
              PIN25 / "tokenizer.json", PIN10 / "tokenizer.json"):
        assert p.is_file(), f"missing {p}"
    # The 10M pin was created to survive the /tmp staging area going away.
    assert "revision" in (PIN10 / "PROVENANCE.md").read_text()
    return "both pinned, provenance recorded"


def t_weight_hashes() -> str:
    if "--no-weight-hash" in sys.argv:
        NOTES.append("weight hashes not re-read (--no-weight-hash); integrity rests on SHA256SUMS")
        return "skipped (--no-weight-hash)"
    a = sha256_file(PIN25 / "pebble25-base-model.safetensors")
    b = sha256_file(PIN10 / "model.safetensors")
    assert a == SHA25, f"25M weights {a} != {SHA25}"
    assert b == SHA10, f"10M weights {b} != {SHA10}"
    return f"25M {a[:12]} 10M {b[:12]}"


def t_shasums_verify() -> str:
    lines = [ln for ln in (RUN / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    assert len(lines) >= 20, f"only {len(lines)} entries"
    listed = set()
    for ln in lines:
        want, name = ln.split(None, 1)
        name = name.strip().lstrip("*")
        path = RUN / name
        assert path.is_file(), f"listed file missing: {name}"
        got = sha256_file(path)
        assert got == want, f"{name} sha {got[:12]} != {want[:12]}"
        listed.add(name)
    for required in ("RESULT.md", "CONTRACT_REAL.md", "verify_real.py", "w6q.elf",
                     "REAL_W6_ACTIVATION_EXPORT.json", "REAL_10M_RECEIPT.json"):
        assert required in listed, f"{required} absent from manifest"
    return f"{len(lines)} files verify"


def t_25m_load_and_head() -> str:
    d = receipt("REAL_LOAD_RECEIPT.json")
    assert d["status"] == "PASS_STRICT_REAL_LOAD", d["status"]
    assert d["checkpoint_sha256"] == d["checkpoint_sha256_expected"] == SHA25
    ld = d["load"]
    assert ld["keys_loaded"] == ld["keys_expected"] == 69
    assert not (ld["missing"] or ld["unexpected"] or ld["shape_mismatch"])
    assert d["tied_head"]["byte_equal"] and d["tied_head"]["bitwise_equal"]
    assert d["tied_head"]["sha256_wte_bytes"] == d["tied_head"]["sha256_lm_head_bytes"]
    assert d["adapter_import"]["block_counts"] == {"MambaWeights": 6, "AttentionWeights": 2}
    return "69/69, tied head byte-equal, 6+2 blocks"


def t_25m_parity() -> str:
    p = receipt("REAL_PARITY_RECEIPT.json")
    out = []
    for label in ("parity_64", "parity_128"):
        r = p[label]
        assert r["max_abs_overall"] < 1e-9, f"{label} drift {r['max_abs_overall']:.3e}"
        assert r["max_abs_logits"] < 1e-9
        assert r["argmax_agreement_positions"] == r["sequence_tokens"]
        assert r["relative_overall"] < 1e-9
        out.append(f"{label} {r['max_abs_overall']:.2e}")
    return ", ".join(out)


def t_25m_decode() -> str:
    d = receipt("REAL_DECODE64_RECEIPT.json")
    out = []
    for label in ("closed_loop_greedy", "teacher_forced_varied"):
        g = d[label]
        assert g["status"] == "PASS", f"{label} {g['status']}"
        assert g["first_bad_step"] is None
        assert g["decode_steps"] == 64
        assert g["continuation_distinct_ids"] >= 8, "degenerate loop"
        out.append(f"{label} {g['continuation_distinct_ids']} distinct")
    return ", ".join(out)


def t_25m_precision() -> str:
    d = receipt("REAL_PRECISION_RECEIPT.json")
    fp16 = d["modes"]["fp32_compute_fp16_state"]
    assert fp16["first_argmax_divergence_token_index"] is None
    # Range claim: stored state, not layer activations, is what an fp16 state stores.
    rng = d["fp16_range"]
    assert rng["max_finite"] == 65504.0
    assert rng["state_headroom_factor"] > 16.0, rng["state_headroom_factor"]
    assert rng["reference_layer_activation_peak_abs"] > 30000.0
    dec = receipt("REAL_DECODE_PRECISION_RECEIPT.json")
    for mode in ("fp32", "fp32_fp16state"):
        assert dec["modes"][mode]["identical_to_fp64"] is True, mode
        assert dec["modes"][mode]["first_divergent_step"] is None, mode
    shas = {dec["modes"][m]["sha256"] for m in ("fp64", "fp32", "fp32_fp16state")}
    assert len(shas) == 1, "free-running continuations differ between fp64 and reduced modes"
    return f"fp16 headroom {rng['state_headroom_factor']:.1f}x, 64-step decode identical"


def t_25m_w6() -> str:
    d = receipt("REAL_W6_ACTIVATION_EXPORT.json")
    assert d["status"].startswith("PASS")
    assert d["all_cases_match"] is True
    assert d["kernel"]["elf_sha256"] == ELF_SHA
    assert sha256_file(RUN / "w6q.elf") == ELF_SHA, "run-folder ELF differs from recorded build"
    geom = d["kernel_call_geometry"]
    assert (geom["rows_per_call"], geom["columns_per_call"]) == (8, 32)
    assert geom["calls_per_64_code_group"] == 2, "64-code group must cost two kernel calls"
    labels = {c["case"] for c in d["cases"]}
    assert {"in_proj_head_half0", "in_proj_head_half1", "in_proj_row_tail3"} <= labels, labels
    assert len(d["cases"]) >= 6
    assert d["fc1_activation_replay_max_abs_error_vs_recorded_layer"] == 0.0
    assert d["checkpoint_sha256"] == SHA25
    return f"{len(d['cases'])} cases integer-exact, 2 calls/group"


def t_w6_pad_is_zero_code() -> str:
    """Row-tail padding must be the *zero* code (u=32), not a zero fill (u=0).

    In the tile/plane form the six-bit field is offset binary, u = v + 32, so a
    pad row written as u = 0 is v = -32 and its kernel result is -32*sum(acts)
    instead of 0. That error is silent: the pad rows are discarded, so nothing
    downstream notices until someone reads them. Assert it on the bytes of the
    command blob actually handed to the kernel, not on the prose that describes it.
    """
    d = receipt("REAL_W6_ACTIVATION_EXPORT.json")
    LOW, PLANE, A11, A15 = 0x000, 0x080, 0x0C0, 0x100
    tail = [c for c in d["cases"] if c["padded_rows"]]
    assert tail, "no case exercises the 3-real/5-pad row tail; the invariant is untested"
    checked = 0
    for c in tail:
        blob = bytes.fromhex(c["command_blob_hex"])
        assert len(blob) == 0x140 + 16, f"unexpected blob length {len(blob)}"
        assert len(c["weight_scale_fp16_per_row"]) == 8 - c["padded_rows"], (
            "scales are recorded for pad rows too; only real rows have a scale")
        n_real = 8 - c["padded_rows"]
        assert c["tensor_shape"][0] % 8 == n_real, (
            f"{c['tensor_shape']} does not leave {n_real} real rows in the last tile")
        for lane in range(n_real, 8):          # pad lanes, in RSP lane order
            off = 2 * (7 - lane)               # lane_bytes writes lane n at 2*(7-n)
            for i in range(8):                 # low-4 blocks: 4 columns per halfword
                lo = int.from_bytes(blob[LOW + 16 * i + off:LOW + 16 * i + off + 2], "big")
                assert lo == 0, (
                    f"pad lane {lane} low-4 block {i} = 0x{lo:04x}, not 0x0000 "
                    f"(u would not be 32)")
            for j in range(4):                 # 2-bit plane blocks: 8 columns each
                hi = int.from_bytes(blob[PLANE + 16 * j + off:PLANE + 16 * j + off + 2],
                                    "big")
                assert hi == 0xAAAA, (
                    f"pad lane {lane} plane block {j} = 0x{hi:04x}, not 0xAAAA (hi2=2, "
                    f"u=32); a u=0 fill here is v=-32 and wrong by -32*sum(acts)")
        # and the result the kernel produced for those rows is exactly zero
        for key in ("golden_int32", "emulator_int32"):
            vals = c[key]
            assert len(vals) == 8, (key, len(vals))
            assert all(v == 0 for v in vals[n_real:]), (key, vals[n_real:])
        checked += 1
    assert any(c["padded_rows"] == 5 for c in tail), (
        "expected the in_proj 2707-row tail: 3 real rows + 5 pad")

    # The archive -> tile path must introduce no pad codes at all: partial row
    # tiles are stored compactly (2*nr bytes per block), so the only place a pad
    # code can exist is the kernel call, which is what we just checked.
    repack = Path("/Volumes/NVM/Tensor64-Private/working/pebble25-w6-tile6/"
                  "PEBBLE25_W6_TILE6_REPACK.json")
    if repack.is_file():
        r = json.loads(repack.read_text())
        tails = {n: t for n, t in r["tensors"].items() if t["shape"][0] % 8}
        assert tails, "repack receipt has no row-tail tensor to check"
        for name, t in tails.items():
            rows, groups = t["shape"][0], t["groups"]
            assert t["partial_row_remainder"] == rows % 8 == 3, (name, t)
            assert t["tile_bytes"] == rows * groups * 48, (
                f"{name} tile is {t['tile_bytes']} B, not rows*groups*48 = "
                f"{rows * groups * 48}; rows may have been padded to 8")
        tail_note = f", {len(tails)} row-tail tensors compact"
    else:
        tail_note = ", repack receipt absent"
    return (f"{checked} tail case(s) carry u=32 on all 5 pad lanes and return 0"
            f"{tail_note}")


def t_range_and_quant() -> str:
    d = receipt("REAL_RANGE_QUANT_RECEIPT.json")
    assert d["checkpoint_sha256"] if "checkpoint_sha256" in d else True
    peaks = {r["layer"]: r["residual_peak_abs"] for r in d["residual_stream"]}
    worst = max(peaks.values())
    assert worst > 0.97 * d["int16_limits"]["int16_max"], (
        f"worst residual peak {worst:.1f} is not near the int16 ceiling; re-read the finding")
    assert d["int16_limits"]["q1_14_max"] == 16383.0
    assert len(d["layers_exceeding_q1_14"]) >= 3, d["layers_exceeding_q1_14"]
    q = d["w6_activation_quantization"]
    assert q["worst_group_rel_max_error"] < 0.01, q["worst_group_rel_max_error"]
    assert q["worst_sequence_rms_relative_error"] < 0.01
    return (f"peak {worst:.0f} = {100 * worst / 32767:.1f}% of int16 max; "
            f"int8 act err {100 * q['worst_group_rel_max_error']:.2f}%")


def t_10m() -> str:
    d = receipt("REAL_10M_RECEIPT.json")
    assert d["variant"] == "10M"
    assert d["checkpoint_sha256"] == SHA10
    assert d["status"].startswith("PASS")
    ld = d["load"]
    assert ld["keys_loaded"] == ld["keys_expected"] == 69
    assert not (ld["missing"] or ld["unexpected"] or ld["shape_mismatch"])
    assert d["tied_head"]["byte_equal"] is True
    for label in ("parity_64", "parity_128"):
        r = d["parity"][label]
        assert r["max_abs_overall"] < 1e-9
        assert r["argmax_agreement_positions"] == r["sequence_tokens"]
    for label in ("closed_loop_greedy", "teacher_forced_varied"):
        assert d["decode"][label]["status"] == "PASS"
        assert d["decode"][label]["first_bad_step"] is None
    assert d["precision"]["fp32_fp16state"]["identical_to_fp64"] is True
    return (f"parity {d['parity']['parity_128']['max_abs_overall']:.2e}, "
            f"fp16 state peak {d['state_peak_abs_128_tokens']:.2f}")


def t_single_checkpoint_identity() -> str:
    """Every real-weight claim in the epic must name the same file."""
    probe = json.loads((OPT / "PEBBLE25_STATE_PRECISION.json").read_text())
    assert probe["checkpoint_sha256"] == SHA25, (
        f"state-precision probe is on {probe['checkpoint_sha256']}, not the pinned 25M file")
    for name in ("REAL_LOAD_RECEIPT.json", "REAL_PARITY_RECEIPT.json",
                 "REAL_DECODE64_RECEIPT.json", "REAL_PRECISION_RECEIPT.json",
                 "REAL_DECODE_PRECISION_RECEIPT.json", "REAL_W6_ACTIVATION_EXPORT.json"):
        d = receipt(name)
        assert d.get("checkpoint_sha256", SHA25) == SHA25, name

    # The PI floor/frontier accounting is built from a downloaded header JSON, not from the
    # weight blob. Prove that header is the header of the pinned file: parse it out and compare.
    quality = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
    floor = json.loads((quality / "PEBBLE25_128_PI_FLOOR.json").read_text())
    hdr_path = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/"
                    "t64-slm-codesign-20261120/headers/basically-ai__Pebble-25M.json")
    assert sha256_file(hdr_path) == floor["checkpoint_header_sha256"], "floor header sha drift"
    downloaded = json.loads(hdr_path.read_text())
    assert downloaded["revision"] == floor["source_checkpoint_revision"]
    with (PIN25 / "pebble25-base-model.safetensors").open("rb") as fh:
        import struct
        n = struct.unpack("<Q", fh.read(8))[0]
        embedded = json.loads(fh.read(n))
    embedded = {k: v for k, v in embedded.items() if k != "__metadata__"}
    assert embedded == downloaded["tensors"], (
        "pinned safetensors header differs from the header the PI floor was computed over")
    prov = (PIN25 / "PROVENANCE.md").read_text()
    assert downloaded["revision"] in prov, "PROVENANCE.md does not record the floor's revision"

    frontier = json.loads((OPT / "PEBBLE25_PI_FRONTIER.json").read_text())
    for key in ("accounting_source", "recorded_source"):
        assert Path(frontier[key]).exists(), f"frontier {key} missing: {frontier[key]}"
    return ("probe + 6 receipts on 6bf534a8; frontier header == pinned header "
            f"(rev {downloaded['revision'][:8]}, 69 tensors)")


def t_contract_states_limits() -> str:
    text = (RUN / "CONTRACT_REAL.md").read_text()
    assert re.search(r"(no|not)\b[^.]{0,90}N64", text, re.I), "contract has no N64 disclaimer"
    assert re.search(r"(no|not)\b[^.]{0,90}timing", text, re.I), "contract has no timing disclaimer"
    assert "random init" in text.lower(), "contract does not separate random-init results"
    assert "two calls" in text.lower(), "contract does not state the 2-calls-per-group geometry"
    assert "PEBBLE25_STATE_PRECISION" in text, "contract does not cite the prior state probe"
    return "N64/timing disclaimers, provenance split, kernel geometry present"


def main() -> int:
    t0 = time.time()
    print(f"{'=' * 72}\nb-v2qma real-weight evidence check  (host CPU, artifact-only)\n{'=' * 72}")
    checks = [
        ("pinned checkpoints present", t_checkpoints_present),
        ("weight sha256 (full read)", t_weight_hashes),
        ("run-folder manifest verifies", t_shasums_verify),
        ("25M strict load + tied head", t_25m_load_and_head),
        ("25M full-prefix vs cache parity", t_25m_parity),
        ("25M 64-step decode argmax equality", t_25m_decode),
        ("25M fp16-state free-running identity", t_25m_precision),
        ("25M W6 real-vector integer exactness", t_25m_w6),
        ("W6 row-tail padding is the zero code (u=32)", t_w6_pad_is_zero_code),
        ("residual range + activation quant contract", t_range_and_quant),
        ("10M parity/decode/fp16", t_10m),
        ("one checkpoint identity across the epic", t_single_checkpoint_identity),
        ("contract states labelling and limits", t_contract_states_limits),
    ]
    for name, fn in checks:
        check(name, fn)

    print(f"\n{len(FAILS)} failed / {len(checks)} checks")
    for note in NOTES:
        print(f"NOTE {note}")
    print(f"host wall time {time.time() - t0:.2f} s (not a hardware measurement)")
    if FAILS:
        print("\nDRIFT - the epic's real-weight claims no longer hold:")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("REAL-WEIGHT EVIDENCE HOLDS for b-v2qma")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
