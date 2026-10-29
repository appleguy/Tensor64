#!/usr/bin/env python3
"""Host regression for tolerant Q6 failure classification."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diagnose_q6_failure import diagnose  # noqa: E402


def test_classifies_as_mismatch_instability_and_stable_n_without_acceptance() -> None:
    lines = [
        "T64MPQ,START,rows=32,m_values=1:2:4:8",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=A,trial=0,commands=8,ticks=10,hash=00000001,errors=64",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=A,trial=3,commands=8,ticks=11,hash=00000002,errors=64",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=S,trial=1,commands=8,ticks=12,hash=00000003,errors=64",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=S,trial=2,commands=8,ticks=12,hash=00000003,errors=64",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=N,trial=0,commands=8,ticks=3,hash=00000004,errors=0",
        "T64MPQ,SAMPLE,fixture=0,m=2,schedule=N,trial=1,commands=8,ticks=3,hash=00000004,errors=0",
        "T64MPQ,DONE,ok=0,samples=5",
    ]
    result = diagnose(("\n".join(lines) + "\n").encode())
    classes = {item["class"] for item in result["invariants"]}
    assert result["acceptance_status"] == "INCOMPLETE_OR_FAILED"
    assert result["observed_sample_count"] == 6
    assert result["done_sample_count_matches_observed"] is False
    assert "N_STABLE_CONTROL" in classes
    assert "AS_ORACLE_MISMATCH" in classes
    assert "AS_REPEAT_HASH_INSTABILITY" in classes
    assert "AS_SCHEDULE_HASH_DIVERGENCE" in classes


def test_rejects_bad_sample_and_never_accepts_missing_done() -> None:
    missing_done = (
        "T64MPQ,START,rows=32\n"
        "T64MPQ,SAMPLE,fixture=0,m=1,schedule=N,trial=0,commands=8,ticks=1,hash=12345678,errors=0\n"
    ).encode()
    result = diagnose(missing_done)
    assert result["acceptance_status"] == "INCOMPLETE_OR_FAILED"
    assert result["done"] is None

    bad_sample = (
        "T64MPQ,START,rows=32\n"
        "T64MPQ,SAMPLE,fixture=0,m=3,schedule=N,trial=0,commands=8,ticks=1,hash=12345678,errors=0\n"
    ).encode()
    try:
        diagnose(bad_sample)
    except ValueError as exc:
        assert "invalid SAMPLE" in str(exc)
    else:
        raise AssertionError("invalid M unexpectedly accepted")


if __name__ == "__main__":
    test_classifies_as_mismatch_instability_and_stable_n_without_acceptance()
    test_rejects_bad_sample_and_never_accepts_missing_done()
    print("PASS Q6 forensic failure invariants and incomplete-status guard")
