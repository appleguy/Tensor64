"""Pins the cost-model cells quoted by the queue-C 'what to distill on' report (ANALYTIC arithmetic only)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import distill_data_cost_model as m

HERE = Path(__file__).resolve().parents[1]
T = m.table()


@pytest.mark.parametrize("key,want,tol", [
    ("qwen_cache_hours", 2.104, 0.001),
    ("qwen_generate_3090_proxy_hours", 14.11, 0.01),
    ("nemotron_generate_hours", 6.18, 0.01),
    ("gemma_generate_hours", 7.16, 0.01),
    ("nemotron_generate_hours_yield_0_5", 12.36, 0.01),
    ("gemma_generate_hours_yield_0_5", 14.31, 0.01),
    ("payload_gb_selected", 1.92, 0.001),
    ("valid_positions_at_replay_mask", 7.943e6, 1e3),
    ("queries_for_10m_valid", 12.59e6, 1e4),
    ("hours_for_10m_valid", 2.65, 0.01),
    ("payload_gb_for_10m_valid", 2.417, 0.001),
    ("prompt_hours_nemotron_pp", 0.289, 0.001),
    ("prompt_hours_gemma_pp", 0.279, 0.001),
    ("qwen_cache_hours_41_6m", 8.754, 0.001),
    ("payload_gb_41_6m", 7.987, 0.001),
    ("qwen_cache_hours_650m", 136.78, 0.01),
    ("payload_gb_650m", 124.8, 0.01),
    ("amortized_hours_per_seed_3_seeds", 0.701, 0.001),
])
def test_report_cell(key, want, tol):
    assert T[key] == pytest.approx(want, abs=tol)


def test_prompt_calls_and_tokens():
    assert T["prompt_calls_128_tok"] == 39063
    assert T["prompt_tokens_256_prefix"] == 10_000_128


def test_full_coverage_is_five_times_the_report_dose():
    # The repo's KD design applies the loss over every labelled position; the report's 20% selection is a 5x smaller dose.
    assert T["qwen_cache_hours_full_coverage_n"] == pytest.approx(5 * T["qwen_cache_hours"], rel=1e-12)
    assert T["qwen_cache_hours_full_coverage_n"] == pytest.approx(10.52, abs=0.01)


def test_hours_scale_linearly_and_yield_inverts():
    assert m.hours_cache(2e6, 100.0) == pytest.approx(2 * m.hours_cache(1e6, 100.0))
    assert m.hours_generate(1e6, 100.0, yield_=0.5) == pytest.approx(2 * m.hours_generate(1e6, 100.0))


def test_cli_matches_module():
    out = subprocess.run([sys.executable, str(HERE / "distill_data_cost_model.py")], check=True, capture_output=True, text=True).stdout
    assert json.loads(out)["table"]["qwen_cache_hours"] == pytest.approx(T["qwen_cache_hours"])
