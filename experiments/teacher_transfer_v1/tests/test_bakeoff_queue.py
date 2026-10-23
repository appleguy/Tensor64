import json
import sys

import pytest

import bakeoff_queue as bq
import teacher_bpb as tb

STUB = '''
import json, sys
a = sys.argv
get = lambda k: a[a.index(k) + 1]
label = get("--model-dir")
if "boom" in label:
    sys.stderr.write("CUDA out of memory: tried to allocate 40 GiB\\n"); sys.exit(1)
bits = 900.0 if "good" in label else 1100.0
pw = [{"sha16": f"w{i}", "bytes": 1000, "tokens": 250, "bits": bits + 10 * i, "top32_mean": 0.8} for i in range(6)]
json.dump({"bits_per_byte": sum(p["bits"] for p in pw) / 6000, "prefill_logit_tokens_per_s": 1234.0,
           "peak_memory": {"kind": "cuda_max_memory_allocated", "bytes": 1}, "quant": get("--quant"), "per_window": pw},
          open(get("--out"), "w"))
'''


def _manifest(labels):
    return {"sets": ["a.jsonl", "b.jsonl"], "defaults": {"device": "cpu", "dtype": "fp32"},
            "models": [{"label": l, "model_dir": l, "revision_hash": "r", "quant": "nf4" if "good" in l else "none"} for l in labels]}


def test_queue_runs_each_once_records_failure_and_compares(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    st = bq.run_queue(_manifest(["good_a", "boom_b", "worse_c"]), tmp_path / "out", scorer=stub, timeout=60)
    assert [st[k]["state"] for k in ("good_a", "boom_b", "worse_c")] == ["ok", "failed", "ok"]
    failed = json.loads((tmp_path / "out" / "boom_b.FAILED.json").read_text())
    assert "CUDA out of memory" in "\n".join(failed["log_tail"]) and failed["why"] == "exit 1"
    assert st["good_a"]["quant"] == "nf4" and st["good_a"]["tok_per_s"] == 1234.0
    cmp_txt = (tmp_path / "out" / "compare.txt").read_text().splitlines()
    assert cmp_txt[0].startswith("good_a") and "worse_c" in cmp_txt[1] and "boom_b" not in "".join(cmp_txt)


def test_resume_skips_finished_and_does_not_retry_failures_silently(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    out = tmp_path / "out"
    bq.run_queue(_manifest(["good_a"]), out, scorer=stub, timeout=60)
    st = bq.run_queue(_manifest(["good_a", "worse_c"]), out, scorer=stub, resume=True, timeout=60)
    assert st["good_a"]["state"] == "skipped_done" and st["worse_c"]["state"] == "ok"


def test_timeout_is_a_failure_not_a_hang(tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text("import time; time.sleep(30)")
    st = bq.run_queue(_manifest(["good_a"]), tmp_path / "out", scorer=slow, timeout=1)
    assert st["good_a"]["state"] == "failed" and "timeout" in st["good_a"]["why"]


def test_command_carries_quant_dump_and_sets_in_order(tmp_path):
    cfg = {"label": "x", "model_dir": "m", "revision_hash": "r", "quant": "int8", "dump_topk": 64, "device": "cuda:0"}
    cmd = bq.build_cmd("py", tmp_path / "s.py", cfg, ["f.jsonl", "w.jsonl"], tmp_path / "x.json")
    assert cmd[cmd.index("--quant") + 1] == "int8" and cmd[cmd.index("--dump-topk") + 1] == "64"
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--set"] == ["f.jsonl", "w.jsonl"]


def test_loader_passes_bnb_config_and_device_map(monkeypatch):
    seen = {}

    class Dummy:
        def eval(self):
            return self

    import transformers
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda path, **kw: (seen.update(kw), Dummy())[1])
    tb.load_hf_causal_lm("m", "bf16", "cuda:0", "nf4")
    q = seen["quantization_config"]
    assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4" and seen["device_map"] == {"": "cuda:0"}
    tb.load_hf_causal_lm("m", "bf16", "cuda:0", "int8")
    assert seen["quantization_config"].load_in_8bit
    with pytest.raises(ValueError):
        tb.load_hf_causal_lm("m", "bf16", "cuda:0", "fp4x")
