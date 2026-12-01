#!/usr/bin/env python3
"""Validate the source-frozen, two-part DeepSeek continuation. No network or inference."""
import datetime as dt
import hashlib
import json
import pathlib
import re

root = pathlib.Path(__file__).resolve().parent
read = lambda name: (root / name).read_bytes()
sha = lambda data: hashlib.sha256(data).hexdigest()
session_raw = read("OPENCODE_SESSION_EXPORT.private.json")
session = json.loads(session_raw)
log_raw = read("REVIEW_4090_EXPLICIT_OUTPUT.private.jsonl")
events = [json.loads(line) for line in log_raw.splitlines() if line.strip()]
info, messages = session["info"], session["messages"]
assert info["id"] == "ses_tensor64_senior_deepseek_v41_max_20261031_v2"
assert info["outcome"] == "succeeded" and messages[-1]["type"] == "idle"
assert info["model"]["id"] == "wrx80/deepseek-v4.1-flash-maya-s-4090"
assert info["model"]["variant"] == "max"
assert [(i, m["finish"]) for i, m in enumerate(messages)
        if m["type"] == "assistant" and m["finish"] in ("length", "stop")][-2:] == [(13, "length"), (15, "stop")]
a, b = messages[13], messages[15]
assert messages[14]["type"] == "synthetic"
for msg in (a, b):
    assert msg["model"]["id"] == info["model"]["id"]
    assert msg["model"]["variant"] == "max"
    assert len([x for x in msg["content"] if x["type"] == "text"]) == 1
part_a, part_b = ([x["text"] for x in m["content"] if x["type"] == "text"][0] for m in (a, b))
event_texts = [e["part"]["text"] for e in events if e["type"] == "text"]
assert event_texts == [part_a, part_b], "OpenCode export must match recorded streamed text"
assert len([e for e in events if e["type"] == "step_finish" and e["part"]["reason"] == "length"]) == 1
assert part_a.startswith("# Tensor64 Independent Senior Review")
assert part_a.count("**D4.") == 1 and part_b.startswith("Resuming at **D4**")
assert "**D4." in part_b and "## 2." in part_b
prefix = part_a.split("**D4.", 1)[0].rstrip()
continuation = part_b[part_b.index("**D4."):].strip()
joined = prefix + "\n\n" + continuation
assert joined.count("**D4.") == 1
for n in range(1, 6):
    assert len(re.findall(r"(?m)^#{1,4}\s+" + str(n) + r"[.):]\s+", joined)) == 1, f"Section {n} missing/repeated"
for n in range(1, 6):
    assert joined.count(f"**D{n}.") == 1, f"D{n} missing/repeated"
for cls in ("PHYS", "HOST", "SIM", "ANALYTIC", "ADVICE"):
    assert re.search(r"\b" + cls + r"\b", joined), cls
assert "Overall confidence [ADVICE]" in joined[-800:]
assert len(joined) > 16000 and len(joined) < 50000
assert joined.count("packet §") >= 5
receipt = json.loads(read("SOURCE_RECEIPT.json"))
assert len(read("EVIDENCE_PACKET_v1.md")) == 38369
assert sha(read("EVIDENCE_PACKET_v1.md")) == receipt["source_sha256"]
assert sha(read("DEEPSEEK_PROMPT.txt")) == receipt["prompt_sha256"]
assert receipt["source_sha256"] == "4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6"
source = read("EVIDENCE_PACKET_v1.md").decode()
for grounded in ("7,597,480", "7,618,456", "20,976", "14,795,024", "248,320"):
    assert grounded in source and grounded in joined, grounded
tools = [x for m in messages for x in m.get("content", []) if x["type"] == "tool"]
assert len(tools) == 1 and tools[0]["name"] == "read"
assert tools[0]["state"]["status"] == "completed"
assert pathlib.Path(tools[0]["state"]["input"]["path"]).resolve() == (root / "EVIDENCE_PACKET_v1.md").resolve()
config = json.loads(read("config/opencode/opencode.json"))
model_config = config["provider"]["native-fleet"]["models"]["wrx80/deepseek-v4.1-flash-maya-s-4090"]
assert model_config["limit"]["context"] == 98304
assert model_config["limit"]["output"] >= 40960
assert model_config["options"]["reasoningEffort"] == "max"
assert config["compaction"]["auto"] is True
report = root / "DEEPSEEK_MAYA_S_MAX_REVIEW_v1.md"
record = root / "DEEPSEEK_MAYA_S_MAX_REVIEW_v1.receipt.json"
assert not report.exists() and not record.exists(), "Never overwrite published or sealed output"
preface = (
    "# Independent Tensor64 senior review: DeepSeek V4.1 Maya-S, Max\n\n"
    "**Overall classification: ADVICE.** This is model-generated review, not new N64 physical measurements. "
    "PHYS/HOST/SIM describe observations *reported by the frozen packet*, ANALYTIC denotes calculations, "
    "and ADVICE denotes recommendations. Verify each underlying source before implementing.\n\n"
    "**Provenance:** OpenCode resumed the existing 3090-origin session on RTX 4090. "
    "The 8,192-token first output segment hit a length cap; the final Max continuation finished with STOP. "
    "Those two text segments have been joined at D4, removing only the incomplete duplicated D4 prefix. "
    "No private reasoning blocks are included.\n\n"
    f"**Frozen source SHA-256:** \`{receipt['source_sha256']}\`. "
    f"**Frozen prompt SHA-256:** \`{receipt['prompt_sha256']}\`.\n\n---\n\n"
)
body = (preface + joined + "\n").encode()
report.write_bytes(body)
summary = {
    "status": "source-and-format-qualified; conclusions remain ADVICE",
    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "session_id": info["id"], "session_outcome": info["outcome"],
    "provider_route": info["model"]["providerID"],
    "model_id": info["model"]["id"], "variant_recorded": info["model"]["variant"],
    "source_sha256": receipt["source_sha256"], "prompt_sha256": receipt["prompt_sha256"],
    "private_export_sha256": sha(session_raw), "event_log_sha256": sha(log_raw),
    "segments": [{"message_index": 13, "finish": "length", "text_sha256": sha(part_a.encode())},
                 {"message_index": 15, "finish": "stop", "text_sha256": sha(part_b.encode())}],
    "only_recorded_tool": "read EVIDENCE_PACKET_v1.md, completed",
    "classification": "ADVICE", "section_count": 5,
    "report_sha256": sha(body), "report_bytes": len(body),
    "context": model_config["limit"]["context"], "output_cap_configured": model_config["limit"]["output"],
    "compaction_configured": config["compaction"], "compaction_trigger_tested": False,
    "original_extraction": "remove truncated D4 fragment from length part, use complete D4 from stop part",
    "caveats": ["source fidelity and format checked, not independent hardware acceptance",
                "source packet already included historical Sol/Astra advice",
                "model identity and effort from OpenCode recorded metadata; no independent provider attestation"],
}
record.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: summary[k] for k in ("status", "model_id", "variant_recorded", "section_count", "report_sha256", "report_bytes", "session_outcome")}, indent=2))
