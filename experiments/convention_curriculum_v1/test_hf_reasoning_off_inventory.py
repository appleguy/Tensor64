#!/usr/bin/env python3
"""Deterministic CPU-only fixtures for offline reasoning-off inventory."""
from pathlib import Path
import struct
import tempfile
import unittest

import hf_reasoning_off_inventory as inventory


class CapabilityInventoryTests(unittest.TestCase):
    def test_explicit_template_has_highest_local_confidence(self):
        sample = """{% if enable_thinking is defined and enable_thinking is false %}
{{- '<think></think>' }}
{% else %}
{{- '<think>' }}
{% endif %}"""
        result, _ = inventory.decide("community/Qwen3.8-27B", sample, ["chat_template.jinja"])
        self.assertEqual(result, "switch_in_local_template")

    def test_vendor_family_without_local_template_is_not_verified(self):
        result, _ = inventory.decide("community/Qwen3.8-27B", "", ["config.json"])
        self.assertEqual(result, "switch_documented_family")

    def test_readme_claim_is_not_executable_template(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "README.md").write_text("Use {% if enable_thinking is false %} in requests.")
            (p / "tokenizer_config.json").write_text('{"model_max_length":8192}')
            content, files = inventory.collect_text_metadata(p)
            result, _ = inventory.decide("anonymous/UnknownInstruct", content, files)
            self.assertEqual(result, "unknown")

    def test_reasoning_only_overrides_a_community_template(self):
        result, _ = inventory.decide(
            "LiquidAI/LFM2.5-24B-A2B",
            "{% if enable_thinking is false %}x{% endif %}", ["chat_template.jinja"])
        self.assertEqual(result, "reasoning_only")

    def test_base_excluded_even_when_family_switchable(self):
        result, _ = inventory.decide(
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16", "", [])
        self.assertEqual(result, "base_not_candidate")

    def test_gguf_header_reads_only_selected_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "sample.gguf"
            def string(s):
                v = s.encode()
                return struct.pack("<Q", len(v)) + v
            raw = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
            raw += string("general.name") + struct.pack("<I", 8) + string("Example")
            raw += string("tokenizer.chat_template") + struct.pack("<I", 8)
            raw += string("{% if enable_thinking is false %}direct{% endif %}")
            p.write_bytes(raw)
            result = inventory.GGUFHeader(p).scan()
            self.assertEqual(result["general.name"], "Example")
            self.assertIn("enable_thinking is false", result["tokenizer.chat_template"])


if __name__ == "__main__":
    unittest.main()
