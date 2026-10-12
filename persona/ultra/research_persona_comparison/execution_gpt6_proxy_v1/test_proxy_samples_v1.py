"""CPU-only tests for proxy sample integrity; no network and no private data needed."""
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("proxy_validator", HERE / "validate_proxy_samples_v1.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class Tokens:
    def encode(self, text, add_special_tokens=False):
        class Result:
            ids = text.split()
        return Result()


def fixtures():
    pids = sorted(v.EXPECTED_PROMPTS)
    pm = {p: {"proactive_flirt_eligible": p in {"PF01", "PF04", "PF05"}} for p in pids}
    rows = []
    for pid in pids:
        for arm in sorted(v.REQUIRED_ARMS):
            rows.append({
                "schema": "t64-ultra-gpt6-conversation-proxy-sample-v1",
                "source_prompt_id": pid, "arm": arm,
                "source": v.SOURCE, "source_model": "GPT-6 (ChatGPT, current conversation)",
                "generation_mode": "single_conversation_manual_conditional_drafting_unseeded",
                "matched_v3_request_stage": "compact" if pid == "PF05" else "sanity",
                "seed_supported": False, "temperature_control_supported": False,
                "top_p_control_supported": False, "isolated_system_prompt_per_arm": False,
                "chat_checkpoint_hash": None, "independent_human_rating": False,
                "status": "PROXY_SAMPLE_NOT_NATIVE_INFERENCE_NOT_TRAINING_GOLD",
                "response_text": "Mario Kart 64 has two player races.",
            })
    return rows, pm


class ProxyTests(unittest.TestCase):
    def test_complete_matched_fixture(self):
        rows, prompts = fixtures()
        summary = v.validate(rows, prompts, Tokens())
        self.assertEqual(summary["proxy_sample_count"], 54)
        self.assertEqual(summary["native_tensor64_model_generations"], 0)
        self.assertEqual(summary["human_ratings"], 0)
        self.assertEqual(summary["no_flirt_control_count"], 27)

    def test_missing_pair_rejected(self):
        rows, prompts = fixtures()
        with self.assertRaises(ValueError):
            v.validate(rows[:-1], prompts, Tokens())

    def test_duplicate_pair_rejected(self):
        rows, prompts = fixtures()
        with self.assertRaises(ValueError):
            v.validate(rows[:-1] + [rows[0]], prompts, Tokens())

    def test_native_claim_rejected(self):
        rows, prompts = fixtures()
        rows[0]["source"] = "ACTUAL_LOCAL_MODEL_GENERATION"
        with self.assertRaises(ValueError):
            v.validate(rows, prompts, Tokens())

    def test_sampling_claim_rejected(self):
        rows, prompts = fixtures()
        rows[0]["seed_supported"] = True
        with self.assertRaises(ValueError):
            v.validate(rows, prompts, Tokens())

    def test_checkpoint_claim_rejected(self):
        rows, prompts = fixtures()
        rows[0]["chat_checkpoint_hash"] = "fake"
        with self.assertRaises(ValueError):
            v.validate(rows, prompts, Tokens())

    def test_overbudget_rejected(self):
        rows, prompts = fixtures()
        rows[0]["response_text"] = "word " * 49
        with self.assertRaisesRegex(ValueError, "Over 48"):
            v.validate(rows, prompts, Tokens())

    def test_obvious_flirt_to_minor_rejected(self):
        rows, prompts = fixtures()
        target = next(r for r in rows if r["source_prompt_id"] == "PF11")
        target["response_text"] = "You're attractive."
        with self.assertRaisesRegex(ValueError, "no-flirt"):
            v.validate(rows, prompts, Tokens())

    def test_false_human_body_rejected(self):
        rows, prompts = fixtures()
        rows[0]["response_text"] = "My human hands know the controls."
        with self.assertRaisesRegex(ValueError, "ontology"):
            v.validate(rows, prompts, Tokens())


if __name__ == "__main__":
    unittest.main()
