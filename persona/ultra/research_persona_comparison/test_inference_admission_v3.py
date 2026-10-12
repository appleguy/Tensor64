"""Local-executor lease policy tests. Absolutely no network requests."""
import datetime
import importlib.util
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("runner_admission",HERE/"run_admitted_inference_v3.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
NOW=datetime.datetime(2026,10,12,13,0,tzinfo=datetime.timezone.utc)

def lease(**overrides):
    fields=dict(status="EXPLICIT_IDLE_LEASE_GRANTED",
                lease_owner="persona-coordinator-v3",
                machine="Mac-Pro",
                model_id="verified-installed-model",
                checkpoint_sha256="f"*64,
                lease_expires_utc="2026-10-12T13:30:00Z",
                workloads_checked_utc="2026-10-12T12:58:00Z",
                endpoint_url="http://127.0.0.1:18167/v1/chat/completions",
                max_requests=8,preserve_existing_agents=True)
    fields.update(overrides)
    return fields

class AdmissionTests(unittest.TestCase):
    def test_verified_time_limited_lease(self):
        self.assertTrue(m.admit(lease(),when=NOW))

    def test_no_lease_denies(self):
        with self.assertRaises(ValueError):
            m.admit(lease(status="NOT_ADMITTED"),when=NOW)

    def test_stale_snapshot_denies(self):
        with self.assertRaises(ValueError):
            m.admit(lease(workloads_checked_utc="2026-10-12T12:40:00Z"),when=NOW)

    def test_expired_lease_denies(self):
        with self.assertRaises(ValueError):
            m.admit(lease(lease_expires_utc="2026-10-12T12:59:00Z"),when=NOW)

    def test_remote_hostname_denies(self):
        for url in ("https://evil.example/v1/chat/completions",
                    "http://localhost:18167/v1/chat/completions",
                    "http://0.0.0.0:18167/v1/chat/completions",
                    "http://127.0.0.1:18167/v1/chat/completions?q=1",
                    "http://127.0.0.1:18167/v1/completions"):
            with self.subTest(url=url),self.assertRaises(ValueError):
                m.admit(lease(endpoint_url=url),when=NOW)

    def test_refuse_unbounded_requests(self):
        for n in (0,73,10000):
            with self.subTest(n=n),self.assertRaises(ValueError):
                m.admit(lease(max_requests=n),when=NOW)

    def test_noninterference_mandatory(self):
        with self.assertRaises(ValueError):
            m.admit(lease(preserve_existing_agents=False),when=NOW)

    def test_models_readonly_endpoint(self):
        self.assertEqual(m.models_endpoint(lease()["endpoint_url"]),
                         "http://127.0.0.1:18167/v1/models")


class PayloadAndEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location(
            "request_builder", HERE/"build_proactive_requests_v3.py")
        cls.b=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.b)

    def test_original_request_sha_is_valid(self):
        request=self.b.build("sanity")[0]
        self.assertTrue(m.validate_request_payload(request))

    def test_tampered_prompt_is_rejected(self):
        request=self.b.build("sanity")[0]
        request["messages"][-1]["content"]="Unapproved prompt swap"
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            m.validate_request_payload(request)

    def test_sampling_settings_must_match_stage(self):
        request=self.b.build("compact")[0]
        request["settings"]["max_tokens"]=48
        with self.assertRaisesRegex(ValueError,"sampling"):
            m.validate_request_payload(request)

    def test_malformed_chat_rejected(self):
        request=self.b.build("sanity")[0]
        request["messages"][-1]="not a message"
        with self.assertRaisesRegex(ValueError,"Malformed"):
            m.validate_request_payload(request)

    def test_model_mismatch_and_missing_model_rejected(self):
        response={"model":"wrong","choices":[{"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}]}
        with self.assertRaisesRegex(ValueError,"model identity"):
            m.validate_completion(response,"expected")
        del response["model"]
        with self.assertRaisesRegex(ValueError,"model identity"):
            m.validate_completion(response,"expected")

    def test_wrong_role_and_empty_text_rejected(self):
        response={"model":"expected","choices":[{"message":{"role":"user","content":"Hi"},"finish_reason":"stop"}]}
        with self.assertRaisesRegex(ValueError,"assistant-role"):
            m.validate_completion(response,"expected")
        response["choices"][0]["message"]={"role":"assistant","content":" "}
        with self.assertRaisesRegex(ValueError,"Empty"):
            m.validate_completion(response,"expected")

    def test_finish_reason_required(self):
        response={"model":"expected","choices":[{"message":{"role":"assistant","content":"Hi"},"finish_reason":None}]}
        with self.assertRaisesRegex(ValueError,"finish reason"):
            m.validate_completion(response,"expected")

    def test_redirect_prohibited_without_any_network(self):
        req=object()
        with self.assertRaisesRegex(ValueError,"Redirect denied"):
            m.BlockRedirects().redirect_request(req,None,302,"Found",{},"https://example.com/")


if __name__=="__main__":
    unittest.main()
