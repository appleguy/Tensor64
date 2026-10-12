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

if __name__=="__main__":
    unittest.main()
