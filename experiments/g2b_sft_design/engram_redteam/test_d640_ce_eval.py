"""Synthetic tests for the fail-closed D640 CE Engram seam (no model, no data)."""
import copy
import math
import unittest

from experiments.g2b_sft_design.engram_redteam import d640_ce_eval as m


def observed(spec):
    o = {**{k: v for k, v in spec["subject"].items() if k.endswith("_sha256")}, **spec["pins"]}
    o.update(step=1, tokens_seen=1, qat_bits=4, qat_scale="q15", arch_config={}, final_injected_value=0.5)
    return o


def arms():
    rows = lambda x: [dict(id=i, nll=x + i * 0.01) for i in range(5)]
    return {"full_unpatched": dict(rows=rows(1.0)),
            "full_hook": dict(rows=rows(1.0), max_abs_logit_delta_vs_unpatched=0.0, injected_value=0.5),
            "muted_at_final_injected_value": dict(rows=rows(1.1), injected_value=0.5)}


class T(unittest.TestCase):
    def setUp(self):
        self.spec = m.load_spec()

    def test_identity_ok_and_fail_closed(self):
        m.check_identity(self.spec, observed(self.spec))
        for k in ("checkpoint_sha256", "scorer_cond_gap_nll_b_cuda2_py_sha256"):
            o = observed(self.spec); o[k] = "0" * 64
            with self.assertRaises(m.SpecError): m.check_identity(self.spec, o)
        o = observed(self.spec); del o["final_injected_value"]
        with self.assertRaises(m.SpecError): m.check_identity(self.spec, o)

    def test_arms_gates(self):
        m.check_arms(self.spec, arms())
        a = arms(); a["full_hook"]["max_abs_logit_delta_vs_unpatched"] = 1e-3
        with self.assertRaises(m.SpecError): m.check_arms(self.spec, a)
        a = arms(); a["muted_at_final_injected_value"]["injected_value"] = 0.4
        with self.assertRaises(m.SpecError): m.check_arms(self.spec, a)
        a = arms(); a["muted_at_final_injected_value"]["rows"].reverse()
        with self.assertRaises(m.SpecError): m.check_arms(self.spec, a)
        a = arms(); del a["muted_at_final_injected_value"]
        with self.assertRaises(m.SpecError): m.check_arms(self.spec, a)

    def test_paired_delta_and_eos(self):
        a = arms()
        r = m.paired_delta(a["full_hook"]["rows"], a["muted_at_final_injected_value"]["rows"], "nll")
        self.assertAlmostEqual(r["mean"], 0.1); self.assertGreater(r["lo"], 0)
        with self.assertRaises(m.SpecError): m.paired_delta(a["full_hook"]["rows"][:4], a["full_hook"]["rows"][1:5], "nll")
        e = m.eos_by_label([dict(id=1, label="gate", eos_nats=2.0), dict(id=2, label="gate", eos_nats=4.0), dict(id=3, label="x", eos_nats=1.0)])
        self.assertEqual(e["gate"]["mean_eos_nats"], 3.0)
        self.assertAlmostEqual(m.bpb(math.log(2) * 8, 8), 1.0)


if __name__ == "__main__":
    unittest.main()
