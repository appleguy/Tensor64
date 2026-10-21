"""(a) With a param_groups property on the bundle, the review tests pass (fix is sufficient).
(b) The existing roundtrip checks compare the pre-step loss, which does not depend on optimizer state."""
import copy, json, sys, unittest
sys.path.insert(0, "/Volumes/NVM/AI Coding Projects/Tensor64")
import experiments.t64_quality.train_t64cs as t
from experiments.t64_quality import test_l18_resume_lr_review_v1 as r
res = {}
# (b) first, on unpatched code: discard state entirely (fresh optimizer) and run the existing check
m = r._model(); x = r.torch.randint(0, 512, (4, 33))
opt = r._opt("normuon", m)
for _ in range(4):
    l = r.torch.nn.functional.cross_entropy(m(x[:, :-1])[0].reshape(-1, 512), x[:, 1:].reshape(-1)); opt.zero_grad(); l.backward(); opt.step()
m2 = copy.deepcopy(m); opt2 = r._opt("normuon", m2)   # NO load_state_dict
l1 = float(r.torch.nn.functional.cross_entropy(m(x[:, :-1])[0].reshape(-1, 512), x[:, 1:].reshape(-1)))
l2 = float(r.torch.nn.functional.cross_entropy(m2(x[:, :-1])[0].reshape(-1, 512), x[:, 1:].reshape(-1)))
res["existing_check_passes_with_state_discarded"] = abs(l1 - l2) < 1e-6
# (a) patch the bundle
t._OptimizerBundle.param_groups = property(lambda s: s.matrix.param_groups + s.adamw.param_groups, lambda s, v: None)
for name in ("test_normuon_resume_mid_schedule_bit_identical", "test_bundle_groups_live_after_load"):
    getattr(r.ResumeContract, name).__unittest_expecting_failure__ = False
res["with_property_fix_normuon_resume_params_differ"] = r._resume_matches("normuon")
s = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(r.ResumeContract))
res["with_property_fix_tests"] = {"run": s.testsRun, "failures": len(s.failures), "errors": len(s.errors)}
print(json.dumps(res, indent=1))
