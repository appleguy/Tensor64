"""Q4: argv for rows without optimizer keys is byte-identical between b2a6af9~1 and HEAD queue; show new normuon argv; validation cases."""
import copy, importlib.util, json, sys
sys.path.insert(0, "/Volumes/NVM/AI Coding Projects/Tensor64")
spec = importlib.util.spec_from_file_location("queue_old", "/Volumes/NVM/AI Agent Runtime/tmp/t64-l18rev/old/x/queue_old.py")
qo = importlib.util.module_from_spec(spec); spec.loader.exec_module(qo)
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as qn
ARCH = {"d_model": 512}
TRS = [{}, {"steps": 100}, {"compile": "model", "python": "/py"}, {"compile": "block", "python": "/py", "compile_mode": "max-autotune-no-cudagraphs"},
       {"lr_schedule": "wsd", "wsd_cooldown_frac": 0.2, "engram_lr_mult": 3.0, "seed": 7, "device_telemetry": True},
       {"extra_corpus_roots": ["/a"], "extra_ckpt_steps": [10, 20], "mix": "general=1.0"}]
res = {"rows": []}
for i, tr in enumerate(TRS):
    ent = {"id": f"R{i}", "arch": ARCH, "train": tr}
    for q in (qo, qn):
        q.validate_append_entry(copy.deepcopy(ent), set()); q.register_appended({"appended": {ent["id"]: copy.deepcopy(ent)}})
    row = {"id": ent["id"], "run": ent["id"], "kind": "train"}
    a, b = qo.command(row), qn.command(row)
    res["rows"].append({"train": tr, "argv_identical": a == b and json.dumps(a).encode() == json.dumps(b).encode()})
ent = {"id": "N", "arch": ARCH, "train": {"compile": "model", "python": "/py", "optimizer": "normuon", "muon_lr_mult": 1.5}}
qn.validate_append_entry(ent, set()); qn.register_appended({"appended": {"N": ent}})
res["normuon_argv_tail"] = qn.command({"id": "N", "run": "N", "kind": "train"})[-6:]
cases = {"muon": {"compile": "model", "python": "/py", "optimizer": "muon"},
         "normuon_no_compile": {"optimizer": "normuon"}, "normuon_compile_off": {"optimizer": "normuon", "compile": "off"},
         "mult_without_normuon": {"compile": "model", "python": "/py", "muon_lr_mult": 1.0},
         "mult_with_explicit_adamw": {"compile": "model", "python": "/py", "optimizer": "adamw", "muon_lr_mult": 1.0},
         "mult_zero": {"compile": "model", "python": "/py", "optimizer": "normuon", "muon_lr_mult": 0},
         "optimizer_empty": {"optimizer": ""}, "explicit_adamw_no_compile": {"optimizer": "adamw"}}
res["validation"] = {}
for k, tr in cases.items():
    try: qn.validate_append_entry({"id": "V" + k, "arch": ARCH, "train": tr}, set()); res["validation"][k] = "accepted"
    except ValueError as e: res["validation"][k] = "ValueError: " + str(e)[:90]
qn.register_appended({"appended": {"E": {"id": "E", "arch": ARCH, "train": {"optimizer": "adamw"}}}})
qo.register_appended({"appended": {"E": {"id": "E", "arch": ARCH, "train": {}}}})
res["explicit_adamw_argv_equals_old_default"] = qn.command({"id": "E", "run": "E", "kind": "train"}) == qo.command({"id": "E", "run": "E", "kind": "train"})
res["queue_imports_torch"] = "torch" in sys.modules
print(json.dumps(res, indent=1))
