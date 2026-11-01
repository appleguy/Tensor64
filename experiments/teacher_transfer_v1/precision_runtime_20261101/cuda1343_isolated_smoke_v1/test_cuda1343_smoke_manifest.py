"""CPU-only source/receipt integrity fixtures for 2026-11-01 WRX SM89 smoke."""
import hashlib
import json
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
OLD="a3923631af1d06bfb74c9e26f629421451b61c030942949bb55fe0ffe9be9f79"
NEW="ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
OLD_SUP_SHA="48dc69f4cd7bd2016725a5934eb67c8d07d01041d63c9d16fb767ace53341fb5"
OLD_PROD_SHA="753d280d4c90c5d08c5385e03d52f0d665c24791e0279d5b0cefc595ffe10b2f"
OLD_GATE_SHA="eabc464736f35e002a5ff70f4121eb921ba8980cebe798583ae41f305f34d0c5"
NEW_SUP_SHA="616c3ac7a3a5db1a3952e965343cb664045275bdc68522dd41fe158411a7faec"
NEW_PROD_SHA="126e0573c2c07fff806d6e75b077d3ea7f7ea959a9504c8c40555c701f239a75"
NEW_GATE_SHA="d357c48b3b9c536012bccb37344820a7c3430f217084bc039a84685ea7658354"
SRC_SHA="9e2b9a3575a9eba0d972273fafa5acdb5f4b1cabdf1da3423264fb592d63d134"
RESULT_SHA="dda94d2a96d4369bb24108aa511e98e6227eefc73777460c417f10eb76bab62b"
GPU_UUID="GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9"

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def read(name, expected):
    payload=(HERE / name).read_bytes()
    assert sha(payload)==expected, name
    return payload

def one(src, old, new):
    old=old.encode("ascii")
    new=new.encode("ascii")
    assert src.count(old)==1, "Expected one precise source-pin change"
    return src.replace(old,new)

class IsolatedCudaSmokeFixture(unittest.TestCase):
    def test_policy_repin_is_exact(self):
        p=read("policy_repin_receipt.json",
               "6c944c8fd6546121a5715be3f700d2c90d37914d8418bb3f48b1a734c6244a0e")
        obj=json.loads(p)
        self.assertEqual(obj["live_policy_sha256"],NEW)
        self.assertTrue(obj["actual_live_policy_unmodified"])
        producer=read("original_wrx_admitted_receipt_sco301_v10.py",OLD_PROD_SHA)
        expected_prod=one(producer,'POLICY_SHA256 = "'+OLD+'"','POLICY_SHA256 = "'+NEW+'"')
        self.assertEqual(read("wrx_admitted_receipt_sco301_gpu1_cofit_v2.py",NEW_PROD_SHA),expected_prod)
        supervisor=read("original_wrx_gpu_sequence_supervisor_v10.py",OLD_SUP_SHA)
        expected_sup=one(supervisor,
                         "RECEIPT_PRODUCER_SHA256 = '"+OLD_PROD_SHA+"'",
                         "RECEIPT_PRODUCER_SHA256 = '"+NEW_PROD_SHA+"'")
        self.assertEqual(read("gpu_sequence_supervisor_v11_gpu1_cofit_sco301.py",NEW_SUP_SHA),expected_sup)
        gate=read(Path(__file__).resolve().parents[2] /
                  "wrx_gpu1_cofit_v10" / "lfm25_base_vocab16k_heal_gpu1_policy_v2.py",OLD_GATE_SHA)
        expected_gate=one(gate,'WRX_POLICY_SHA256 = "'+OLD+'"',
                          'WRX_POLICY_SHA256 = "'+NEW+'"')
        self.assertEqual(read("lfm25_base_vocab16k_heal_gpu1_policy_v3_cuda1343.py",
                              NEW_GATE_SHA),expected_gate)

    def test_device_receipt_is_minimal_and_scope_bounded(self):
        read("cuda1343_smoke.cu",SRC_SHA)
        data=json.loads(read("cuda_device_smoke_receipt.json",RESULT_SHA))
        self.assertEqual(data["exit_code"],0)
        self.assertEqual(data["physical_gpu_uuid"],GPU_UUID)
        self.assertEqual(data["source_sha256"],SRC_SHA)
        self.assertIn("BF16->FP8: 1.500000",data["stdout"])
        self.assertEqual(data["stderr"],"")
        self.assertFalse(data["any_teacher_model_loaded"])
        self.assertFalse(data["any_model_quantized"])
        self.assertFalse(data["production_maya_changed"])
        self.assertEqual(data["fidelity_scope"],"1-element BF16-to-FP8 conversion only")

if __name__=="__main__":
    unittest.main()
