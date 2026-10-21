"""Deterministic, host-only Neural Life gates. Run with OPENBLAS_NUM_THREADS=1."""
import json
import unittest
from pathlib import Path
import numpy as np
import life


class NeuralLifeTests(unittest.TestCase):
    def test_model_dimensions_and_heldout(self):
        with np.load(life.weights_path()) as w:
            self.assertEqual(w["w1"].shape,(18,40))
            self.assertEqual(w["w2"].shape,(40,8))
            self.assertEqual(w["w1"].dtype,np.int8)
            self.assertEqual(w["w2"].dtype,np.int8)
        m=json.loads((life.HERE/"training_metrics.json").read_text())
        self.assertEqual(m["learned_int8_weights"],1040)
        self.assertLess(m["quantized_ratio_to_zero"],.01)

    def test_reproducible_q8_rollout(self):
        for name in life.MODES:
            a=life.World(name,17,True,True)
            b=life.World(name,17,True,True)
            for _ in range(240):a.step();b.step()
            self.assertEqual(life.summary(a)["sha256"],life.summary(b)["sha256"])
            self.assertTrue(np.isfinite(a.state).all())

    def test_intervention_changes_ecology(self):
        a=life.World("bloom",17,True,True)
        b=life.World("bloom",17,True,True)
        for _ in range(200):a.step();b.step()
        a.disturb("damage",16,16,5)
        self.assertGreater(np.max(np.abs(a.state-b.state)),.1)
        for _ in range(90):a.step();b.step()
        self.assertGreater(np.max(np.abs(a.state-b.state)),.01)
        self.assertTrue(np.isfinite(a.state).all())

    def test_long_horizon_hybrid_survival_and_distinctions(self):
        fields=[]
        for mode in life.MODES:
            w=life.World(mode,17,True,True)
            for _ in range(750):w.step()
            self.assertGreater(float(w.state[:,:,1].std()),.02,mode)
            fields.append(w.state[:,:,1])
        self.assertGreater(float(np.mean(abs(fields[0]-fields[1]))),.03)
        self.assertGreater(float(np.mean(abs(fields[1]-fields[2]))),.03)

    def test_native_integer_frontend_parity(self):
        """Native Q7 truncation should closely track the host Q8-float contract.
        The C implementation itself still requires emulator/physical execution."""
        with np.load(life.weights_path()) as w:
            w1=w["w1"].astype(np.float32)
            w2=w["w2"].astype(np.float32)
            s1=float(w["s1"]);s2=float(w["s2"])
            b1=w["b1"];b2=w["b2"];scale=w["scale"]
        world=life.World("bloom",17,True,True)
        x=life.features(world.state,"bloom")*scale
        float_pred=(np.maximum(x@(w1*s1)+b1,0)@(w2*s2)+b2)*.2
        q=np.trunc(x*128).clip(-32768,32767).astype(np.int16)
        native_pred=(np.maximum((q.astype(np.int32)@w1).astype(np.float32)*(s1/128)+b1,0)@(w2*s2)+b2)*.2
        self.assertLess(float(np.max(abs(float_pred-native_pred))),.002)


if __name__=="__main__":
    unittest.main()
