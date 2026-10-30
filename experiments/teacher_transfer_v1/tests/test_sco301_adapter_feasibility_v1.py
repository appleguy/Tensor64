"""CPU-only source header scope tests; no torch/model/GPU."""
import json,struct,tempfile,unittest
from pathlib import Path
from experiments.teacher_transfer_v1 import sco301_adapter_feasibility_v1 as s
class AdapterFeasibilityTests(unittest.TestCase):
    def build(self,root):
        names=[]
        for i in range(24):
            if i<6:
                for part in ("q_proj","k_proj","v_proj","out_proj"):
                    names.append(f"model.layers.{i}.self_attn.{part}.weight")
            if i<18:
                for part in ("in_proj","out_proj"):
                    names.append(f"model.layers.{i}.conv.{part}.weight")
        assert len(names)==60
        index={"weight_map":{name:"fixture.safetensors" for name in names}}
        (root/"model.safetensors.index.json").write_text(json.dumps(index))
        hdr={name:{"dtype":"BF16","shape":[2048,2048],"data_offsets":[0,0]} for name in names}
        content=json.dumps(hdr).encode("utf-8")
        (root/"fixture.safetensors").write_bytes(struct.pack("<Q",len(content))+content)
        return root/"model.safetensors.index.json"
    def test_realistic_target_counts_and_rank_scaling(self):
        with tempfile.TemporaryDirectory() as temp:
            idx=self.build(Path(temp))
            a=s.proposal(idx,8);b=s.proposal(idx,16);c=s.proposal(idx,32)
            self.assertEqual(a["totals"]["attention_qkv_out"]["matrices"],24)
            self.assertEqual(a["totals"]["convolution_in_out"]["matrices"],36)
            self.assertEqual(b["selected_attention_conv_params"],2*a["selected_attention_conv_params"])
            self.assertEqual(c["selected_attention_conv_params"],4*a["selected_attention_conv_params"])
            self.assertFalse(any("expert" in row["name"] for group in a["targets"].values() for row in group))
    def test_missing_weight_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            idx=self.build(Path(temp))
            (Path(temp)/"fixture.safetensors").unlink()
            with self.assertRaisesRegex(ValueError,"missing safetensors shard"):
                s.proposal(idx,16)
    def test_unsupported_rank_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            idx=self.build(Path(temp))
            with self.assertRaisesRegex(ValueError,"unsupported LoRA rank"):
                s.proposal(idx,64)
if __name__=="__main__":unittest.main()
