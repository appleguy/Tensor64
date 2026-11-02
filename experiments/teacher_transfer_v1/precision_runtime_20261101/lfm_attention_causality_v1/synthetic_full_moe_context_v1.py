"""Synthetic small LFM2-MoE full-model BF16 shape/suffix causality fixture.

No private data, model weights, network, CUDA/GPU, model inference reservations.
"""
from __future__ import annotations
import os
os.environ.update({
 "CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
 "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"
})
import argparse,hashlib,inspect,json,time
from pathlib import Path
import numpy as np
import psutil
import torch
from transformers import Lfm2MoeForCausalLM,Lfm2MoeConfig

SEEDS=(37,38,39)
FULL_LENGTH=48
TARGET=20
VOCAB_SIZE=1024
LAYERS=["conv","conv","full_attention","conv","conv","conv","full_attention","conv",
        "conv","conv","full_attention","conv","conv","conv","full_attention","conv",
        "conv","full_attention","conv","conv","full_attention","conv","conv","conv"]
assert len(LAYERS)==24 and LAYERS.count("full_attention")==6

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def mem():
    available=psutil.virtual_memory().available
    if available <64*1024**3:
        raise RuntimeError("Less than 64 GiB physical RAM available")
    return available

def compare(a,b):
    d=np.abs(a-b)
    return {"max":float(d.max()),"mean":float(d.mean())}

def normalized(logits):
    x=logits.float().cpu().numpy().astype(np.float64)
    x-=x.max()
    p=np.exp(x)
    p/=p.sum()
    if not np.isfinite(p).all() or abs(float(p.sum())-1)>1e-10:
        raise RuntimeError("Invalid normalized synthetic probability")
    return p

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args()
    if a.output.exists():
        raise FileExistsError("Output is create-only")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    minimum=mem()
    result=[]
    installed=Path(inspect.getfile(Lfm2MoeForCausalLM))
    plan=Path(__file__).with_name("MINI_MOE_PLAN.md")
    start=time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        config=Lfm2MoeConfig(
            vocab_size=VOCAB_SIZE,hidden_size=128,intermediate_size=256,
            moe_intermediate_size=64,num_hidden_layers=24,num_dense_layers=2,
            num_attention_heads=8,num_key_value_heads=2,
            num_experts=8,num_experts_per_tok=4,
            max_position_embeddings=2048,layer_types=LAYERS,
            conv_L_cache=3,rope_parameters={"rope_type":"default","rope_theta":5000000.0},
            bos_token_id=3,eos_token_id=2,pad_token_id=1,
            initializer_range=0.05,tie_word_embeddings=True)
        model=Lfm2MoeForCausalLM(config).to(dtype=torch.bfloat16).eval()
        if any(p.device.type!="cpu" for p in model.parameters()):
            raise RuntimeError("Model left CPU")
        torch.manual_seed(seed+100)
        seq=torch.randint(4,VOCAB_SIZE,(FULL_LENGTH,),dtype=torch.long)
        changed=seq.clone()
        changed[TARGET+1:]=(changed[TARGET+1:]+(seq[-1].item()+13))%(VOCAB_SIZE-4)+4
        changed_prefix=seq.clone()
        changed_prefix[TARGET]=(changed_prefix[TARGET]+13)%(VOCAB_SIZE-4)+4
        if not torch.equal(changed[:TARGET+1],seq[:TARGET+1]):
            raise AssertionError("Post-target mutation changed original prefix")
        for backend in ("eager","sdpa"):
            model.set_attn_implementation(backend)
            if model.config._attn_implementation!=backend:
                raise RuntimeError("Runtime backend selection didn't take")
            outputs={}
            with torch.inference_mode():
                for name,ids in (("full",seq),("full_duplicate",seq),
                                 ("prefix",seq[:TARGET+1]),("suffix_changed",changed),
                                 ("target_changed",changed_prefix)):
                    minimum=min(minimum,mem())
                    aout=model(input_ids=ids.unsqueeze(0),use_cache=False,output_hidden_states=True,return_dict=True)
                    probs=normalized(aout.logits[0,TARGET])
                    if len(aout.hidden_states)!=25:
                        raise RuntimeError("Missing synthetic model hidden-state capture")
                    states=np.asarray([
                       x[0,TARGET].float().cpu().numpy().astype(np.float64)
                       for x in aout.hidden_states])
                    outputs[name]=(probs,states)
                    minimum=min(minimum,mem())
            full=outputs["full"]
            duplicate=outputs["full_duplicate"]
            prefix=outputs["prefix"]
            future=outputs["suffix_changed"]
            changed_target=outputs["target_changed"]
            assert len(full[0])==VOCAB_SIZE and full[1].shape==(25,128)
            identical=compare(full[0],duplicate[0])
            post_change=compare(full[0],future[0])
            prefix_diff=compare(full[0],prefix[0])
            input_change=compare(full[0],changed_target[0])
            if identical["max"]>0:
                raise RuntimeError("Same input duplicated was not deterministic")
            if input_change["max"]<=1e-8:
                raise RuntimeError("Positive control: changed scored input had no effect")
            rec={
                "seed":seed,"backend":backend,"scoring_target_index":TARGET,
                "source_type":"synthetic_random_initialized_mini_24layer_Lfm2Moe",
                "probs_full_vs_repeat":identical,
                "probs_full_vs_prefix":prefix_diff,
                "probs_full_vs_same_length_altered_suffix":post_change,
                "probs_full_vs_altered_target":input_change,
                "hidden_state_target_max_by_layer_full_vs_prefix":
                      [float(x) for x in np.max(np.abs(full[1]-prefix[1]),axis=1)],
                "hidden_state_target_max_by_layer_full_vs_altered_suffix":
                      [float(x) for x in np.max(np.abs(full[1]-future[1]),axis=1)]
            }
            result.append(rec)
        del model
    receipt={
        "schema":"tensor64-mini-lfm2-moe-model-causality-synthetic-bf16-v1",
        "scope":"SYNTHETIC_CPU_ONLY",
        "original_model_weights_loaded":False,
        "real_teacher_logits_read":False,
        "gpu_used":False,
        "student_training_authorized":False,
        "architecture":{"layers":LAYERS,"head_count":8,"kv_head_count":2,
                        "hidden_size":128,"vocab_size":VOCAB_SIZE,"moe_experts":8,
                        "moe_top_k":4,"full_length":FULL_LENGTH,
                        "target_index":TARGET,"positions_hidden":25},
        "backend":["eager","sdpa"],
        "seeds":list(SEEDS),
        "model_source_sha256":sha(installed),
        "predeclared_plan_sha256":sha(plan),
        "runtime_torch":str(torch.__version__),
        "samples":result,
        "min_free_RAM_bytes":minimum,
        "duration_seconds":time.monotonic()-start,
        "max_probability_L1":{"caveat":"max differences reported, not statistical evidence; model is random"},
        "limitations":[
            "Synthetic downsized LFM2-MoE architecture, not real weights",
            "Cannot infer full LFM causal correctness or native GPU quantized likelihood",
            "Same-length changed future content tests causal model semantics on synthetic examples",
            "Full vs prefix tests can differ from BF16 shape-dependent rounding/expert dispatch"
        ]
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(receipt,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    if json.loads(a.output.read_text(encoding="utf8"))!=receipt:
        raise IOError("Receipt mismatch")
    print("MINI_MOE_CONTROL_OK",json.dumps({
      "sha256":sha(a.output),"duration_seconds":receipt["duration_seconds"],
      "min_RAM_GiB":round(minimum/1024**3,1),
      "max_full_vs_prefix_prob_maxabs":max(x["probs_full_vs_prefix"]["max"] for x in result),
      "max_full_vs_future_prob_maxabs":max(x["probs_full_vs_same_length_altered_suffix"]["max"] for x in result),
      "min_target_changed_prob_maxabs":min(x["probs_full_vs_altered_target"]["max"] for x in result),
      "cases":len(result)},sort_keys=True))

if __name__=="__main__":
    main()
