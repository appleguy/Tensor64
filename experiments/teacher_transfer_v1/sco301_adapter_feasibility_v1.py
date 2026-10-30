#!/usr/bin/env python3
"""Source-pinned CPU-only adapter feasibility for LFM 16K teacher, no model load.
Read model.safetensors.index.json and small safetensors headers only.
Analyze candidate LoRA layers; do not mutate the paused training process.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,re,struct
from pathlib import Path

CATEGORIES={
 "attention_qkv_out":re.compile(r"^model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|out_proj)\.weight$"),
 "convolution_in_out":re.compile(r"^model\.layers\.\d+\.conv\.(?:in_proj|out_proj)\.weight$"),
 "dense_ffn":re.compile(r"^model\.layers\.\d+\.feed_forward\.w[123]\.weight$"),
 "moe_router":re.compile(r"^model\.layers\.\d+\.feed_forward\.gate\.weight$"),
}
# 16K embedding output-tied baseline: 16384*2048 parameters.
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def shapes(index_path):
    root=index_path.parent
    doc=json.loads(index_path.read_text(encoding="utf-8"))
    weights=doc["weight_map"]
    by_file=collections.defaultdict(list)
    for name,filename in weights.items():by_file[filename].append(name)
    result={}
    for filename,wanted in by_file.items():
        p=root/filename
        if p.is_symlink() or not p.is_file():raise ValueError("missing safetensors shard")
        with p.open("rb") as f:
            n=struct.unpack("<Q",f.read(8))[0]
            if not 0<n<100_000_000:raise ValueError("safetensors header implausible")
            header=json.loads(f.read(n))
        for key in wanted:
            if key not in header:raise ValueError("weight absent from indexed shard: "+key)
            info=header[key];dims=info["shape"]
            if info["dtype"] not in ("BF16","F16","F32"):raise ValueError("unexpected dtype")
            result[key]=dims
    return result

def proposal(index_path,rank):
    if rank not in (8,16,32):raise ValueError("unsupported LoRA rank")
    dims=shapes(index_path)
    targets={};totals={}
    for category,pattern in CATEGORIES.items():
        rows=[];num=0
        for name,shape in dims.items():
            if not pattern.fullmatch(name):continue
            if len(shape)!=2 or min(shape)<rank:continue
            a,b=shape;rows.append({"name":name,"shape":shape,"adapter_params":rank*(a+b)})
            num+=rank*(a+b)
        targets[category]=rows
        totals[category]={"matrices":len(rows),"adapter_params":num,"fp32_param_bytes":num*4,
                          "fp32_adam_moment_bytes":num*8}
    # Network-only subset has 24 attention proj + 36 conv proj in this 24-layer hybrid.
    assert totals["attention_qkv_out"]["matrices"]==24 and totals["convolution_in_out"]["matrices"]==36
    combo=sum(totals[c]["adapter_params"] for c in ("attention_qkv_out","convolution_in_out"))
    return {"schema":"sco301-frozen-trunk-adapter-feasibility-v1",
      "evidence":"HOST_CPU_TENSOR_HEADER_ONLY",
      "index_file":str(index_path),"index_sha256":sha(index_path),"tensor_count":len(dims),
      "rank":rank,"targets":targets,"totals":totals,
      "selected_attention_conv_params":combo,
      "selected_attention_conv_fp32_params_and_adam_bytes":combo*12,
      "vocab_fp32_master_params":16_384*2048,
      "vocab_fp32_master_and_adam_bytes":16_384*2048*12,
      "hypothesis":"LoRA in attention and convolution projections plus FP32 vocabulary updates may recover contextual behavior frozen-table cannot; GPU peak and loss remain unmeasured",
      "guardrails":["NO model loaded; NO GPU allocation; tensors remain unchanged",
                    "Adapter target shapes are source facts, not proof of PEFT runtime support",
                    "Actual loss-to-LoRA gradient graph and frozen trunk need CPU fixtures",
                    "Full BF16 trunk/activations, context length and checkpointing may exceed a 4090",
                    "Output-head untie is a separate architecture/export change; never automatic",
                    "Use train-only larger source-split corpus and independent paired responses",
                    "Previously paused vocab-only method must not be restarted under this name"]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ranks",type=int,nargs="+",default=[8,16,32])
    a=p.parse_args();assert not a.out.exists()
    result={"schema":"sco301-adapter-option-slates-v1",
            "candidates":[proposal(a.index,n) for n in a.ranks]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps({"out":str(a.out),"sha256":sha(a.out),
      "options":[{"rank":x["rank"],"attn":x["totals"]["attention_qkv_out"]["matrices"],
                 "conv":x["totals"]["convolution_in_out"]["matrices"],
                 "adapter_params":x["selected_attention_conv_params"],
                 "fp32_params_moment_megabytes":round(x["selected_attention_conv_fp32_params_and_adam_bytes"]/1e6,2)}
       for x in result["candidates"]]}))
if __name__=="__main__":main()
