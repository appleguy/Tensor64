"""Basic HF adapter factory for models that already load on the selected devices.

For Nemotron-H 30B 4-bit use, provide a deployment-specific factory that loads
the 3-D routed experts as Linear4bit modules. Standard bitsandbytes replacement
of nn.Linear does not convert NemotronHExperts' stacked 3-D tensors.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM

from subset_vocab_healing import HFBackboneAdapter


def load_teacher(args):
    if not getattr(args, "model_path", None):
        raise ValueError("--model-path is required by hf_adapter_factory.load_teacher")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=bool(args.trust_remote_code),
        low_cpu_mem_usage=True,
    )
    input_device = model.get_input_embeddings().weight.device
    return HFBackboneAdapter(
        model,
        input_device,
        gradient_checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
    )
