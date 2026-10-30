#!/usr/bin/env python3
"""Third-pass Ultra teacher test: compact count-explicit sealed authoring packets.

Same 8 source families and same 16 probe questions. Source seals and roles are
unchanged from the previous pass. This is prompt-design calibration on TRAIN
source topics, never an independent held-out score.
"""
import run_instruction_teacher_gpu1_v1 as base

base.RESULTS = base.BASE / "results" / "20261030-v3"
base.PACKETS = base.BASE / "packets-compact"
base.SEED = 20261030
current = None
original_run = base.run_model


def run_model(model):
    global current
    current = model[0]
    original_run(model)


def ask(messages, max_tokens, temp=0.4):
    authoring = max_tokens > 500
    if current.startswith("lfm25"):
        cap = 6000 if authoring else 1900
    else:
        cap = 1850 if authoring else 380
    request = {
        "messages": messages,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 40,
        "seed": base.SEED,
        "max_tokens": cap,
        "stream": False
    }
    if current.startswith("nemotron"):
        request["chat_template_kwargs"] = {"enable_thinking": False}
        request["reasoning_effort"] = "none"
    return base.http("/v1/chat/completions", request, timeout=900)


if __name__ == "__main__":
    base.RESULTS.mkdir(parents=True, exist_ok=True)
    base.atomic(base.RESULTS / "PROTOCOL.json", {
        "schema": "t64-instruction-teacher-v3",
        "source_packets": str(base.PACKETS),
        "prompt_contract": "compact-v1 exactly 2 per source, no 8-record default",
        "source_sha256": "identical sealed source packets to 20261030-v2",
        "model_order": [m[0] for m in base.MODELS],
        "sampling_seed": base.SEED,
        "max_generation_tokens": {"LFM_source": 6000, "Nemotron_source": 1850,
                                  "LFM_probe": 1900, "Nemotron_probe": 380},
        "nemotron_thinking_disabled": True,
        "reasoning_only_lfm_preserved": True,
        "only_gpu1": True,
        "heldout": False, "training_approved": False
    })
    base.run_model = run_model
    base.do_request = ask
    base.main()
