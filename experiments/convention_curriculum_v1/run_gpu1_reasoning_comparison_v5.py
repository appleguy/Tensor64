#!/usr/bin/env python3
"""GPU1 matched compact Ultra teacher comparison, single candidate per process.

Modes: Qwen3.8-27B Q4 direct, Nemotron3.5 calibrated AD-IQ4_NL_L direct,
Nemotron3.5 AD-IQ4_NL_L attempted low-effort thinking.

Reads existing sealed TRAIN-source packets and 16 tiny probes.
Unreviewed data only. Never touches GPU0/GPU2, needs GPU1 idle at launch.
"""
import argparse
import json
import pathlib
import os
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_instruction_teacher_gpu1_v1 as base

CANDIDATES = {
    "qwen-off": {
        "key": "qwen38_27b_q4xl_off",
        "repo": "unsloth/Qwen3.8-27B-GGUF (local community quant; exact repo TBD)",
        "revision": "local-file-sha256",
        "file": "E:/z-models/Qwen3.8-27B-UD-Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf",
        "bytes": 17559178144, "thinking": False, "budget": None,
        "author_tokens": 2300, "probe_tokens": 320,
    },
    "nemotron-off": {
        "key": "nemotron35_ad_iq4_nl_l_off",
        "repo": "AtomicChat/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
        "revision": "14571e1092ca67401685a3a4f7de455845a384f3",
        "file": "F:/Tensor64-TeacherEval/models/AtomicChat-Nemotron35-AD-IQ4_NL_L/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-AD-IQ4_NL_L.gguf",
        "bytes": 22403643264, "thinking": False, "budget": None,
        "author_tokens": 2300, "probe_tokens": 320,
    },
    "nemotron-low": {
        "key": "nemotron35_ad_iq4_nl_l_low",
        "repo": "AtomicChat/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
        "revision": "14571e1092ca67401685a3a4f7de455845a384f3",
        "file": "F:/Tensor64-TeacherEval/models/AtomicChat-Nemotron35-AD-IQ4_NL_L/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-AD-IQ4_NL_L.gguf",
        "bytes": 22403643264, "thinking": True, "budget": 256,
        "author_tokens": 3000, "probe_tokens": 750,
    },
}
chosen = None


def request(messages, max_tokens, temp=0.4):
    author = max_tokens > 500
    d = {
        "messages": messages,
        "temperature": 0.35 if author else 0.2,
        "top_p": 0.95,
        "top_k": 40,
        "seed": base.SEED,
        "max_tokens": chosen["author_tokens"] if author else chosen["probe_tokens"],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": chosen["thinking"]},
    }
    if chosen["thinking"]:
        # llm.cpp's generic OpenAI endpoint may not implement these controls.
        # They MUST be validated against actual emitted reasoning content.
        d["reasoning_effort"] = "low"
        d["reasoning_budget"] = chosen["budget"]
    else:
        d["reasoning_effort"] = "none"
    return base.http("/v1/chat/completions", d, timeout=900)


def main():
    global chosen
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    args = parser.parse_args()
    chosen = CANDIDATES[args.candidate]
    root = base.BASE
    global_lock = root / "GPU1_t64_ultra_round5.lock"
    try:
        with global_lock.open("x", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Global GPU1 study lock held: do not duplicate or overlap")
    try:
        path = pathlib.Path(chosen["file"])
        if not path.is_file() or path.stat().st_size != chosen["bytes"]:
            raise RuntimeError("Required exact model missing or size mismatch")
        if base.gpu1_used_mib() > 1500:
            raise RuntimeError("GPU1 occupied, refusing to load")
        base.MODELS = [(chosen["key"], chosen["repo"], chosen["revision"],
                        str(path), chosen["bytes"])]
        base.RESULTS = root / "results" / ("20261030-v5-" + args.candidate)
        base.PACKETS = root / "packets-compact"
        base.PROBES = root / "instruction_teacher_probes_v1.json"
        base.do_request = request
        # llama.cpp b11716 supports a server-enforced reasoning budget. Do
        # not mistake a generic OpenAI reasoning_effort hint for a hard cap.
        if chosen["thinking"]:
            os.environ["LLAMA_ARG_THINK_BUDGET"] = str(chosen["budget"])
            os.environ["LLAMA_ARG_REASONING_EFFORT"] = "low"
            os.environ["LLAMA_ARG_REASONING"] = "on"
        base.RESULTS.mkdir(parents=True, exist_ok=True)
        base.atomic(base.RESULTS / "MODE_PROTOCOL.json", {
            "schema": "t64-teacher-compare-20261030-v5", "candidate": args.candidate,
            "config": chosen,
            "comparison": "8 compact source-bound packets / 16 TRAIN-source diagnostic probes",
            "model_file_sha256": base.sha256_file(path),
            "source_role": "train", "heldout": False,
            "thinking_budget_requested_is_not_verified": bool(chosen["thinking"]),
            "GPU1_only": True, "no_offload": True,
            "server_enforced_reasoning_budget": chosen["budget"] if chosen["thinking"] else None,
        })
        sys.argv = [sys.argv[0]]  # base runner owns a separate argparse parser
        base.main()
        status_file = base.RESULTS / chosen["key"] / "STATUS.json"
        if not status_file.exists():
            raise RuntimeError("Missing run status after runner")
        status = json.loads(status_file.read_text(encoding="utf-8"))
        if status["state"] != "complete":
            raise RuntimeError("Candidate failed, see status: " + str(status))
        print("VERIFIED_COMPLETE", args.candidate, status, flush=True)
    finally:
        global_lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
