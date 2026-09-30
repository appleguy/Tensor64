#!/usr/bin/env python3
"""Fetch pinned Hugging Face model metadata and config files for Phase 0."""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "research" / "model_configs"

MODELS = {
    "facebook/MobileLLM-R1.5-140M": "primary",
    "facebook/MobileLLM-R1.5-360M": "primary",
    "LiquidAI/LFM2.5-230M": "primary",
    "LiquidAI/LFM2.5-230M-Base": "primary-base",
    "LiquidAI/LFM2.5-350M": "primary",
    "LiquidAI/LFM2.5-350M-Base": "primary-base",
    "ibm-granite/granite-4.0-h-350m": "primary",
    "ibm-granite/granite-4.0-350m": "primary",
    "Qwen/Qwen3.5-0.8B": "primary",
    "Qwen/Qwen3.5-0.8B-Base": "primary-base",
    "facebook/MobileMoE-S-Base": "additional-base",
    "facebook/MobileMoE-S-SFT": "additional-instruct",
    "facebook/MobileMoE-S-QAT": "additional-quantized",
    "facebook/MobileLLM-125M": "control",
    "HuggingFaceTB/SmolLM2-135M": "control",
    "google/gemma-3-270m": "control",
    "google/gemma-3-270m-it": "control-instruct",
    "apple/OpenELM-270M": "control",
    "Qwen/Qwen3-0.6B": "control",
}


def get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Tensor64-Phase0/0.1 (research config snapshot)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def safe_name(model_id: str) -> str:
    return model_id.replace("/", "--")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    failures = []

    for model_id, role in MODELS.items():
        try:
            model_info = get_json(f"https://huggingface.co/api/models/{model_id}")
            revision = model_info["sha"]
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError, ValueError) as exc:
            failures.append({"model_id": model_id, "error": str(exc)})
            print(f"ERROR {model_id}: {exc}", file=sys.stderr)
            continue

        entry = {
            "model_id": model_id,
            "role": role,
            "revision": revision,
            "model_info_url": f"https://huggingface.co/api/models/{model_id}",
            "pipeline_tag": model_info.get("pipeline_tag"),
            "library_name": model_info.get("library_name"),
            "license": model_info.get("cardData", {}).get("license"),
            "last_modified": model_info.get("lastModified"),
            "safetensors": model_info.get("safetensors"),
        }

        try:
            config_url = f"https://huggingface.co/{model_id}/resolve/{revision}/config.json"
            config = get_json(config_url)
            filename = f"{safe_name(model_id)}.json"
            (OUT / filename).write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            entry["config_url"] = config_url
            entry["config_file"] = filename
            print(f"OK {model_id} {revision}")
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError, ValueError) as exc:
            entry["config_error"] = str(exc)
            print(f"META {model_id} {revision}; config unavailable: {exc}")

        manifest.append(entry)

    (OUT / "manifest.json").write_text(
        json.dumps({"models": manifest, "failures": failures}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
