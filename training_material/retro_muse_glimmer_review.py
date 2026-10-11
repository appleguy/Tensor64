#!/usr/bin/env python3
"""Muse Glimmer 30B visual review adapter. Local checkpoint only; refuses active MPS training.

No network, no publication, no raw writes, no automatic training acceptance.
Model outputs are retained proposals only, NEVER manual ground truth.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import time

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, sha256

VERSION = "t64-retro-muse-v1"
PROMPT = """Inspect the scanned gaming-magazine page images as they appeared no later than
September 30, 2002. Each is a historic artifact, not a training or persona script.
Describe only what is visible, not facts from your modern knowledge.
Output exactly one separate line per image:
A {"page_kind":"cover|ad|editorial|reviews|cheats|other|unclear","game_titles":[],"console_platforms":[],"advertising":"yes|no|unclear","rumor_or_future_claim":"yes|no|unclear","legibility":"good|fair|poor|unclear","uncertain_details":[]}
Then B, C, D for images in order, omitting labels of absent images.
Do not invent dates, release status, scores, button sequences, cheat codes or locations.
Flag uncertain characters and controller glyphs instead of silently correcting them.
Never infer a person's private data or reproduce reader addresses.
All output is a tentative private page assessment requiring independent verification.
"""


def prompt_hash():
    return hashlib.sha256(PROMPT.encode("utf8")).hexdigest()


def parse_labeled_json(text, allowed_labels):
    """Strict lines only; unparsed is a tracked error not a guessed score."""
    tail = text.split("<|start|>assistant to=user<|message|>")[-1]
    tail = tail.split("<|eot|>")[0]
    out = {}
    for line in tail.splitlines():
        m = re.match(r"^\s*([A-D])\s+(\{.*\})\s*$", line)
        if not m or m.group(1) not in allowed_labels or m.group(1) in out:
            continue
        try:
            data = json.loads(m.group(2))
        except (ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        if not isinstance(data.get("page_kind"), str):
            continue
        out[m.group(1)] = data
    return out


def check_unloaded(device):
    # Fail-closed on live MPS training, even for a CPU 55 GiB deployment.
    cmd = subprocess.run(["ps", "-axo", "command"], capture_output=True,
                         text=True, timeout=10, check=True).stdout
    for line in cmd.splitlines():
        lo = line.lower()
        if "train_t64cs.py" in lo and "--device mps" in lo:
            raise RuntimeError("MPS training active; Muse Glimmer loading forbidden")
        if ("./coli serve" in lo or "colibri serve" in lo or
                "llama-server " in lo or "mlx_lm.server" in lo or
                " deepseek_v41 " in lo or "/deepseek_v41 " in lo or
                " glm53 " in lo or "/glm53 " in lo):
            raise RuntimeError("Resident inference active; Muse Glimmer loading forbidden")
    if device not in ("cpu", "mps"):
        raise ValueError("unapproved execution device")


def selected(root, run_id, n=4, packet_run=None, offset=0):
    if not 1 <= n <= 4 or offset < 0:
        raise ValueError("Muse batch size must be 1..4 with nonnegative offset")
    audit = root / "derived_ocr" / "runs" / run_id
    issues = {x["sha256"]: x for x in load_jsonl(audit / "issues.jsonl")}
    if packet_run:
        selected_pages = load_jsonl(root / "derived_ocr" / "runs" / packet_run / "interior_packet.jsonl")
        candidates = [(issues[p["source_sha256"]], p["ordinal_1based"]) for p in selected_pages]
    else:
        pilot = json.loads((audit / "pilot.json").read_text())["selected"]
        candidates = [(issues[p["sha256"]], 1) for p in pilot if p["state"] in ("created", "reused")]
    if offset + n > len(candidates):
        raise ValueError("insufficient verified OCR source candidates")
    return candidates[offset:offset + n]


def simulate(root, run_id, n, packet_run=None, offset=0):
    rows = selected(root, run_id, n, packet_run, offset)
    return {
        "schema_version": VERSION, "mode": "dry-run-no-model-loaded",
        "model_name": "meta-models/Muse-Glimmer-30B",
        "model_perception_required": True, "vision_encoder_required": True,
        "prompt_sha256": prompt_hash(),
        "selected": [{"source_id": x["source_id"], "sha256": x["sha256"],
                      "page_ordinal": page} for x,page in rows],
        "source_training_rights": "not_cleared", "human_review": "pending",
    }


def actual(root, run_id, n, model_path, revision, device, reasoning, packet_run=None, offset=0):
    check_unloaded(device)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("model-revision must be exact 40-character commit SHA")
    if not model_path.is_dir() or model_path.name != revision:
        raise ValueError("model path must be pinned to the specified local snapshot SHA")
    rows = selected(root, run_id, n, packet_run, offset)
    for source, page in rows:
        target = root / "derived_ocr" / source["sha256"] / "vlm" / ("p" + str(page).zfill(4) + "-muse-glimmer-v1.json")
        if target.exists():
            raise ValueError("existing VLM result cannot be overwritten: " + str(target))
    import torch
    from transformers import AutoProcessor, MuseGlimmerForConditionalGeneration
    from PIL import Image
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    letters = "ABCD"
    with tempfile.TemporaryDirectory(prefix="t64-muse-ocr-") as folder:
        parent = pathlib.Path(folder)
        images = []
        for i, (issue,page) in enumerate(rows):
            work = parent / letters[i]
            work.mkdir()
            image_path = extract_image(root, issue, page, work)
            with Image.open(image_path) as image:
                image.load()
                image.thumbnail((1800, 1800))
                image.convert("RGB").save(work / "input.png")
            images.append(work / "input.png")
        content = []
        for i, path in enumerate(images):
            content.extend([{"type": "text", "text": "Image " + letters[i] + ":"},
                            {"type": "image", "image": str(path)}])
        content.append({"type": "text", "text": PROMPT})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", reasoning_strength=reasoning,
        )
        prompt_tokens = int(inputs["input_ids"].shape[1])
        for k, v in list(inputs.items()):
            if hasattr(v, "to"):
                inputs[k] = v.to(device)
        t0 = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=900, do_sample=False)
        elapsed = time.monotonic() - t0
        text = processor.batch_decode(
            generated[:, prompt_tokens:], skip_special_tokens=False,
            clean_up_tokenization_spaces=False)[0]
        parsed = parse_labeled_json(text, letters[:n])
        for i, (row,page) in enumerate(rows):
            key = letters[i]
            artifact = {
                "schema": VERSION, "source_id": row["source_id"],
                "source_sha256": row["sha256"], "source_bytes": row["byte_length"],
                "page_ordinal": page,
                "page_id": row["source_id"] + "@" + row["sha256"][:16] + ":p" + str(page).zfill(4),
                "input_render_sha256": sha256(images[i]),
                "render_version": "retro_ocr_pipeline.extract_image-1; thumbnail1800-RGB",
                "producer": {
                    "model": "meta-models/Muse-Glimmer-30B", "checkpoint_revision": revision,
                    "prompt_sha256": prompt_hash(), "device": device,
                    "torch_version": torch.__version__,
                    "reasoning_strength": reasoning,
                    "prompt_tokens": prompt_tokens, "batch_size": n,
                    "elapsed_seconds_for_batch": round(elapsed, 3),
                },
                "proposal": parsed.get(key),
                "status": "parsed" if key in parsed else "unparsed",
                "raw_model_response": text if key not in parsed else None,
                "requires_independent_review": True,
                "training_rights": "not_cleared",
            }
            save_json(root / "derived_ocr" / row["sha256"] / "vlm" /
                      ("p" + str(page).zfill(4) + "-muse-glimmer-v1.json"), artifact)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", type=pathlib.Path)
    ap.add_argument("--run-id")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--packet-run")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model", type=pathlib.Path)
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--reasoning-strength", default="low")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        expected = {"A": {"page_kind": "cover"}}
        assert parse_labeled_json('A {"page_kind":"cover"}\nB invalid', "AB") == expected
        assert parse_labeled_json('A {"page_kind":"cover"}', "B") == {}
        print("Muse parser tests: PASS; no model loaded")
        return
    if not args.private_root or not args.run_id:
        raise SystemExit("--private-root and --run-id are required")
    root = args.private_root.resolve()
    if not args.execute:
        print(json.dumps(simulate(root, args.run_id, args.n, args.packet_run, args.offset), indent=2))
        return
    if not args.model:
        raise SystemExit("--model must be explicit for execution")
    actual(root, args.run_id, args.n, args.model.resolve(),
           args.model_revision, args.device, args.reasoning_strength, args.packet_run, args.offset)


if __name__ == "__main__":
    main()
