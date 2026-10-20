#!/usr/bin/env python3
"""Mine verifier-backed on-policy DPO pairs from a SHA-pinned Tensor64 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F

from experiments.t64_quality.dpo_utils_v1 import sha256
from experiments.t64_quality.eval_english_facts_checkpoint_v2 import (
    locked_tokenizer, prompt_token_ids, strict_checkpoint_model,
)
from experiments.t64_quality.if_constraints_v1 import build as prompt_build
from experiments.t64_quality.if_constraints_v1.spec import score_constraints
from experiments.t64_quality.if_constraints_v1.student_tokens import (
    DEFAULT_STUDENT_TOKENIZER, student_token_count,
)
from experiments.t64_quality.if_constraints_v1.verify import (
    _is_exact_one_failure, response_policy_reason,
)

DEFAULT_PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/if-constraints-v1")
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/dpo_smoke_20261019/onpolicy")
DEFAULT_IFC1 = DEFAULT_PRIVATE / "ifc1_artemis_v1/request.jsonl"
DEFAULT_IFC2 = DEFAULT_PRIVATE / "ifc2_artemis_v1/request.jsonl"
DEFAULT_LINGUA_PYTHON = Path("/Volumes/NVM/Tensor64-Private/working/t64-instruct-english-20261015/.venv/bin/python3")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prompt_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def _seed_values(value, key="") -> set[int]:
    found = set()
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key in ("seed", "generator_seed", "prompt_seed") and type(child) is int:
                found.add(child)
            else:
                found |= _seed_values(child, child_key)
    elif isinstance(value, list):
        for child in value:
            found |= _seed_values(child, key)
    return found


def _existing_context(paths: list[Path], metadata_paths: list[Path]) -> tuple[set[str], set[str], dict]:
    ids, normalized_texts = set(), set()
    source_info = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"existing prompt source missing: {path}")
        rows = _read_jsonl(path)
        for row in rows:
            item_id = row.get("id")
            text = row.get("prompt", row.get("user"))
            if not isinstance(text, str) and isinstance(row.get("messages"), list):
                text = next((message.get("content") for message in row["messages"]
                             if isinstance(message, dict) and message.get("role") == "user"
                             and isinstance(message.get("content"), str)), None)
            if isinstance(item_id, str):
                ids.add(item_id)
            if isinstance(text, str):
                normalized_texts.add(prompt_build.normalize(text))
        source_info.append({"path": str(path), "sha256": sha256(path), "rows": len(rows)})
    seeds = {1996}
    seed_info = []
    for path in metadata_paths:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            values = _seed_values(data)
            seeds |= values
            seed_info.append({"path": str(path), "sha256": sha256(path), "seeds": sorted(values)})
    return ids, normalized_texts, {"sources": source_info, "seed_sources": seed_info, "forbidden_seeds": sorted(seeds)}


def make_prompts(count: int, seed: int, tokenizer, ifc1_path: Path, ifc2_path: Path,
                 metadata_paths: list[Path]) -> tuple[list[dict], dict]:
    if count < 1:
        raise ValueError("count must be positive")
    ifeval_rows, _ifeval_source = prompt_build.load_ifeval()
    decontam = prompt_build.Decontaminator(ifeval_rows)
    existing_ids, existing_texts, sources = _existing_context([ifc1_path, ifc2_path], metadata_paths)
    forbidden = set(sources["forbidden_seeds"])
    if seed in forbidden:
        raise ValueError(f"prompt generator seed {seed} is not fresh; forbidden seeds={sorted(forbidden)}")
    rng = random.Random(seed)
    proportions = [1] * (count * 2 // 5) + [2] * (count * 2 // 5)
    proportions += [3] * (count - len(proportions))
    rng.shuffle(proportions)
    accepted, rejects = [], Counter()
    seen = set(existing_texts)
    attempts = 0
    max_attempts = count * 200
    target = 0
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        item = prompt_build._build_one(rng, proportions[target], decontam, len(accepted) + 1, seen, rejects)
        if item is None:
            continue
        if len(prompt_token_ids(tokenizer, item["prompt"])) + 96 > 512:
            rejects["prompt_over_context"] += 1
            continue
        item_id = f"DPO1-{len(accepted) + 1:06d}"
        normalized = prompt_build.normalize(item["prompt"])
        if item_id in existing_ids or normalized in existing_texts:
            rejects["existing_id_or_user_text_collision"] += 1
            continue
        item["id"] = item_id
        accepted.append(item)
        target += 1
    if len(accepted) != count:
        raise RuntimeError(f"generated {len(accepted)}/{count} prompts after {attempts} attempts: {dict(rejects)}")
    mix = Counter(item["constraint_count"] for item in accepted)
    text_sha = _prompt_hash([prompt_build.normalize(item["prompt"]) for item in accepted])
    ids_sha = hashlib.sha256("\n".join(item["id"] for item in accepted).encode()).hexdigest()
    info = {
        "prompt_generator_seed": seed, "requested_prompts": count, "accepted_prompts": len(accepted),
        "attempts": attempts, "rejections": dict(sorted(rejects.items())),
        "constraint_count_mix": {str(k): mix[k] for k in (1, 2, 3)},
        "prompt_ids_sha256": ids_sha, "user_texts_normalized_sha256": text_sha,
        "official_ifeval_prompts": len(ifeval_rows), "ifeval_541_sha256": prompt_build.IFEVAL_SHA256,
        "decontaminator": "normalized exact + shared 8-gram against all pinned 541 IFEval prompts",
        "existing_prompt_corpus": sources,
    }
    return accepted, info


DEGENERATE_CAP_TOKENS = 96
DEGENERATE_NGRAM = 4
DEGENERATE_REPEATS = 3


def degenerate_reasons(sample: dict, tokenizer) -> list[str]:
    """Pre-registered degenerate test: 96-token cap hit without EOS, or a repeated 4-gram occurring >= 3 times."""
    reasons = []
    if sample["stop_reason"] == "length" and not sample["clean_eos"]:
        reasons.append("cap_without_eos")
    ids = list(tokenizer.encode(sample["response"], add_special_tokens=False).ids)
    grams = Counter(tuple(ids[i:i + DEGENERATE_NGRAM]) for i in range(len(ids) - DEGENERATE_NGRAM + 1))
    if grams and max(grams.values()) >= DEGENERATE_REPEATS:
        reasons.append("repeated_4gram")
    return reasons


def choose_pairs(prompt_id: str, prompt: str, constraints: list[dict], samples: list[dict],
                 tokenizer, max_pairs: int = 2, degenerate_rejected: bool = False) -> list[dict]:
    passes, failures, degenerates = [], [], []
    for sample in samples:
        if degenerate_rejected and degenerate_reasons(sample, tokenizer):
            degenerates.append(sample)
        if not sample["clean_eos"] or sample["policy_reason"]:
            continue
        scores = score_constraints(prompt, sample["response"], constraints)
        exact_one, helper_scores = _is_exact_one_failure(prompt, sample["response"], constraints)
        if list(scores) != list(helper_scores):
            raise RuntimeError("verifier helper score mismatch")
        if all(scores):
            passes.append((sample, scores))
        elif exact_one:
            failures.append((sample, scores))
    pair_type = "single_violation"
    rejected_pool = failures
    if degenerate_rejected and passes and not failures:
        # Degenerate rejected samples are used only when no single-violation fail exists for the prompt.
        pair_type = "degenerate"
        rejected_pool = [(sample, score_constraints(prompt, sample["response"], constraints)) for sample in degenerates]
    candidates = []
    for chosen, chosen_scores in passes:
        for rejected, rejected_scores in rejected_pool:
            if rejected["sample_id"] == chosen["sample_id"]:
                continue
            delta_tokens = abs(chosen["student_tokens"] - rejected["student_tokens"])
            relative = delta_tokens / max(chosen["student_tokens"], rejected["student_tokens"], 1)
            if relative <= 0.15:
                candidates.append((delta_tokens, -rejected["mean_logprob"], chosen["sample_index"],
                                   rejected["sample_index"], chosen, rejected, chosen_scores, rejected_scores, relative))
    candidates.sort(key=lambda row: row[:4])
    used, pairs = set(), []
    for _, _, _, _, chosen, rejected, cs, rs, relative in candidates:
        if chosen["sample_index"] in used or rejected["sample_index"] in used:
            continue
        used.update((chosen["sample_index"], rejected["sample_index"]))
        pair_index = len(pairs) + 1
        pairs.append({
            "id": f"{prompt_id}-pair{pair_index}", "prompt_id": prompt_id, "prompt": prompt,
            "chosen": chosen["response"], "rejected": rejected["response"],
            "chosen_sample_id": chosen["sample_id"], "rejected_sample_id": rejected["sample_id"],
            "prompt_tokens": chosen["prompt_tokens"],
            "chosen_tokens": chosen["student_tokens"], "rejected_tokens": rejected["student_tokens"],
            "length_delta": round(relative, 6), "constraint_count": len(cs),
            "constraints": constraints, "chosen_scores": cs, "rejected_scores": rs,
            "sampling_seed": chosen["sampling_seed"],
        })
        if degenerate_rejected:
            pairs[-1]["pair_type"] = pair_type
            if pair_type == "degenerate":
                pairs[-1]["rejected_degenerate_reasons"] = degenerate_reasons(rejected, tokenizer)
        if len(pairs) >= max_pairs:
            break
    return pairs


def _top_p_sample(logits: torch.Tensor, temperature: float, top_p: float,
                  generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    raw_logp = F.log_softmax(logits.float(), dim=-1)
    scores = logits.float() / temperature
    sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_scores, dim=-1)
    remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_scores = sorted_scores.masked_fill(remove, -float("inf"))
    filtered = torch.full_like(scores, -float("inf")).scatter(-1, sorted_indices, sorted_scores)
    probs = F.softmax(filtered, dim=-1)
    token = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    logp = raw_logp.gather(-1, token[:, None]).squeeze(-1)
    return token, logp


def _batch_language_check(texts: list[str], python: Path) -> list[str | None]:
    """Use the pinned SFT-screen lingua environment once for all long candidate responses."""
    if not texts:
        return []
    code = r'''import json, sys
from lingua import Language, LanguageDetectorBuilder
langs = "ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")
detector = LanguageDetectorBuilder.from_languages(*(getattr(Language, name) for name in langs)).with_preloaded_language_models().build()
out = []
for text in json.load(sys.stdin):
    values = detector.compute_language_confidence_values(text)
    if not values:
        out.append(None)
    else:
        language = getattr(values[0].language, "name", str(values[0].language).split(".")[-1])
        out.append([language, float(values[0].value)])
json.dump(out, sys.stdout)
'''
    result = subprocess.run([str(python), "-c", code], input=json.dumps(texts), text=True,
                            capture_output=True, check=True, timeout=120)
    values = json.loads(result.stdout)
    if len(values) != len(texts):
        raise RuntimeError("lingua response count mismatch")
    reasons = []
    for item in values:
        if item is None or item[0] != "ENGLISH" or item[1] < 0.25:
            reasons.append("language_confidence")
        else:
            reasons.append(None)
    return reasons


def _generate_group(model, tokenizer, prompts: list[dict], tokenized: list[list[int]], k: int,
                    max_new: int, temperature: float, top_p: float, device,
                    generator: torch.Generator, sampling_seed: int, batch_size: int) -> list[dict]:
    all_samples = []
    per_prompt_batch = max(1, batch_size // k)
    for offset in range(0, len(prompts), per_prompt_batch):
        prompt_chunk = prompts[offset:offset + per_prompt_batch]
        ids_chunk = tokenized[offset:offset + per_prompt_batch]
        source_rows = [row for row in prompt_chunk for _ in range(k)]
        prompt_length = len(ids_chunk[0])
        if any(len(ids) != prompt_length for ids in ids_chunk):
            raise ValueError("generation batch must use a single prompt length")
        x = torch.tensor([ids for ids in ids_chunk for _ in range(k)], dtype=torch.long, device=device)
        sample_ids = [[] for _ in source_rows]
        sample_logps = [[] for _ in source_rows]
        stops = ["length"] * len(source_rows)
        finished = [False] * len(source_rows)
        model.eval()
        with torch.inference_mode():
            for _ in range(max_new):
                output = model(x)
                logits = output[0] if isinstance(output, tuple) else output
                tokens, logps = _top_p_sample(logits[:, -1, :], temperature, top_p, generator)
                next_values = []
                for i, token_tensor in enumerate(tokens):
                    token = int(token_tensor.item())
                    next_values.append(token if not finished[i] else 1)
                    if finished[i]:
                        continue
                    sample_logps[i].append(float(logps[i].item()))
                    if token == 0:
                        stops[i] = "eos"
                        finished[i] = True
                        continue
                    sample_ids[i].append(token)
                    if "\nUser:" in tokenizer.decode(sample_ids[i][-12:], skip_special_tokens=False):
                        stops[i] = "next_user"
                        finished[i] = True
                x = torch.cat((x, torch.tensor(next_values, dtype=torch.long, device=device)[:, None]), dim=1)
                if all(finished):
                    break
        for i, (prompt_record, sample_tokens) in enumerate(zip(source_rows, sample_ids)):
            prompt_id = prompt_record["id"]
            response = tokenizer.decode(sample_tokens, skip_special_tokens=True).strip()
            if "\nUser:" in response:
                response = response.split("\nUser:", 1)[0].strip()
            constraints = prompt_record["constraints"]
            scores = score_constraints(prompt_record["prompt"], response, constraints)
            policy_reason = response_policy_reason(response, None)
            index_in_prompt = i % k
            sample = {
                "sample_id": f"{prompt_id}-s{index_in_prompt}", "prompt_id": prompt_id,
                "prompt": prompt_record["prompt"], "constraints": constraints,
                "response": response, "sample_index": index_in_prompt,
                "generated_tokens": len(sample_tokens),
                "student_tokens": student_token_count(tokenizer, response),
                "prompt_tokens": prompt_length,
                "mean_logprob": sum(sample_logps[i]) / max(len(sample_logps[i]), 1),
                "stop_reason": stops[i], "clean_eos": stops[i] == "eos",
                "policy_reason": policy_reason, "constraint_scores": scores,
                "sampling_seed": sampling_seed,
            }
            all_samples.append(sample)
    return all_samples


def mine(args) -> dict:
    checkpoint_sha = sha256(args.checkpoint)
    receipt = json.loads(args.checkpoint_receipt.read_text(encoding="utf-8"))
    if checkpoint_sha != args.checkpoint_sha256.lower() or receipt.get("checkpoint_sha256", receipt.get("final_checkpoint_sha256")) != checkpoint_sha:
        raise RuntimeError("student checkpoint SHA does not match both CLI pin and receipt")
    if args.prompt_seed == args.sampling_seed or args.prompt_seed == 1996:
        raise ValueError("prompt generator seed must be fresh and distinct from sampling seed 1996")
    tokenizer = locked_tokenizer(args.tokenizer)
    prompts, prompt_info = make_prompts(
        args.count, args.prompt_seed, tokenizer, args.ifc1_requests, args.ifc2_requests,
        [args.ifc1_seed_receipt, args.ifc2_seed_receipt],
    )
    groups: dict[int, list[dict]] = defaultdict(list)
    token_ids = {}
    for item in prompts:
        encoded = prompt_token_ids(tokenizer, item["prompt"])
        token_ids[item["id"]] = encoded
        groups[len(encoded)].append(item)
    if args.device == "cpu":
        torch.set_num_threads(min(8, __import__("os").cpu_count() or 8))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    device = torch.device(args.device)
    model, model_info = strict_checkpoint_model(args.checkpoint, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.sampling_seed)
    all_samples = []
    start = time.monotonic()
    for length in sorted(groups):
        rows = groups[length]
        for start_i in range(0, len(rows), max(1, args.batch_size // args.k)):
            chunk = rows[start_i:start_i + max(1, args.batch_size // args.k)]
            batch_samples = _generate_group(
                model, tokenizer, chunk, [token_ids[item["id"]] for item in chunk],
                args.k, args.max_new, args.temperature, args.top_p, device, generator,
                args.sampling_seed, args.batch_size,
            )
            all_samples.extend(batch_samples)
    long_samples = [sample for sample in all_samples if sample["policy_reason"] == "language_detector_missing"]
    long_reasons = _batch_language_check([sample["response"] for sample in long_samples], args.lingua_python)
    for sample, reason in zip(long_samples, long_reasons):
        sample["policy_reason"] = reason
    samples_by_prompt: dict[str, list[dict]] = defaultdict(list)
    for sample in all_samples:
        samples_by_prompt[sample["prompt_id"]].append(sample)
    pair_rows = []
    for item in prompts:
        pair_rows.extend(choose_pairs(item["id"], item["prompt"], item["constraints"],
                                      samples_by_prompt[item["id"]], tokenizer,
                                      degenerate_rejected=args.degenerate_rejected))
    out = args.out
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing to overwrite miner output: {out}")
    out.mkdir(parents=True)
    for filename, records in (("prompts.jsonl", prompts), ("pairs.jsonl", pair_rows),
                              ("all_samples.jsonl", all_samples)):
        with (out / filename).open("x", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_count = {}
    for constraint_count in (1, 2, 3):
        selected_prompts = [p for p in prompts if p["constraint_count"] == constraint_count]
        first_passes, any_passes = 0, 0
        valid_samples = 0
        for prompt in selected_prompts:
            ordered = sorted(samples_by_prompt[prompt["id"]], key=lambda row: row["sample_index"])
            eligible = [s for s in ordered if s["clean_eos"] and not s["policy_reason"]]
            valid_samples += len(eligible)
            first_passes += int(bool(ordered) and ordered[0]["clean_eos"] and not ordered[0]["policy_reason"]
                                and all(ordered[0]["constraint_scores"]))
            any_passes += int(any(all(s["constraint_scores"]) for s in eligible))
        per_count[str(constraint_count)] = {
            "prompts": len(selected_prompts), "valid_clean_policy_samples": valid_samples,
            "pass_at_1": first_passes / len(selected_prompts) if selected_prompts else None,
            "pass_at_k": any_passes / len(selected_prompts) if selected_prompts else None,
        }
    chosen_lengths = [row["chosen_tokens"] for row in pair_rows]
    rejected_lengths = [row["rejected_tokens"] for row in pair_rows]
    drops = Counter(sample["policy_reason"] or sample["stop_reason"] for sample in all_samples
                    if sample["policy_reason"] or not sample["clean_eos"])
    report = {
        "schema": "t64-dpo-onpolicy-miner-v1", **prompt_info,
        "sampling": {"seed": args.sampling_seed, "k": args.k, "temperature": args.temperature,
                     "top_p": args.top_p, "max_new_tokens": args.max_new,
                     "device": args.device, "batch_size": args.batch_size,
                     "samples_per_second": len(all_samples) / max(time.monotonic() - start, 1e-9)},
        "checkpoint_path": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha,
        "checkpoint_receipt_sha256": sha256(args.checkpoint_receipt),
        "tokenizer_sha256": sha256(args.tokenizer), "model_meta": model_info,
        "all_samples": len(all_samples), "policy_or_eos_exclusions": dict(sorted(drops.items())),
        "pass_rates_by_constraint_count": per_count,
        "pair_count": len(pair_rows), "prompts_with_pairs": len({r["prompt_id"] for r in pair_rows}),
        "pair_yield": len(pair_rows) / max(len(prompts), 1),
        "pairs_per_prompt_max": 2,
        "length_stats": {
            "chosen_median": statistics.median(chosen_lengths) if chosen_lengths else None,
            "rejected_median": statistics.median(rejected_lengths) if rejected_lengths else None,
            "chosen_min_max": [min(chosen_lengths), max(chosen_lengths)] if chosen_lengths else None,
            "rejected_min_max": [min(rejected_lengths), max(rejected_lengths)] if rejected_lengths else None,
        },
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "artifact_sha256": {name: sha256(out / name) for name in ("prompts.jsonl", "pairs.jsonl", "all_samples.jsonl")},
    }
    if args.degenerate_rejected:
        type_counts = Counter(row["pair_type"] for row in pair_rows)
        reason_counts = Counter(sample_reason for sample in all_samples
                                for sample_reason in degenerate_reasons(sample, tokenizer))
        degenerate_samples = sum(1 for sample in all_samples if degenerate_reasons(sample, tokenizer))
        report["degenerate_rejected"] = {
            "enabled": True,
            "pair_type_counts": {name: type_counts.get(name, 0) for name in ("single_violation", "degenerate")},
            "pair_yield_per_prompt_by_type": {name: type_counts.get(name, 0) / max(len(prompts), 1)
                                              for name in ("single_violation", "degenerate")},
            "degenerate_samples": degenerate_samples,
            "degenerate_sample_rate": degenerate_samples / max(len(all_samples), 1),
            "degenerate_reason_counts": dict(sorted(reason_counts.items())),
            "cap_without_eos_rate": reason_counts.get("cap_without_eos", 0) / max(len(all_samples), 1),
        }
    (out / "stats.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--checkpoint-receipt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ifc1-requests", type=Path, default=DEFAULT_IFC1)
    ap.add_argument("--ifc2-requests", type=Path, default=DEFAULT_IFC2)
    ap.add_argument("--ifc1-seed-receipt", type=Path, default=DEFAULT_PRIVATE / "build_stats.json")
    ap.add_argument("--ifc2-seed-receipt", type=Path, default=DEFAULT_PRIVATE / "ifc2_artemis_v1/source.json")
    ap.add_argument("--tokenizer", type=Path, default=REPO / "experiments/t64_quality/tokenizer.json")
    ap.add_argument("--lingua-python", type=Path, default=DEFAULT_LINGUA_PYTHON)
    ap.add_argument("--count", type=int, default=10_000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--prompt-seed", type=int, default=20261020)
    ap.add_argument("--sampling-seed", type=int, default=1996)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--degenerate-rejected", action="store_true",
                    help="when a prompt has a pass but no single-violation fail, allow a degenerate sample "
                         "(96-token cap without EOS, or a 4-gram repeated >= 3 times) as rejected")
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    args = ap.parse_args(argv)
    if args.k < 1 or args.max_new != 96 or args.batch_size < args.k or args.temperature <= 0 or not 0 < args.top_p <= 1:
        ap.error("invalid k, batch, temperature, top-p or max-new; max-new is fixed at 96")
    return args


def main():
    args = parse()
    print(json.dumps(mine(args), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
