#!/usr/bin/env python3
"""CPU greedy-acceptance replay for prompt-lookup / n-gram speculative drafts.

The target continuation is generated once by Dory's PyTorch reference. Draft
acceptance is then replayed against that fixed greedy continuation; proposal
position statistics are conditional on reaching that position after an exact
accepted prefix. No prompt or generated text is written to the result file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence


DEFAULT_MODEL_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/models/nvidia-dory1.0-4b-mxfp8")
DEFAULT_PANEL = Path(
    "/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_inputs/stageA_clean/docs.jsonl"
)
DEFAULT_MANIFEST = DEFAULT_PANEL.with_name("manifest.jsonl")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def first_utf8_window(text: str, max_bytes: int = 1024) -> str:
    """Return the longest initial Unicode string no larger than max_bytes."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    chars: list[str] = []
    used = 0
    for char in text:
        size = len(char.encode("utf-8"))
        if used + size > max_bytes:
            break
        chars.append(char)
        used += size
    return "".join(chars)


def select_rows(rows: Sequence[dict], limit: int) -> list[dict]:
    """Select a stable, domain-stratified sample proportional to source bytes."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if limit >= len(rows):
        return sorted(rows, key=lambda row: row["doc_id"])

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("domain", "unknown"))].append(row)
    domains = sorted(groups)
    totals = {
        domain: sum(int(row.get("bytes", len(row["text"].encode("utf-8")))) for row in groups[domain])
        for domain in domains
    }
    total_bytes = sum(totals.values())
    raw_quotas = {domain: limit * totals[domain] / total_bytes for domain in domains}
    allocations = {domain: min(len(groups[domain]), math.floor(raw_quotas[domain])) for domain in domains}

    remaining = limit - sum(allocations.values())
    while remaining:
        candidates = [domain for domain in domains if allocations[domain] < len(groups[domain])]
        if not candidates:
            break
        domain = max(
            candidates,
            key=lambda item: (raw_quotas[item] - allocations[item], item),
        )
        allocations[domain] += 1
        remaining -= 1

    selected: list[dict] = []
    for domain in domains:
        candidates = sorted(
            groups[domain],
            key=lambda row: (sha256_text(str(row["doc_id"])), str(row["doc_id"])),
        )
        selected.extend(candidates[: allocations[domain]])
    return sorted(
        selected,
        key=lambda row: (str(row.get("domain", "unknown")), sha256_text(str(row["doc_id"]))),
    )


def prompt_ngram_proposal(context: Sequence[int], n: int, k: int) -> list[int]:
    """Copy tokens after the most recent earlier match of the context suffix."""
    if n < 1 or k < 1:
        raise ValueError("n and k must be positive")
    if len(context) <= n:
        return []
    suffix = tuple(context[-n:])
    for start in range(len(context) - n - 1, -1, -1):
        if tuple(context[start : start + n]) == suffix:
            return list(context[start + n : start + n + k])
    return []


@dataclass
class ReplayCounters:
    k: int
    windows: int = 0
    verify_steps: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    target_fallback_tokens: int = 0
    draft_seconds_host: float = 0.0
    proposals_by_position: list[int] = field(init=False)
    reached_by_position: list[int] = field(init=False)
    accepted_by_position: list[int] = field(init=False)
    accepted_prefix_histogram: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.proposals_by_position = [0] * self.k
        self.reached_by_position = [0] * self.k
        self.accepted_by_position = [0] * self.k
        self.accepted_prefix_histogram = [0] * (self.k + 1)

    def replay_window(
        self,
        prompt: Sequence[int],
        target: Sequence[int],
        propose: Callable[[Sequence[int], int], Sequence[int]],
    ) -> None:
        cursor = 0
        self.windows += 1
        while cursor < len(target):
            context = list(prompt) + list(target[:cursor])
            draft_start = time.perf_counter()
            proposal = list(propose(context, self.k))[: self.k]
            self.draft_seconds_host += time.perf_counter() - draft_start
            remaining = len(target) - cursor
            proposed_here = min(len(proposal), remaining)
            self.verify_steps += 1
            self.proposed_tokens += proposed_here
            for position in range(proposed_here):
                self.proposals_by_position[position] += 1

            matched = 0
            for position in range(proposed_here):
                self.reached_by_position[position] += 1
                if proposal[position] != target[cursor + position]:
                    break
                self.accepted_by_position[position] += 1
                matched += 1

            self.accepted_prefix_histogram[matched] += 1
            self.accepted_tokens += matched
            advance = min(matched + 1, remaining)
            self.target_fallback_tokens += advance - matched
            cursor += advance

    def summary(self) -> dict:
        def ratio(numerator: int, denominator: int) -> float | None:
            return round(numerator / denominator, 6) if denominator else None

        return {
            "windows": self.windows,
            "verify_steps": self.verify_steps,
            "proposed_tokens": self.proposed_tokens,
            "accepted_tokens": self.accepted_tokens,
            "target_fallback_tokens": self.target_fallback_tokens,
            "draft_seconds_host": round(self.draft_seconds_host, 6),
            "draft_ms_per_verify_host": ratio(self.draft_seconds_host * 1000, self.verify_steps),
            "draft_ms_per_target_token_host": ratio(
                self.draft_seconds_host * 1000,
                self.accepted_tokens + self.target_fallback_tokens,
            ),
            "mean_proposed_tokens_per_verify": ratio(self.proposed_tokens, self.verify_steps),
            "mean_accepted_tokens_per_verify": ratio(self.accepted_tokens, self.verify_steps),
            "target_tokens_per_verify": ratio(
                self.accepted_tokens + self.target_fallback_tokens, self.verify_steps
            ),
            "accepted_over_all_proposals": ratio(self.accepted_tokens, self.proposed_tokens),
            "accepted_prefix_histogram": {
                str(position): count
                for position, count in enumerate(self.accepted_prefix_histogram)
            },
            "positions": [
                {
                    "position": position + 1,
                    "proposal_slots": self.proposals_by_position[position],
                    "prefix_reached": self.reached_by_position[position],
                    "accepted": self.accepted_by_position[position],
                    "acceptance_given_reached": ratio(
                        self.accepted_by_position[position], self.reached_by_position[position]
                    ),
                    "accepted_per_verify": ratio(
                        self.accepted_by_position[position], self.verify_steps
                    ),
                }
                for position in range(self.k)
            ],
        }


def replay_ngram(
    prompt: Sequence[int], target: Sequence[int], n: int, k: int
) -> ReplayCounters:
    counters = ReplayCounters(k=k)
    counters.replay_window(
        prompt,
        target,
        lambda context, width: prompt_ngram_proposal(context, n=n, k=width),
    )
    if counters.accepted_tokens + counters.target_fallback_tokens != len(target):
        raise AssertionError("accepted and target fallback tokens do not cover the target")
    return counters


def read_panel(panel_path: Path, manifest_path: Path) -> list[dict]:
    docs = [json.loads(line) for line in panel_path.open(encoding="utf-8") if line.strip()]
    manifest = {}
    for line in manifest_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        meta = json.loads(line)
        manifest[meta["doc_id"]] = {
            "domain": meta.get("domain", "unknown"),
            "bytes": meta.get("bytes"),
        }
    rows = []
    for doc in docs:
        meta = manifest.get(doc["doc_id"])
        if meta is None:
            raise ValueError("Stage A manifest does not cover every document")
        rows.append(
            {
                "doc_id": doc["doc_id"],
                "text": doc["text"],
                "domain": meta.get("domain", "unknown"),
                "bytes": int(meta.get("bytes", len(doc["text"].encode("utf-8")))),
            }
        )
    return rows


def run(args: argparse.Namespace) -> dict:
    if args.threads < 1 or args.threads > 4:
        raise ValueError("threads must be between 1 and 4 for this host task")
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens must be positive")
    if args.window_bytes < 1:
        raise ValueError("window-bytes must be positive")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "experiments" / "dory_ref"))
    import torch
    from tokenizers import Tokenizer
    from dory_ref import Dory

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    rows = read_panel(args.panel, args.manifest)
    chosen = select_rows(rows, min(args.max_windows, len(rows)))
    if not chosen:
        raise ValueError("Stage A selection is empty")
    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos = tokenizer.token_to_id("<s>")
    if bos is None:
        raise ValueError("Dory tokenizer has no <s> token")

    load_start = time.perf_counter()
    model = Dory(device="cpu", model_dir=args.model_dir)
    model_load_seconds = time.perf_counter() - load_start
    if model.dev.type != "cpu":
        raise AssertionError("target was not loaded on CPU")

    n_values = (1, 2, 3)
    k_values = (2, 4, 8)
    overall: dict[str, ReplayCounters] = {}
    by_domain: dict[str, dict[str, ReplayCounters]] = defaultdict(dict)
    domains = Counter()
    window_token_counts: list[int] = []
    window_byte_counts: list[int] = []
    target_seconds = 0.0
    target_tokens = 0

    for index, row in enumerate(chosen, start=1):
        window = first_utf8_window(row["text"], args.window_bytes)
        window_bytes = len(window.encode("utf-8"))
        prompt_ids = [bos] + tokenizer.encode(window, add_special_tokens=False).ids
        if len(prompt_ids) + args.max_new_tokens > 8192:
            raise ValueError("prompt plus continuation exceeds Dory reference position range")
        start = time.perf_counter()
        target = model.generate(prompt_ids, args.max_new_tokens, loops=args.target_loops)
        elapsed = time.perf_counter() - start
        target_seconds += elapsed
        target_tokens += len(target)
        window_token_counts.append(len(prompt_ids))
        window_byte_counts.append(window_bytes)
        domain = str(row["domain"])
        domains[domain] += 1

        for n in n_values:
            for k in k_values:
                key = f"prompt_lookup_ngram_n{n}/k{k}"
                acc = overall.setdefault(key, ReplayCounters(k=k))
                per_domain = by_domain[domain].setdefault(key, ReplayCounters(k=k))
                propose = lambda context, width, n=n: prompt_ngram_proposal(context, n, width)
                acc.replay_window(prompt_ids, target, propose)
                per_domain.replay_window(prompt_ids, target, propose)
        if index == 1 or index % 8 == 0 or index == len(chosen):
            print(
                f"target windows={index}/{len(chosen)} generated={target_tokens} "
                f"target_seconds={target_seconds:.1f}",
                file=sys.stderr,
                flush=True,
            )

    rows_bytes = [len(row["text"].encode("utf-8")) for row in rows]
    selected_ids = sorted(str(row["doc_id"]) for row in chosen)
    model_sum_file = args.model_dir / "model.safetensors.sha256"
    expected_model_sha = model_sum_file.read_text(encoding="utf-8").split()[0]
    payload = {
        "schema_version": 1,
        "evidence_class": "HOST",
        "target": {
            "model": "NVIDIA Nemotron-Labs Dory 1.0 4B MXFP8 reference",
            "reference": "experiments/dory_ref/dory_ref.py",
            "model_file_sha256_from_sidecar": expected_model_sha,
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "compute": "PyTorch CPU BF16; MXFP8 weights exact-dequantized to BF16 by reference loader",
            "loops": args.target_loops,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
        },
        "dataset": {
            "panel_path": str(args.panel),
            "manifest_path": str(args.manifest),
            "docs_sha256": sha256_file(args.panel),
            "manifest_sha256": sha256_file(args.manifest),
            "source_documents": len(rows),
            "source_bytes": sum(rows_bytes),
            "selected_documents_and_windows": len(chosen),
            "window_policy": f"first at most {args.window_bytes} UTF-8 bytes per selected document; one window per document",
            "selection": "domain-stratified proportional to manifest raw bytes; within domain, SHA256(doc_id) ascending",
            "selected_doc_id_set_sha256": sha256_text("\n".join(selected_ids)),
            "selected_domains": dict(sorted(domains.items())),
            "window_bytes_min": min(window_byte_counts),
            "window_bytes_mean": round(sum(window_byte_counts) / len(window_byte_counts), 3),
            "prompt_tokens_min_including_bos": min(window_token_counts),
            "prompt_tokens_mean_including_bos": round(sum(window_token_counts) / len(window_token_counts), 3),
        },
        "run": {
            "host_platform": platform.platform(),
            "nice_level": os.getpriority(os.PRIO_PROCESS, 0),
            "model_load_seconds_host": round(model_load_seconds, 3),
            "target_generation_seconds_host": round(target_seconds, 3),
            "target_tokens_host": target_tokens,
            "target_generation_tokens_per_second_host": round(target_tokens / target_seconds, 4)
            if target_seconds
            else None,
            "windows": len(chosen),
            "tokens_per_window": args.max_new_tokens,
        },
        "drafts": {
            key: {
                "overall": counters.summary(),
                "by_domain": {
                    domain: by_domain[domain][key].summary()
                    for domain in sorted(by_domain)
                },
            }
            for key, counters in sorted(overall.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--window-bytes", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--target-loops", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "windows": result["run"]["windows"],
                "target_tokens_host": result["run"]["target_tokens_host"],
                "target_generation_tokens_per_second_host": result["run"]["target_generation_tokens_per_second_host"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
