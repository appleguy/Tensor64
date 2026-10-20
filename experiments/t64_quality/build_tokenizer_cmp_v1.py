#!/usr/bin/env python3
"""Build the matched 8K/12K/16K tokenizer comparison artifacts.

All WRX80 outputs are caller-selected paths under the authorized task directory.
The source corpus roots are opened read-only.  The script is intentionally
CPU-only and applies a BelowNormal priority, a Rayon thread limit, a live W5P
step-rate tripwire, a 32 GiB free-memory floor, and a 200 MiB/s T: I/O ceiling.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
from collections import OrderedDict
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any, Iterable

FROZEN_SHA256 = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
SPECIAL = ("<|endoftext|>", "<|pad|>")
FAMILIES = ("general", "simplewiki", "facts")
MIX = {"general": 0.78, "simplewiki": 0.06, "facts": 0.16}
VOCABS = (8192, 12288, 16384)
OUTPUT_ROOT = Path(r"T:\z-scratch\t64q1\tok_cmp_20261019")
WIN_TRAIN_RUNS = Path(r"T:\z-scratch\t64q1\runs")
MIN_FREE_RAM = 32 * 1024**3
MAX_T_IO = 200 * 1024**2
SAFE_T_IO = 50 * 1024**2


def sha256_file(path: Path, limiter: "RateLimiter | None" = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            if limiter is not None and path.drive.upper() == "T:":
                limiter.account(min(8 << 20, max(0, path.stat().st_size - stream.tell())))
            block = stream.read(8 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _set_windows_priority(priority: int = 0x00004000) -> None:
    if os.name != "nt":
        return
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel.SetPriorityClass.restype = ctypes.c_int
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), priority):
        raise OSError("could not set BelowNormal priority")


def _set_affinity(cores: int) -> None:
    if os.name != "nt":
        return
    count = min(max(cores, 1), 64)
    mask = (1 << count) - 1
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    kernel.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.c_size_t(mask)):
        raise OSError(f"could not restrict process to {cores} CPU cores")


def _free_ram_bytes() -> int:
    if os.name != "nt":
        return 1 << 62

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPhys)


class ResourceMonitor:
    """Enforce the WRX80 host bounds and record any W5P slowdown response."""

    def __init__(self, output_root: Path, threads: int, enabled: bool = True):
        self.output_root = output_root
        self.enabled = enabled and os.name == "nt"
        self.thread_limit = min(max(int(threads), 1), 8)
        self.stop_event = threading.Event()
        self.abort_event = threading.Event()
        self.io_throttled = threading.Event()
        self._lock = threading.Lock()
        self._rate_state: dict[str, tuple[int, float]] = {}
        self._file_state: dict[str, int] = {}
        self._thread: threading.Thread | None = None
        self.log_path = output_root / "resource_monitor.jsonl"
        if self.enabled:
            self._prime_progress()
            if _free_ram_bytes() < MIN_FREE_RAM:
                raise RuntimeError("WRX80 free RAM is below the 32 GiB task floor")
            _set_windows_priority()
            _set_affinity(self.thread_limit)
            self._record({"event": "start", "threads": self.thread_limit,
                          "free_ram_bytes": _free_ram_bytes()})
            self._thread = threading.Thread(target=self._monitor, daemon=True)
            self._thread.start()

    def _record(self, item: dict[str, Any]) -> None:
        if not self.enabled:
            return
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **item}
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            stream.flush()

    @staticmethod
    def _w5p_paths() -> list[Path]:
        try:
            return [p / "progress.jsonl" for p in WIN_TRAIN_RUNS.glob("longq_W5P_*")
                    if (p / "progress.jsonl").is_file()]
        except OSError:
            return []

    def _prime_progress(self) -> None:
        for path in self._w5p_paths():
            try:
                size = path.stat().st_size
                with path.open("rb") as stream:
                    stream.seek(max(0, size - (256 << 10)))
                    raw = stream.read(256 << 10)
                self._file_state[str(path)] = size
                for line in reversed(raw.splitlines()):
                    if not line:
                        continue
                    item = json.loads(line)
                    if "tok_s" in item and "step" in item:
                        self._rate_state[str(path)] = (int(item["step"]), float(item["tok_s"]))
                        break
            except (OSError, ValueError, json.JSONDecodeError):
                continue

    @staticmethod
    def _sample_t_drive_io() -> int | None:
        if os.name != "nt":
            return 0
        script = (
            "(Get-CimInstance Win32_PerfFormattedData_PerfDisk_LogicalDisk "
            "| Where-Object {$_.Name -eq 'T:'} | Select-Object -ExpandProperty DiskBytesPersec)"
        )
        try:
            done = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", script],
                capture_output=True, text=True, timeout=4, check=False,
            )
            return int(done.stdout.strip()) if done.returncode == 0 and done.stdout.strip() else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    def _read_new_rates(self) -> None:
        for path in self._w5p_paths():
            key = str(path)
            try:
                size = path.stat().st_size
                offset = self._file_state.get(key, 0)
                # Read only a bounded tail: the task's own T: disk traffic
                # must remain well below the shared 200 MiB/s ceiling.
                if size < offset or size - offset > (256 << 10):
                    offset = max(0, size - (256 << 10))
                with path.open("rb") as stream:
                    stream.seek(offset)
                    data = stream.read()
                self._file_state[key] = size
                for line in data.splitlines():
                    if not line:
                        continue
                    item = json.loads(line)
                    if "tok_s" not in item or "step" not in item:
                        continue
                    step, rate = int(item["step"]), float(item["tok_s"])
                    old = self._rate_state.get(key)
                    if old and step > old[0] and rate < old[1]:
                        if self.thread_limit > 4:
                            self.thread_limit = 4
                            _set_affinity(4)
                            self._record({"event": "tok_s_drop", "run": path.parent.name,
                                          "step": step, "previous_tok_s": old[1],
                                          "tok_s": rate, "threads_restricted_to": 4})
                        else:
                            self._record({"event": "tok_s_drop_at_4", "run": path.parent.name,
                                          "step": step, "previous_tok_s": old[1], "tok_s": rate,
                                          "threads_remain_at": 4})
                    self._rate_state[key] = (step, rate)
            except (OSError, ValueError, json.JSONDecodeError):
                continue

    def _monitor(self) -> None:
        while not self.stop_event.wait(5):
            try:
                free = _free_ram_bytes()
                if free < MIN_FREE_RAM:
                    self.abort_event.set()
                    self._record({"event": "free_ram_floor", "free_ram_bytes": free})
                io_rate = self._sample_t_drive_io()
                if io_rate is None:
                    self.abort_event.set()
                    self._record({"event": "t_io_monitor_unavailable"})
                elif io_rate > MAX_T_IO:
                    self.io_throttled.set()
                    self._record({"event": "t_io_above_ceiling", "bytes_per_second": io_rate})
                else:
                    self.io_throttled.clear()
                self._read_new_rates()
                self._record({"event": "sample", "free_ram_bytes": free,
                              "t_bytes_per_second": io_rate, "thread_limit": self.thread_limit})
            except Exception as exc:
                self._record({"event": "monitor_error", "error": str(exc)})

    def wait_io(self) -> None:
        while self.enabled and self.io_throttled.is_set():
            self.check()
            time.sleep(1)
        self.check()

    def check(self) -> None:
        if self.abort_event.is_set():
            raise RuntimeError("WRX80 resource tripwire: stopping this CPU task")

    def close(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
        self._record({"event": "finish", "threads": self.thread_limit})


class RateLimiter:
    """Keep this task's own reads and writes below 50 MiB/s on T:."""

    def __init__(self, monitor: ResourceMonitor, rate: int = SAFE_T_IO):
        self.monitor = monitor
        self.rate = rate
        self.total = 0
        self.started = time.monotonic()

    @property
    def enabled(self) -> bool:
        return self.monitor.enabled

    def account(self, byte_count: int) -> None:
        self.total += max(0, int(byte_count))
        if not self.monitor.enabled or not self.rate:
            return
        target = self.total / self.rate
        remaining = target - (time.monotonic() - self.started)
        if remaining > 0:
            self.monitor.wait_io()
            time.sleep(min(remaining, 1.0))
        self.monitor.check()


def _load_tokenizer(path: Path):
    from tokenizers import Tokenizer
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return Tokenizer.from_file(str(path))


def _byte_tables():
    """GPT-2/ByteLevel's reversible byte-to-unicode alphabet."""
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    extra = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
    to_char = {b: chr(c) for b, c in zip(bs, cs)}
    to_byte = {chr(c): b for b, c in zip(bs, cs)}
    return to_char, to_byte


def byte_symbols(raw: bytes, to_char: dict[int, str] | None = None) -> str:
    table = to_char or _byte_tables()[0]
    return "".join(table[b] for b in raw)


def token_byte_lengths(tokenizer) -> list[int]:
    _, to_byte = _byte_tables()
    result = []
    for token_id in range(tokenizer.get_vocab_size(with_added_tokens=True)):
        piece = tokenizer.id_to_token(token_id)
        if piece in SPECIAL:
            result.append(0)
            continue
        try:
            result.append(sum(1 for char in piece if char in to_byte))
        except TypeError as exc:
            raise ValueError(f"invalid ByteLevel token id {token_id}") from exc
    return result


def read_spans(root: Path, split: str, family: str,
               limiter: RateLimiter | None = None) -> list[dict[str, Any]]:
    path = root / f"{split}_{family}.doc_spans.jsonl"
    if limiter is not None and path.drive.upper() == "T:":
        limiter.account(path.stat().st_size)
    rows = []
    last = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            lo, hi = int(row["start"]), int(row["end"])
            if lo != last or hi <= lo or len(row.get("sha256", "")) != 64:
                raise ValueError(f"invalid or unordered span in {path}")
            rows.append(row)
            last = hi
    return rows


def _forbidden_docs(audit_path: Path | None, policy_path: Path | None,
                    policy_sha: str | None,
                    limiter: RateLimiter | None = None) -> dict[str, set[str]]:
    forbidden = {family: set() for family in FAMILIES}
    if audit_path:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for hit in audit.get("exact_hits", []):
            if hit.get("split") == "train" and hit.get("family") in forbidden:
                forbidden[hit["family"]].add(hit["doc_sha256"])
    if policy_path:
        if not policy_sha or sha256_file(policy_path, limiter) != policy_sha:
            raise ValueError("policy-exclusion file SHA mismatch")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        for digest in policy.get("train", {}).get("general", []):
            forbidden["general"].add(digest)
    return forbidden


def _source_for(family: str, general_root: Path, knowledge_root: Path) -> Path:
    return general_root if family == "general" else knowledge_root


def _decode_doc(tokenizer, token_ids, expected_sha: str,
                verify_roundtrip: bool = True) -> tuple[str, bytes]:
    ids = list(map(int, token_ids))
    # Compiled v2 documents include their own terminal EOS. The source SHA
    # covers text bytes only, so verify content separately and preserve one EOS
    # when compiling the new tokenizer's document.
    if ids and ids[-1] == tokenizer.token_to_id("<|endoftext|>"):
        ids = ids[:-1]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    raw = text.encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("frozen-8K token shard failed lossless UTF-8/SHA round trip")
    if verify_roundtrip:
        ids2 = tokenizer.encode(text, add_special_tokens=False).ids
        if ids != ids2:
            raise ValueError("frozen-8K decode->encode token round trip failed")
    return text, raw


def build_sample(args, monitor: ResourceMonitor, limiter: RateLimiter) -> dict[str, Any]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    frozen_path = Path(args.frozen_tokenizer)
    if sha256_file(frozen_path, limiter) != FROZEN_SHA256:
        raise ValueError("frozen tokenizer SHA differs from the Lead's pinned 8K tokenizer")
    roots, _source_manifests = _load_source_roots(
        Path(args.general_root), Path(args.knowledge_root), limiter)
    general_manifest_sha = sha256_file(Path(args.general_root) / "build_manifest.json", limiter)
    source_audit = Path(args.locked_audit)
    if sha256_file(source_audit, limiter) != args.locked_audit_sha256:
        raise ValueError("source locked-eval audit SHA mismatch")
    audit_data = json.loads(source_audit.read_text(encoding="utf-8"))
    if audit_data.get("corpus_manifest_sha256") != general_manifest_sha:
        raise ValueError("locked-eval audit does not pin the exact L255 general root")
    policy_path = Path(args.policy_exclusions)
    policy_data = json.loads(policy_path.read_text(encoding="utf-8"))
    if (policy_data.get("schema") != "t64-policy-exclusion-list-v1"
            or policy_data.get("corpus_manifest_sha256") != general_manifest_sha):
        raise ValueError("policy exclusions do not pin the exact L255 general root")
    frozen = Tokenizer.from_file(str(frozen_path))
    if (frozen.get_vocab_size() != 8192 or
            tuple(frozen.id_to_token(i) for i in range(2)) != SPECIAL):
        raise ValueError("frozen tokenizer vocabulary or special-token IDs changed")
    forbidden = _forbidden_docs(
        Path(args.locked_audit) if args.locked_audit else None,
        Path(args.policy_exclusions) if args.policy_exclusions else None,
        args.policy_sha256,
        limiter,
    )
    roots = {"general": Path(args.general_root),
             "simplewiki": Path(args.knowledge_root),
             "facts": Path(args.knowledge_root)}
    val_hashes = {row["sha256"] for family in FAMILIES
                  for row in read_spans(roots[family], "val", family, limiter)}
    for family in FAMILIES:
        forbidden[family].update(val_hashes)
    budgets = {
        family: int(args.total_bytes * MIX[family])
        for family in FAMILIES
    }
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing to overwrite {out}")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        raise FileExistsError(f"partial output exists; inspect before retry: {tmp}")
    out.parent.mkdir(parents=True, exist_ok=True)
    totals = {family: 0 for family in FAMILIES}
    doc_counts = {family: 0 for family in FAMILIES}
    digest = hashlib.sha256()
    rng = __import__("numpy").random.default_rng(args.seed)
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as stream:
            for family in FAMILIES:
                root = roots[family]
                spans = read_spans(root, "train", family, limiter)
                eligible = [i for i, row in enumerate(spans)
                            if row["sha256"] not in forbidden[family]]
                order = rng.permutation(len(eligible))
                token_path = root / f"train_{family}.bin"
                tokens = __import__("numpy").memmap(token_path, dtype="<u2", mode="r")
                for order_index in order:
                    monitor.wait_io()
                    source_ordinal = eligible[int(order_index)]
                    span = spans[source_ordinal]
                    lo, hi = int(span["start"]), int(span["end"])
                    if root.drive and root.drive.upper() == "T:":
                        limiter.account((hi - lo) * 2)
                    doc_ids = tokens[lo:hi]
                    text, raw = _decode_doc(frozen, doc_ids, span["sha256"])
                    limiter.account(len(raw))
                    record = {
                        "family": family,
                        "source_ordinal": source_ordinal,
                        "sha256": span["sha256"],
                        "utf8_bytes": len(raw),
                        "text": text,
                    }
                    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                    encoded = line.encode("utf-8")
                    limiter.account(len(encoded))
                    stream.write(line)
                    digest.update(encoded)
                    totals[family] += len(raw)
                    doc_counts[family] += 1
                    if totals[family] >= budgets[family]:
                        break
                if totals[family] < budgets[family]:
                    raise RuntimeError(f"insufficient TRAIN bytes in {family}: {totals[family]}")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, out)
    except Exception:
        raise
    report = {
        "schema": "t64-tokenizer-cmp-training-sample-v1",
        "seed": args.seed,
        "source_split": "train",
        "mix_by_utf8_bytes": MIX,
        "target_total_bytes": args.total_bytes,
        "target_family_bytes": budgets,
        "actual_family_bytes": totals,
        "documents_by_family": doc_counts,
        "overshoot_bytes_by_family": {
            family: totals[family] - budgets[family] for family in FAMILIES
        },
        "forbidden_locked_eval_docs": len(_forbidden_docs(
            Path(args.locked_audit) if args.locked_audit else None, None, None, limiter)["general"]),
        "forbidden_policy_docs": max(0, len(forbidden["general"]) - len(_forbidden_docs(
            Path(args.locked_audit) if args.locked_audit else None, None, None, limiter)["general"])),
        "sample_path": str(out),
        "sample_sha256": sha256_file(out, limiter),
        "sample_file_bytes": out.stat().st_size,
        "frozen_tokenizer_sha256": FROZEN_SHA256,
    }
    report_path = out.with_name("training_sample_manifest.json")
    if report_path.exists():
        raise FileExistsError(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def train_tokenizer(sample_path: Path, out_dir: Path, vocab_size: int,
                    sample_sha: str, monitor: ResourceMonitor,
                    limiter: RateLimiter) -> dict[str, Any]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size not in VOCABS:
        raise ValueError(f"unsupported comparison vocabulary size: {vocab_size}")
    if not sample_path.is_file() or sample_path.is_symlink():
        raise FileNotFoundError(sample_path)
    if sha256_file(sample_path, limiter) != sample_sha:
        raise ValueError("training sample hash differs from its manifest")
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        raise FileExistsError(f"partial output exists; inspect before retry: {tmp_dir}")
    tmp_dir.mkdir(parents=True)
    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=list(SPECIAL),
        show_progress=True,
    )

    def texts():
        monitor.wait_io()
        with sample_path.open(encoding="utf-8") as stream:
            for line in stream:
                monitor.wait_io()
                limiter.account(len(line.encode("utf-8")))
                row = json.loads(line)
                yield row["text"]

    tokenizer.train_from_iterator(texts(), trainer=trainer)
    if (tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size or
            tuple(tokenizer.id_to_token(i) for i in range(2)) != SPECIAL):
        raise RuntimeError("fresh tokenizer failed requested size/special-token IDs")
    tokenizer.save(str(tmp_dir / "tokenizer.json"))
    tok_path = tmp_dir / "tokenizer.json"
    info = {
        "schema": "t64-tokenizer-cmp-tokenizer-v1",
        "vocab_size": vocab_size,
        "min_frequency": 2,
        "special_tokens": list(SPECIAL),
        "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL},
        "pre_tokenizer": "ByteLevel(add_prefix_space=false,use_regex=true)",
        "decoder": "ByteLevel",
        "normalizer": None,
        "byte_fallback": False,
        "initial_alphabet": "ByteLevel.alphabet()",
        "sample_sha256": sample_sha,
        "tokenizer_sha256": sha256_file(tok_path, limiter),
        "tokenizers_version": __import__("tokenizers").__version__,
    }
    (tmp_dir / "build_manifest.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_dir, out_dir)
    info["output_dir"] = str(out_dir)
    return info


def _load_source_roots(general_root: Path, knowledge_root: Path,
                       limiter: RateLimiter):
    roots = {"general": general_root, "simplewiki": knowledge_root, "facts": knowledge_root}
    manifests = {}
    for family, root in (("general", general_root), ("simplewiki", knowledge_root), ("facts", knowledge_root)):
        path = root / "build_manifest.json"
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        if limiter.enabled and path.drive.upper() == "T:":
            limiter.account(path.stat().st_size)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest.get("schema") != "t64-private-document-disjoint-corpus-v2"
                or manifest.get("tokenizer_sha256") != FROZEN_SHA256
                or manifest.get("source_group_split_verified") is not True
                or manifest.get("training_tokenizer_changed") is not False):
            raise ValueError(f"source root is not the pinned frozen-8K split: {root}")
        manifests[family] = manifest
    if not manifests["general"].get("programming_document_quarantine_sha256"):
        raise ValueError("general source root lacks the required code-quarantine receipt")
    if manifests["simplewiki"].get("english_only_no_code_screen") is not True:
        raise ValueError("knowledge source root lacks its English/no-code screen")
    return roots, manifests


def _load_tokenizer_set(output_root: Path, limiter: RateLimiter):
    from tokenizers import Tokenizer
    tokenizers = {}
    for vocab_size, short in zip(VOCABS, ("08k", "12k", "16k")):
        path = output_root / f"tok{short}" / "tokenizer.json"
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        tok = Tokenizer.from_file(str(path))
        if (tok.get_vocab_size(with_added_tokens=True) != vocab_size
                or tok.token_to_id("<|endoftext|>") != 0
                or tok.token_to_id("<|pad|>") != 1):
            raise ValueError(f"tokenizer contract mismatch: {path}")
        tokenizers[short] = tok
    return tokenizers


def _load_val_sample_exclusions(audit_root: Path, audit_path: Path,
                                audit_sha256: str, general_root: Path,
                                policy_path: Path, policy_sha256: str,
                                limiter: RateLimiter | None = None):
    """Load the L255 locked exclusions and union its pinned policy list."""
    from experiments.t64_quality.train_t64cs import load_locked_eval_exclusions
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import merge_policy_exclusions

    if sha256_file(audit_path, limiter) != audit_sha256:
        raise ValueError("source locked-eval audit SHA mismatch")
    exclusions, pinned = load_locked_eval_exclusions(audit_root, "refined")
    if pinned != sha256_file(general_root / "build_manifest.json", limiter):
        raise ValueError("val-rescore sample source is not the L255 refined root")
    exclusions = merge_policy_exclusions(exclusions, policy_path, policy_sha256, pinned)
    return exclusions, pinned


def _load_raw_text(tokenizer, tokens, span, limiter: RateLimiter,
                   verify_roundtrip: bool = True):
    lo, hi = int(span["start"]), int(span["end"])
    if tokens.filename and Path(tokens.filename).drive.upper() == "T:":
        limiter.account((hi - lo) * 2)
    return _decode_doc(tokenizer, tokens[lo:hi], span["sha256"], verify_roundtrip)


def _open_readonly_token_shard(path: Path, np):
    """Open one validated frozen-tokenizer shard without modifying its source."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size % 2:
        raise ValueError("invalid frozen source token shard: " + str(path))
    return np.memmap(path, dtype="<u2", mode="r")


def _take_probe(probe_counts: dict[Any, int], key: Any, limit: int = 3) -> bool:
    """Return true for the first `limit` probes recorded for each family/split."""
    count = probe_counts.get(key, 0)
    if count >= limit:
        return False
    probe_counts[key] = count + 1
    return True


def _ids_fit_vocab(ids: list[int], vocab_size: int) -> bool:
    """Check token bounds without rebuilding tokenizer vocabulary metadata per id."""
    return not ids or (min(ids) >= 0 and max(ids) < vocab_size)


def _source_span_utf8_bytes(tokens, span: dict[str, Any], byte_lengths) -> int:
    """Recover exact source byte length from frozen-tokenizer IDs without decoding text."""
    import numpy as np

    ids = tokens[int(span["start"]):int(span["end"])]
    return int(np.asarray(byte_lengths, dtype=np.uint8)[ids].sum(dtype=np.uint64))


def _write_json_line(stream, row: dict[str, Any], limiter: RateLimiter | None = None):
    line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    encoded = line.encode("utf-8")
    if limiter is not None:
        limiter.account(len(encoded))
    stream.write(line)


def _make_root_manifest(root: Path, families: list[str], tokenizer_path: Path,
                         source_manifests: dict[str, dict[str, Any]],
                         corpus_name: str, limiter: RateLimiter,
                         extra: dict[str, Any] | None = None) -> dict[str, Any]:
    files = {}
    token_counts = {}
    docs_by_family_split = {}
    for family in families:
        for split in ("train", "val"):
            bin_path = root / f"{split}_{family}.bin"
            span_path = root / f"{split}_{family}.doc_spans.jsonl"
            if not bin_path.is_file() or not span_path.is_file():
                raise FileNotFoundError(bin_path if not bin_path.is_file() else span_path)
            files[bin_path.name] = {"sha256": sha256_file(bin_path, limiter), "bytes": bin_path.stat().st_size}
            files[span_path.name] = {"sha256": sha256_file(span_path, limiter), "bytes": span_path.stat().st_size}
            token_counts[f"{family}:{split}"] = bin_path.stat().st_size // 2
            with span_path.open(encoding="utf-8") as stream:
                if limiter.enabled and span_path.drive.upper() == "T:":
                    limiter.account(span_path.stat().st_size)
                docs_by_family_split[f"{family}:{split}"] = sum(1 for line in stream if line.strip())
    if corpus_name == "general":
        order = root / "training_order.jsonl"
        files[order.name] = {"sha256": sha256_file(order, limiter), "bytes": order.stat().st_size}
    tok_sha = sha256_file(tokenizer_path, limiter)
    first_source = source_manifests["general"] if corpus_name == "general" else source_manifests["simplewiki"]
    report = {
        "schema": "t64-private-document-disjoint-corpus-v2",
        "source_group_split_verified": True,
        "tokenizer_sha256": tok_sha,
        "training_tokenizer_changed": False,
        "near_duplicate_or_source_family_overlap_certified": False,
        "training_sampler_document_boundary_aware_ready": True,
        "pretrain_only": True,
        "english_only_no_code_screen": True,
        "teacher_free": True,
        "corpus": f"tokenizer_cmp_{corpus_name}",
        "source_manifest_sha256": first_source.get("source_manifest_sha256"),
        "source_root_manifest_sha256": {
            "general": source_manifests["general"].get("_sha256"),
            "knowledge": source_manifests["simplewiki"].get("_sha256"),
        },
        "token_counts": token_counts,
        "docs_by_family_split": docs_by_family_split,
        "assistant_target_tokens": 0,
        "files": files,
        "content_exported_in_git": False,
    }
    if corpus_name == "general":
        report["programming_document_quarantine_sha256"] = first_source["programming_document_quarantine_sha256"]
        report["locked_eval_docs_excluded"] = int((extra or {}).get("locked_eval_docs_excluded", 0))
        report["policy_docs_excluded"] = int((extra or {}).get("policy_docs_excluded", 0))
    if extra:
        for key, value in extra.items():
            if corpus_name == "general" and key in {
                    "locked_eval_docs_excluded", "policy_docs_excluded"}:
                # These counters populate fields above and are intentionally
                # also passed as manifest extras by the compiler.
                continue
            if key in report:
                raise ValueError(f"manifest extra key collides: {key}")
            report[key] = value
    with (root / "build_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    return report


def _write_derived_lock_files(root: Path, source_audit: Path, source_audit_sha: str,
                              source_policy: Path, source_policy_sha: str,
                              manifest_sha: str, tokenizer_sha: str):
    if sha256_file(source_audit) != source_audit_sha:
        raise ValueError("source locked-eval audit SHA mismatch")
    if sha256_file(source_policy) != source_policy_sha:
        raise ValueError("source policy-exclusion list SHA mismatch")
    audit = json.loads(source_audit.read_text(encoding="utf-8"))
    audit["corpus_manifest_sha256"] = manifest_sha
    audit["tokenizer_sha256"] = tokenizer_sha
    audit_path = root / "tokcmp_locked_eval_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    audit_sha = sha256_file(audit_path)
    recipe = {
        "schema": "t64-tokenizer-cmp-locked-eval-recipe-v1",
        "arms": {name: {"locked_eval_audit_filename": audit_path.name,
                        "locked_eval_audit_sha256": audit_sha,
                        "manifest_sha256": manifest_sha,
                        "tokenizer_sha256": tokenizer_sha}
                 for name in ("conservative", "refined")},
    }
    recipe_path = root / "locked_eval_recipe.json"
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    policy = json.loads(source_policy.read_text(encoding="utf-8"))
    policy["corpus_manifest_sha256"] = manifest_sha
    policy["derived_from_policy_sha256"] = source_policy_sha
    policy_path = root / "policy_exclusions.json"
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"locked_eval_audit_sha256": audit_sha,
            "locked_eval_recipe_sha256": sha256_file(recipe_path),
            "locked_eval_recipe_path": str(recipe_path),
            "policy_exclusion_sha256": sha256_file(policy_path),
            "policy_exclusion_path": str(policy_path)}


def _byte_pieces(text: str, raw: bytes, start: int, end: int,
                 to_char: dict[int, str], pretokenizer,
                 pretoken_byte_ranges: list[tuple[int, int]] | None = None) -> list[str]:
    pieces = []
    if pretoken_byte_ranges is None:
        char_to_byte = [0]
        for char in text:
            char_to_byte.append(char_to_byte[-1] + len(char.encode("utf-8")))
        pretoken_byte_ranges = [
            (char_to_byte[char_start], char_to_byte[char_end])
            for _, (char_start, char_end) in pretokenizer.pre_tokenize_str(text)]
    for byte_start, byte_end in pretoken_byte_ranges:
        lo, hi = max(start, byte_start), min(end, byte_end)
        if lo < hi:
            piece = raw[lo:hi]
            pieces.append(byte_symbols(piece, to_char))
    return pieces


def _pretoken_byte_ranges(text: str, pretokenizer) -> list[tuple[int, int]]:
    char_to_byte = [0]
    for char in text:
        char_to_byte.append(char_to_byte[-1] + len(char.encode("utf-8")))
    return [(char_to_byte[a], char_to_byte[b])
            for _, (a, b) in pretokenizer.pre_tokenize_str(text)]


def _token_raw_bytes(tokenizer) -> list[bytes]:
    _, to_byte = _byte_tables()
    specials = {tokenizer.token_to_id(token) for token in SPECIAL}
    output = []
    for token_id in range(tokenizer.get_vocab_size(with_added_tokens=True)):
        if token_id in specials:
            output.append(b"")
            continue
        piece = tokenizer.id_to_token(token_id)
        try:
            output.append(bytes(to_byte[char] for char in piece))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"token {token_id} is not a ByteLevel byte sequence") from exc
    return output


def _encode_byte_pieces(tokenizer, pieces: list[str], special_suffix: list[str] | None = None) -> list[int]:
    ids = []
    for piece in pieces:
        # ``piece`` already contains ByteLevel's visible byte alphabet. Going
        # through tokenizer.encode(..., is_pretokenized=True) runs that
        # pre-tokenizer a second time and UTF-8 encodes symbols such as Ġ again.
        ids.extend(int(token.id) for token in tokenizer.model.tokenize(piece))
    for token in special_suffix or []:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"tokenizer lacks required special token {token}")
        ids.append(token_id)
    return ids


def _validate_frozen_sample_metrics(val_manifest: dict[str, Any],
                                    g1_manifest: dict[str, Any]) -> dict[str, Any]:
    """Fail closed if fixed byte samples no longer match frozen source counts."""
    families = val_manifest["families"]
    source_tokens = sum(int(row["source_target_tokens"]) for row in families.values())
    reencoded_tokens = sum(int(row["target_tokens_by_tokenizer"]["frozen8k"])
                           for row in families.values())
    delta = abs(reencoded_tokens - source_tokens) / max(1, source_tokens)
    if delta > 0.005:
        raise ValueError(f"frozen val re-encode token-count delta {delta:.4%} exceeds 0.5%")
    general = families["general"]
    general_bpt = (int(general["target_utf8_bytes"])
                   / max(1, int(general["target_tokens_by_tokenizer"]["frozen8k"])))
    if not 3.7 <= general_bpt <= 3.9:
        raise ValueError(f"frozen general-val bytes/token {general_bpt:.4f} outside 3.7-3.9")
    g1_source = int(g1_manifest["source_target_tokens"])
    g1_reencoded = int(g1_manifest["target_tokens_by_tokenizer"]["frozen8k"])
    if g1_reencoded != g1_source:
        raise ValueError(f"frozen G1 re-encode count {g1_reencoded} != source-id count {g1_source}")
    return {
        "frozen8k_val_source_target_tokens": source_tokens,
        "frozen8k_val_reencoded_target_tokens": reencoded_tokens,
        "frozen8k_val_count_delta_fraction": delta,
        "frozen8k_general_val_bytes_per_target_token": general_bpt,
        "frozen8k_g1_source_target_tokens": g1_source,
        "frozen8k_g1_reencoded_target_tokens": g1_reencoded,
    }


def _write_eval_samples(args, monitor: ResourceMonitor, limiter: RateLimiter) -> dict[str, Any]:
    """Persist exact byte windows sampled from val_rescore_v1 and a G1 val view."""
    import numpy as np
    import torch

    repo_root = Path(args.repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler

    general_root, knowledge_root = Path(args.general_root), Path(args.knowledge_root)
    frozen_path = Path(args.frozen_tokenizer)
    frozen = _load_tokenizer(frozen_path)
    tokens_by_name = _load_tokenizer_set(Path(args.output_root), limiter)
    all_tokenizers = {"frozen8k": frozen, **tokens_by_name}
    token_bytes = {name: _token_raw_bytes(tok) for name, tok in all_tokenizers.items()}
    max_token_bytes = max(max(map(len, table)) for table in token_bytes.values())
    context_bytes = max(256, 2 * max_token_bytes + 32)
    to_char, _ = _byte_tables()

    audit_root = Path(args.locked_audit).parent
    policy_path = Path(args.policy_exclusions)
    exclusions, pinned = _load_val_sample_exclusions(
        audit_root, Path(args.locked_audit), args.locked_audit_sha256,
        general_root, policy_path, args.policy_sha256, limiter)

    val_path = Path(args.output_root) / "val_rescore_windows.jsonl"
    g1_path = Path(args.output_root) / "g1_val_documents.jsonl"
    if val_path.exists() or val_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite fixed evaluation sample: {val_path}")
    if (g1_path.exists() or g1_path.is_symlink()) and not args.reuse_g1_manifest:
        raise FileExistsError(f"refusing to overwrite fixed evaluation sample: {g1_path}")
    if args.reuse_g1_manifest and (not g1_path.is_file() or g1_path.is_symlink()):
        raise FileNotFoundError(f"G1 sample reuse requested but sample is unavailable: {g1_path}")

    val_manifest = {"schema": "t64-tokenizer-cmp-val-window-sample-v1",
                    "seed": 1996, "windows_per_family": args.val_seqs,
                    "seq_len_source_tokens": args.seq_len,
                    "source_general_manifest_sha256": pinned,
                    "policy_exclusion_sha256": args.policy_sha256,
                    "families": {}}
    pretoken_cache: OrderedDict[str, list[tuple[int, int]]] = OrderedDict()
    family_source_token_totals = {family: 0 for family in FAMILIES}
    with val_path.open("x", encoding="utf-8", newline="\n") as stream:
        for family in FAMILIES:
            family_bytes = 0
            family_token_totals = {name: 0 for name in all_tokenizers}
            salt = sum((i + 1) * value for i, value in enumerate(family.encode()))
            family_roots = {family: knowledge_root} if family in ("simplewiki", "facts") else None
            sampler, _stats = build_eval_disjoint_sampler(
                general_root, "val", args.seq_len, {family: 1.0},
                frozen.token_to_id("<|endoftext|>"), 8192, 1996 + salt,
                exclusions, family_roots=family_roots, left_ctx_len=2)
            data = sampler.tokens[family]
            spans_path = (family_roots[family] if family_roots else general_root) / f"val_{family}.doc_spans.jsonl"
            spans = read_spans(spans_path.parent, "val", family, limiter)
            by_start = {int(row["start"]): ordinal for ordinal, row in enumerate(spans)}
            count = 0
            for first in range(0, args.val_seqs, 16):
                batch_n = min(16, args.val_seqs - first)
                x, y, left, _valid, metadata = sampler.batch_with_metadata(batch_n, torch.device("cpu"))
                for local in range(batch_n):
                    monitor.check()
                    meta = metadata[local]
                    span_ordinal = by_start.get(meta["document_start"])
                    if span_ordinal is None:
                        raise ValueError("val sampler metadata did not map to the frozen document span")
                    span = spans[span_ordinal]
                    text, raw = _load_raw_text(frozen, data, span, limiter)
                    cached_ranges = pretoken_cache.get(span["sha256"])
                    if cached_ranges is None:
                        cached_ranges = _pretoken_byte_ranges(text, frozen.pre_tokenizer)
                        pretoken_cache[span["sha256"]] = cached_ranges
                        if len(pretoken_cache) > 16:
                            pretoken_cache.popitem(last=False)
                    else:
                        pretoken_cache.move_to_end(span["sha256"])
                    lo, hi = int(span["start"]), int(span["end"])
                    doc_ids = np.asarray(data[lo:hi], dtype=np.int64)
                    byte_lens = [len(token_bytes["frozen8k"][int(token_id)]) for token_id in doc_ids]
                    byte_offsets = np.concatenate(([0], np.cumsum(byte_lens, dtype=np.int64)))
                    if int(byte_offsets[-1]) != len(raw):
                        raise ValueError("frozen token byte map does not cover the source document")
                    rel_start = int(meta["token_start"]) - lo
                    rel_stop = int(meta["token_stop"]) - lo
                    # val_rescore scores y (positions start+1..stop), not x.
                    byte_start, byte_end = int(byte_offsets[rel_start + 1]), int(byte_offsets[rel_stop])
                    exact = raw[byte_start:byte_end]
                    valid = int(torch.count_nonzero(y[local] != -100).item())
                    if valid != rel_stop - rel_start - 1:
                        raise ValueError("val window target mask disagrees with token boundaries")
                    content = _byte_pieces(text, raw, byte_start, byte_end, to_char,
                                           frozen.pre_tokenizer, cached_ranges)
                    context = _byte_pieces(text, raw, max(0, byte_start - context_bytes), byte_start,
                                           to_char, frozen.pre_tokenizer, cached_ranges)
                    positions = doc_ids[rel_start + 1:rel_stop]
                    special_suffix = []
                    for pos, token_id in enumerate(positions):
                        piece = frozen.id_to_token(int(token_id))
                        if piece in SPECIAL:
                            if any(len(token_bytes["frozen8k"][int(x)]) for x in positions[pos + 1:]):
                                raise ValueError("special token occurs before the end of a val window")
                            special_suffix.append(piece)
                    token_counts = {}
                    for name, tok in all_tokenizers.items():
                        ids = _encode_byte_pieces(tok, content, special_suffix)
                        token_counts[name] = len(ids)
                        family_token_totals[name] += len(ids)
                    family_source_token_totals[family] += valid
                    family_bytes += len(exact)
                    row = {"family": family, "window_index": count,
                           "source_doc_ordinal": span_ordinal, "source_doc_sha256": span["sha256"],
                           "source_token_start": int(meta["token_start"]),
                           "source_token_stop": int(meta["token_stop"]),
                           "utf8_bytes": len(exact),
                           "target_tokens_by_tokenizer": token_counts,
                           "utf8_bytes_b64": base64.b64encode(exact).decode("ascii"),
                           "utf8_bytes_sha256": hashlib.sha256(exact).hexdigest(),
                           "content_pieces": content, "context_pieces": context,
                           "special_suffix": special_suffix,
                           "valid_source_target_tokens": valid,
                           "source_x_ids": x[local].tolist(),
                           "source_y_ids": y[local].tolist(),
                           "source_left_context_ids": left[local].tolist()}
                    _write_json_line(stream, row, limiter)
                    count += 1
            if count != args.val_seqs:
                raise RuntimeError(f"fixed val sampler yielded {count} windows for {family}, expected {args.val_seqs}")
            val_manifest["families"][family] = {
                "windows": count, "target_utf8_bytes": family_bytes,
                "source_target_tokens": family_source_token_totals[family],
                "target_tokens_by_tokenizer": family_token_totals,
                "bytes_per_target_token": {
                    name: family_bytes / max(1, total) for name, total in family_token_totals.items()}}
        stream.flush(); os.fsync(stream.fileno())

    g1_root = Path(args.g1_root)
    view = Path(args.g1_val_view)
    g1_manifest_sha = sha256_file(g1_root / "build_manifest.json", limiter)
    view_receipt_path = view.with_name(view.name[:-len("_doc_ordinals.npy")] + "_receipt.json")
    view_receipt = json.loads(view_receipt_path.read_text(encoding="utf-8"))
    if (view_receipt.get("root_manifest_sha256") != g1_manifest_sha
            or view_receipt.get("locked_eval_hit_count") != 0):
        raise ValueError("G1 val view receipt does not match its root or contains locked-eval hits")
    g1_manifest_out = {"schema": "t64-tokenizer-cmp-g1-val-sample-v1", "seed": 1996,
                       "sampled_documents": args.g1_doc_count,
                       "source_manifest_sha256": g1_manifest_sha,
                       "source_view_index_sha256": sha256_file(view, limiter),
                       "source_view_receipt_sha256": sha256_file(view_receipt_path, limiter),
                       "view_locked_eval_hit_count": 0}
    if args.reuse_g1_manifest:
        previous_manifest = json.loads(Path(args.reuse_g1_manifest).read_text(encoding="utf-8"))
        previous_g1 = previous_manifest.get("g1_windows_manifest", {})
        if any(previous_g1.get(key) != value for key, value in g1_manifest_out.items()):
            raise ValueError("existing G1 sample manifest does not match the requested source view")
        if (previous_manifest.get("g1_windows_bytes") != g1_path.stat().st_size
                or previous_manifest.get("g1_windows_sha256") != sha256_file(g1_path, limiter)):
            raise ValueError("existing G1 sample does not match its recorded manifest")
        g1_manifest_out = previous_g1
    else:
        g1_sampler = DocumentMaskedSamplerV2(
            g1_root, "val", args.seq_len, {"general": 1.0},
            eos_token_id=frozen.token_to_id("<|endoftext|>"), vocab_size=8192,
            seed=1996, view_indices={"general": view})
        ordinal_view = g1_sampler.docs["general"].ordinals
        if args.g1_doc_count > len(ordinal_view):
            raise ValueError("requested G1 document sample exceeds the capped val view")
        chosen_positions = np.random.default_rng(1996).permutation(len(ordinal_view))[:args.g1_doc_count]
        chosen_ordinals = [int(ordinal_view[int(index)]) for index in chosen_positions]
        base = g1_sampler.docs["general"].base
        sha_path = g1_root / "general.doc_spans.sha256.bin"
        if not sha_path.is_file() or sha_path.is_symlink() or sha_path.stat().st_size != len(base) * 32:
            raise ValueError("G1 binary document SHA sidecar is missing or malformed")
        hash_rows = np.memmap(sha_path, dtype="V32", mode="r", shape=(len(base),))
        g1_tokens = g1_sampler.tokens["general"]
        with g1_path.open("x", encoding="utf-8", newline="\n") as stream:
            g1_bytes = 0
            g1_source_tokens = 0
            g1_token_totals = {name: 0 for name in all_tokenizers}
            for sample_index, ordinal in enumerate(chosen_ordinals):
                monitor.wait_io(); monitor.check()
                lo, hi = base[ordinal]
                digest = bytes(hash_rows[ordinal]).hex()
                span = {"start": int(lo), "end": int(hi), "sha256": digest}
                text, raw = _load_raw_text(frozen, g1_tokens, span, limiter)
                ranges = _pretoken_byte_ranges(text, frozen.pre_tokenizer)
                content = _byte_pieces(text, raw, 0, len(raw), to_char, frozen.pre_tokenizer, ranges)
                token_counts = {name: len(_encode_byte_pieces(tok, content, ["<|endoftext|>"]))
                                for name, tok in all_tokenizers.items()}
                source_token_count = int(hi - lo)
                if token_counts["frozen8k"] != source_token_count:
                    raise ValueError("frozen G1 re-encode count differs from source document token count")
                g1_bytes += len(raw)
                g1_source_tokens += source_token_count
                for name, count in token_counts.items():
                    g1_token_totals[name] += count
                row = {"sample_index": sample_index, "source_doc_ordinal": ordinal,
                       "source_doc_sha256": digest, "utf8_bytes": len(raw),
                       "source_target_tokens": source_token_count,
                       "target_tokens_by_tokenizer": token_counts,
                       "utf8_bytes_b64": base64.b64encode(raw).decode("ascii"),
                       "utf8_bytes_sha256": hashlib.sha256(raw).hexdigest(),
                       "content_pieces": content, "append_eos": True}
                _write_json_line(stream, row, limiter)
            stream.flush(); os.fsync(stream.fileno())
        g1_manifest_out["target_utf8_bytes"] = g1_bytes
        g1_manifest_out["source_target_tokens"] = g1_source_tokens
        g1_manifest_out["target_tokens_by_tokenizer"] = g1_token_totals
        g1_manifest_out["bytes_per_target_token"] = {
            name: g1_bytes / max(1, total) for name, total in g1_token_totals.items()}
    validation_checks = _validate_frozen_sample_metrics(val_manifest, g1_manifest_out)
    return {"val_windows_path": str(val_path), "val_windows_sha256": sha256_file(val_path, limiter),
            "val_windows_bytes": val_path.stat().st_size, "val_windows_manifest": val_manifest,
            "g1_windows_path": str(g1_path), "g1_windows_sha256": sha256_file(g1_path, limiter),
            "g1_windows_bytes": g1_path.stat().st_size, "g1_windows_manifest": g1_manifest_out,
            "validation_checks": validation_checks,
            "max_token_byte_length": max_token_bytes, "context_bytes_per_window": context_bytes}


def _interleave_selected(selected: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Build the deterministic L255 family-mix order from selected documents."""
    cursors = {family: 0 for family in FAMILIES}
    family_seen = {family: 0 for family in FAMILIES}
    order_rows = []
    total_seen = 0
    while any(cursors[family] < len(selected[family]) for family in FAMILIES):
        candidates = [family for family in FAMILIES
                      if cursors[family] < len(selected[family])]
        family = max(candidates, key=lambda candidate: (
            MIX[candidate] * (total_seen + selected[candidate][cursors[candidate]]["fresh8k_tokens"])
            - family_seen[candidate], -FAMILIES.index(candidate)))
        local_ordinal = cursors[family]
        item = selected[family][local_ordinal]
        order_rows.append({"family": family, "ordinal": local_ordinal,
                           "sha256": item["sha256"], "utf8_bytes": item["utf8_bytes"],
                           "fresh8k_tokens": item["fresh8k_tokens"]})
        family_seen[family] += item["fresh8k_tokens"]
        total_seen += item["fresh8k_tokens"]
        cursors[family] += 1
    return order_rows


def _selection_metadata(args, manifests: dict[str, dict[str, Any]],
                        tokenizer_sha256: str, quotas: dict[str, int]) -> dict[str, Any]:
    return {
        "schema": "t64-tokenizer-cmp-selection-plan-v1",
        "selection_algorithm": "rng-permutation-filter-batch-encode-v1",
        "general_manifest_sha256": manifests["general"]["_sha256"],
        "knowledge_manifest_sha256": manifests["simplewiki"]["_sha256"],
        "frozen_tokenizer_sha256": FROZEN_SHA256,
        "fresh8k_tokenizer_sha256": tokenizer_sha256,
        "locked_audit_sha256": args.locked_audit_sha256,
        "policy_exclusions_sha256": args.policy_sha256,
        "seed": int(args.seed),
        "target_fresh8k_tokens": int(args.total_tokens),
        "mix_by_fresh8k_tokens": MIX,
        "quota_by_family": quotas,
        "selection_batch_size": int(args.encode_batch_size),
    }


def _write_selection_plan(path: Path, payload: dict[str, Any], limiter: RateLimiter) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if path.exists() or path.is_symlink() or tmp.exists() or tmp.is_symlink():
        raise FileExistsError(f"refusing to overwrite selection plan: {path}")
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")) + "\n"
    limiter.account(len(encoded.encode("utf-8")))
    with tmp.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _load_or_create_selection(args, manifests, train_spans, source, forbidden,
                              val_hashes, frozen, fresh8, quotas, monitor, limiter):
    """Persist the expensive deterministic selection so a compile restart can reuse it."""
    output_root = Path(args.output_root)
    plan_path = output_root / "corpora_selection_plan.json"
    tokenizer_path = output_root / "tok08k" / "tokenizer.json"
    metadata = _selection_metadata(
        args, manifests, sha256_file(tokenizer_path, limiter), quotas)

    def validate(payload):
        if payload.get("metadata") != metadata:
            raise ValueError("persisted selection plan does not match its pinned inputs")
        selected = payload.get("selected")
        selected_tokens = payload.get("selected_tokens")
        if not isinstance(selected, dict) or not isinstance(selected_tokens, dict):
            raise ValueError("persisted selection plan lacks selected rows/token totals")
        if set(selected) != set(FAMILIES):
            raise ValueError("persisted selection plan family set differs")
        expected_tokens = {family: 0 for family in FAMILIES}
        train_hashes: set[str] = set()
        frozen_byte_lengths = None
        if frozen is not None and source:
            import numpy as np
            frozen_byte_lengths = np.asarray(token_byte_lengths(frozen), dtype=np.uint8)
        for family in FAMILIES:
            if not isinstance(selected[family], list):
                raise ValueError("persisted selection rows must be lists")
            for item in selected[family]:
                ordinal = int(item["source_ordinal"])
                if not 0 <= ordinal < len(train_spans[family]):
                    raise ValueError("persisted selection source ordinal is out of range")
                source_row = train_spans[family][ordinal]
                digest = str(item["sha256"])
                source_bytes = source_row.get("utf8_bytes")
                if source_bytes is None and frozen_byte_lengths is not None and family in source:
                    source_bytes = _source_span_utf8_bytes(
                        source[family], source_row, frozen_byte_lengths)
                if source_bytes is None:
                    # Small in-memory fixtures do not carry tokenizer IDs or byte counts.
                    source_bytes = item["utf8_bytes"]
                if digest != source_row["sha256"] or int(item["utf8_bytes"]) != int(source_bytes):
                    raise ValueError("persisted selection row no longer matches its source span")
                if digest in forbidden[family] or digest in val_hashes or digest in train_hashes:
                    raise ValueError("persisted selection plan contains a forbidden or duplicate document")
                tokens = int(item["fresh8k_tokens"])
                if tokens <= 1:
                    raise ValueError("persisted selection plan contains an empty training document")
                expected_tokens[family] += tokens
                train_hashes.add(digest)
            if int(selected_tokens.get(family, -1)) != expected_tokens[family]:
                raise ValueError("persisted selection token total does not match its rows")
            if expected_tokens[family] < quotas[family]:
                raise ValueError("persisted selection plan does not meet a family token quota")
        order_rows = payload.get("order_rows")
        if order_rows != _interleave_selected(selected):
            raise ValueError("persisted global order rows do not match the selected family rows")
        return selected, expected_tokens, train_hashes, order_rows

    if plan_path.exists() or plan_path.is_symlink():
        if plan_path.is_symlink() or not plan_path.is_file():
            raise ValueError("persisted selection plan must be a regular file")
        limiter.account(plan_path.stat().st_size)
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        selected, selected_tokens, train_hashes, order_rows = validate(payload)
        return selected, selected_tokens, train_hashes, order_rows, plan_path
    if plan_path.with_name(plan_path.name + ".tmp").exists():
        raise FileExistsError(f"partial selection plan exists; inspect before retry: {plan_path}.tmp")

    rng = __import__("numpy").random.default_rng(args.seed)
    selected: dict[str, list[dict[str, Any]]] = {family: [] for family in FAMILIES}
    selected_tokens = {family: 0 for family in FAMILIES}
    train_hashes: set[str] = set()
    source_probe_counts = {family: 0 for family in FAMILIES}
    batch_size = int(args.encode_batch_size)
    for family in FAMILIES:
        spans = train_spans[family]
        order = iter(rng.permutation(len(spans)))
        while selected_tokens[family] < quotas[family]:
            candidates = []
            pending_hashes = set()
            while len(candidates) < batch_size:
                try:
                    order_index = next(order)
                except StopIteration:
                    break
                monitor.wait_io()
                monitor.check()
                ordinal = int(order_index)
                row = spans[ordinal]
                digest = row["sha256"]
                if (digest in forbidden[family] or digest in val_hashes
                        or digest in train_hashes or digest in pending_hashes):
                    continue
                verify_roundtrip = source_probe_counts[family] < 3
                text, raw = _load_raw_text(
                    frozen, source[family], row, limiter, verify_roundtrip)
                if verify_roundtrip:
                    source_probe_counts[family] += 1
                candidates.append((ordinal, row, text, raw))
                pending_hashes.add(digest)
            if not candidates:
                break
            encodings = fresh8.encode_batch([item[2] for item in candidates],
                                             add_special_tokens=False)
            for (ordinal, row, _text, raw), encoding in zip(candidates, encodings):
                n_tokens = len(encoding.ids) + 1
                if n_tokens <= 1:
                    continue
                selected[family].append({
                    "source_ordinal": ordinal, "sha256": row["sha256"],
                    "utf8_bytes": len(raw), "fresh8k_tokens": n_tokens})
                selected_tokens[family] += n_tokens
                train_hashes.add(row["sha256"])
                if selected_tokens[family] >= quotas[family]:
                    break
        if selected_tokens[family] < quotas[family]:
            raise RuntimeError(f"eligible TRAIN tokens insufficient for {family}: "
                               f"{selected_tokens[family]} < {quotas[family]}")

    order_rows = _interleave_selected(selected)
    payload = {"metadata": metadata, "selected": selected,
               "selected_tokens": selected_tokens, "order_rows": order_rows}
    _write_selection_plan(plan_path, payload, limiter)
    selected, selected_tokens, train_hashes, order_rows = validate(payload)
    return selected, selected_tokens, train_hashes, order_rows, plan_path


def compile_matched_corpora(args, monitor: ResourceMonitor, limiter: RateLimiter) -> dict[str, Any]:
    """Compile same source documents/order for the three fresh tokenizers."""
    import numpy as np

    output_root = Path(args.output_root)
    roots, manifests = _load_source_roots(Path(args.general_root), Path(args.knowledge_root), limiter)
    for family, root in (("general", Path(args.general_root)), ("simplewiki", Path(args.knowledge_root))):
        manifests[family]["_sha256"] = sha256_file(root / "build_manifest.json", limiter)
    manifests["facts"]["_sha256"] = manifests["simplewiki"]["_sha256"]
    source_audit = Path(args.locked_audit)
    source_policy = Path(args.policy_exclusions)
    frozen_path = Path(args.frozen_tokenizer)
    if sha256_file(frozen_path, limiter) != FROZEN_SHA256:
        raise ValueError("source frozen-8K tokenizer SHA mismatch")
    source_audit_sha = args.locked_audit_sha256
    source_policy_sha = args.policy_sha256
    if sha256_file(source_audit, limiter) != source_audit_sha:
        raise ValueError("source locked-eval audit SHA mismatch")
    if sha256_file(source_policy, limiter) != source_policy_sha:
        raise ValueError("source policy-exclusion SHA mismatch")
    source_policy_data = json.loads(source_policy.read_text(encoding="utf-8"))
    if (source_policy_data.get("schema") != "t64-policy-exclusion-list-v1"
            or source_policy_data.get("corpus_manifest_sha256") != manifests["general"]["_sha256"]):
        raise ValueError("policy-exclusion source does not pin the exact L255 general root")
    if source_audit.resolve() == source_policy.resolve():
        raise ValueError("audit and policy exclusion inputs unexpectedly alias")
    source_audit_data = json.loads(source_audit.read_text(encoding="utf-8"))
    if source_audit_data.get("corpus_manifest_sha256") != manifests["general"]["_sha256"]:
        raise ValueError("locked-eval audit does not pin the exact L255 general root")

    locked_only = _forbidden_docs(source_audit, None, None, limiter)
    forbidden = _forbidden_docs(source_audit, source_policy, source_policy_sha, limiter)
    val_spans = {family: read_spans(roots[family], "val", family, limiter) for family in FAMILIES}
    val_hashes = {row["sha256"] for family in FAMILIES for row in val_spans[family]}
    source = {}
    val_source = {}
    train_spans = {}
    for family in FAMILIES:
        root = roots[family]
        train_spans[family] = read_spans(root, "train", family, limiter)
        source[family] = _open_readonly_token_shard(
            root / f"train_{family}.bin", np)
        val_source[family] = _open_readonly_token_shard(
            root / f"val_{family}.bin", np)
    tokenizers = _load_tokenizer_set(output_root, limiter)
    vocab_sizes = {short: tok.get_vocab_size(with_added_tokens=True)
                   for short, tok in tokenizers.items()}
    eos = {name: tok.token_to_id("<|endoftext|>") for name, tok in tokenizers.items()}
    quota = {family: (int(args.total_tokens * MIX[family]) if family != "facts"
                      else args.total_tokens - sum(int(args.total_tokens * MIX[f]) for f in FAMILIES if f != "facts"))
             for family in FAMILIES}
    frozen = _load_tokenizer(frozen_path)
    fresh8 = tokenizers["08k"]
    selected, selected_tokens, train_hashes, order_rows, plan_path = _load_or_create_selection(
        args, manifests, train_spans, source, forbidden, val_hashes,
        frozen, fresh8, quota, monitor, limiter)
    planned_train_documents = sum(len(selected[family]) for family in FAMILIES)
    planned_val_documents = sum(
        1 for family in FAMILIES for row in val_spans[family]
        if row["sha256"] not in train_hashes)
    if args.selection_only:
        return {"selection_plan_path": str(plan_path),
                "selection_plan_sha256": sha256_file(plan_path, limiter),
                "selected_documents_by_family": {family: len(selected[family]) for family in FAMILIES},
                "selected_fresh8k_tokens_by_family": selected_tokens,
                "training_order_rows": len(order_rows), "selection_only": True}

    if args.benchmark_docs:
        if args.benchmark_docs < 1 or not args.benchmark_output_root:
            raise ValueError("compile benchmark requires a positive doc count and output root")
        if not Path(args.benchmark_output_root).resolve().is_relative_to(output_root.resolve()):
            raise ValueError("compile benchmark output must remain under the authorized task root")
        chosen_order = order_rows[:args.benchmark_docs]
        if len(chosen_order) != args.benchmark_docs:
            raise ValueError("persisted training order is shorter than the requested benchmark")
        benchmark_selected = {family: [] for family in FAMILIES}
        for row in chosen_order:
            benchmark_selected[row["family"]].append(selected[row["family"]][row["ordinal"]])
        selected = benchmark_selected
        selected_tokens = {family: sum(row["fresh8k_tokens"] for row in selected[family])
                           for family in FAMILIES}
        train_hashes = {row["sha256"] for family in FAMILIES for row in selected[family]}
        order_rows = chosen_order

    stage_roots: dict[str, Path] = {}
    stage_parent = Path(args.benchmark_output_root) if args.benchmark_docs else output_root
    for short in ("08k", "12k", "16k"):
        final = stage_parent / f"corpora_{short}"
        stage = final.with_name(final.name + ".tmp")
        if final.exists() or final.is_symlink() or stage.exists() or stage.is_symlink():
            raise FileExistsError(f"refusing to overwrite partial or completed corpus root: {final}")
        stage.mkdir(parents=True)
        (stage / "knowledge").mkdir()
        stage_roots[short] = stage

    streams = {}
    try:
        for short, stage in stage_roots.items():
            for family in FAMILIES:
                family_root = stage if family == "general" else stage / "knowledge"
                for split in ("train", "val"):
                    streams[(short, family, split, "bin")] = (family_root / f"{split}_{family}.bin").open("xb")
                    streams[(short, family, split, "spans")] = (family_root / f"{split}_{family}.doc_spans.jsonl").open(
                        "x", encoding="utf-8", newline="\n")

        metrics = {short: {"token_counts": {}, "docs": {}, "train_sample_count": 0}
                   for short in stage_roots}
        local_ordinals = {family: {item["source_ordinal"]: ordinal
                                   for ordinal, item in enumerate(selected[family])}
                          for family in FAMILIES}
        source_roundtrip_probes = {}
        fresh_decode_probes = {}
        compile_started = time.perf_counter()
        compiled_docs = 0
        for family in FAMILIES:
            monitor.check()
            splits = (("train", selected[family]),) if args.benchmark_docs else (
                ("train", selected[family]), ("val", val_spans[family]))
            for split, rows in splits:
                if split == "val":
                    # No exact source document can appear in both sides of the matched stream.
                    rows = [r for r in rows if r["sha256"] not in train_hashes]
                for batch_start in range(0, len(rows), args.encode_batch_size):
                    batch_rows = rows[batch_start:batch_start + args.encode_batch_size]
                    texts, raw_docs = [], []
                    for source_row in batch_rows:
                        monitor.wait_io(); monitor.check()
                        actual_span = (train_spans[family][source_row["source_ordinal"]]
                                       if split == "train" else source_row)
                        source_probe_key = (family, split)
                        verify_roundtrip = _take_probe(source_roundtrip_probes, source_probe_key)
                        text, raw = _load_raw_text(
                            frozen, source[family] if split == "train" else val_source[family],
                            actual_span, limiter, verify_roundtrip)
                        if split == "train" and hashlib.sha256(raw).hexdigest() != source_row["sha256"]:
                            raise ValueError("selected training document changed between planning and compilation")
                        texts.append(text)
                        raw_docs.append(raw)
                    encodings_by_arm = {
                        short: tok.encode_batch(texts, add_special_tokens=False)
                        for short, tok in tokenizers.items()}
                    for index, source_row in enumerate(batch_rows):
                        raw = raw_docs[index]
                        for short, tok in tokenizers.items():
                            ids = list(encodings_by_arm[short][index].ids)
                            ids.append(eos[short])
                            if (short == "08k" and split == "train"
                                    and len(ids) != int(source_row["fresh8k_tokens"])):
                                raise ValueError("batched 08K token count differs from persisted selection row")
                            if not _ids_fit_vocab(ids, vocab_sizes[short]):
                                raise ValueError("re-tokenized id is outside tokenizer vocabulary")
                            decode_probe_key = (short, family, split)
                            if (_take_probe(fresh_decode_probes, decode_probe_key)
                                    and tok.decode(ids[:-1], skip_special_tokens=False).encode("utf-8") != raw):
                                raise ValueError("fresh tokenizer failed lossless UTF-8 decode on compile probe")
                            span_key = (short, family, split, "spans")
                            start = metrics[short]["token_counts"].get(f"{family}:{split}", 0)
                            payload = np.asarray(ids, dtype="<u2").tobytes()
                            limiter.account(len(payload))
                            streams[(short, family, split, "bin")].write(payload)
                            _write_json_line(streams[span_key], {
                                "start": start, "end": start + len(ids), "sha256": source_row["sha256"],
                                "all_tokens": len(ids), "assistant_target_tokens": 0,
                                "utf8_bytes": len(raw),
                                "source_ordinal": (source_row["source_ordinal"] if split == "train" else None),
                            }, limiter)
                            metrics[short]["token_counts"][f"{family}:{split}"] = start + len(ids)
                            metrics[short]["docs"][f"{family}:{split}"] = metrics[short]["docs"].get(f"{family}:{split}", 0) + 1
                            if split == "train":
                                expected_ordinal = local_ordinals[family][source_row["source_ordinal"]]
                                if metrics[short]["docs"][f"{family}:train"] - 1 != expected_ordinal:
                                    raise AssertionError("per-family compiled document order diverged")
                        compiled_docs += 1

        compile_loop_elapsed = time.perf_counter() - compile_started
        for stream in streams.values():
            stream.flush()
        if not args.benchmark_docs:
            for short, stage in stage_roots.items():
                order_path = stage / "training_order.jsonl"
                with order_path.open("x", encoding="utf-8", newline="\n") as stream:
                    for item in order_rows:
                        local = local_ordinals[item["family"]][selected[item["family"]][item["ordinal"]]["source_ordinal"]]
                        _write_json_line(stream, {**item, "ordinal": local}, limiter)
                    stream.flush(); os.fsync(stream.fileno())
                metrics[short]["train_sample_count"] = sum(
                    max(0, (n - 1 + args.seq_len - 1) // args.seq_len)
                    for family in FAMILIES
                    for n in _doc_token_lengths(stage, family, limiter))
    finally:
        for stream in streams.values():
            try:
                stream.flush(); stream.close()
            except OSError:
                pass

    if args.benchmark_docs:
        elapsed = compile_loop_elapsed
        return {"benchmark_docs": compiled_docs,
                "planned_train_documents": planned_train_documents,
                "planned_val_documents": planned_val_documents,
                "planned_total_compile_documents": planned_train_documents + planned_val_documents,
                "elapsed_seconds": elapsed,
                "docs_per_second": compiled_docs / elapsed,
                "token_counts_by_arm": {short: metrics[short]["token_counts"]
                                         for short in stage_roots},
                "selection_plan_path": str(plan_path),
                "selection_plan_sha256": sha256_file(plan_path, limiter)}

    locked_count = sum(len(h) for h in locked_only.values())
    policy_count = len(source_policy_data.get("train", {}).get("general", []))
    result = {"schema": "t64-tokenizer-cmp-corpora-v1", "source_split": "train",
              "mix_by_fresh8k_tokens": MIX, "target_fresh8k_tokens": args.total_tokens,
              "actual_fresh8k_tokens_by_family": selected_tokens,
              "actual_fresh8k_tokens": sum(selected_tokens.values()),
              "training_utf8_bytes": sum(x["utf8_bytes"] for f in FAMILIES for x in selected[f]),
              "selected_documents_by_family": {f: len(selected[f]) for f in FAMILIES},
              "training_order_rows": len(order_rows), "training_order_sha256_by_arm": {},
              "selection_plan_path": str(plan_path),
              "selection_plan_sha256": sha256_file(plan_path, limiter),
              "source_general_root": str(args.general_root), "source_knowledge_root": str(args.knowledge_root),
              "frozen_tokenizer_sha256": FROZEN_SHA256, "arms": {}}
    for short, stage in stage_roots.items():
        monitor.check()
        vocab_size = int(short[:2]) * 1024
        tok_path = output_root / f"tok{short}" / "tokenizer.json"
        general_manifest = _make_root_manifest(
            stage, ["general"], tok_path, manifests, "general", limiter,
            extra={"locked_eval_docs_excluded": locked_count,
                   "policy_docs_excluded": policy_count,
                   "training_byte_budget_utf8": result["training_utf8_bytes"]})
        knowledge_manifest = _make_root_manifest(
            stage / "knowledge", ["simplewiki", "facts"], tok_path, manifests, "knowledge", limiter,
            extra={"training_byte_budget_utf8": result["training_utf8_bytes"]})
        main_manifest_sha = sha256_file(stage / "build_manifest.json", limiter)
        tokenizer_sha = sha256_file(tok_path, limiter)
        derived = _write_derived_lock_files(stage, source_audit, source_audit_sha,
                                            source_policy, source_policy_sha,
                                            main_manifest_sha, tokenizer_sha)
        steps = math.ceil(metrics[short]["train_sample_count"] / (args.batch_size * args.grad_accum))
        family_tokens = {f: metrics[short]["token_counts"][f"{f}:train"] for f in FAMILIES}
        token_total = sum(family_tokens.values())
        head_macs = 512 * vocab_size
        model_macs = 28_704_768 + head_macs  # L255 dense/attention path; Engram lookups excluded.
        arm_info = {"vocab_size": vocab_size, "tokenizer_path": str(tok_path),
                    "tokenizer_sha256": tokenizer_sha,
                    "corpus_root": str(output_root / f"corpora_{short}"),
                    "extra_corpus_root": str(output_root / f"corpora_{short}" / "knowledge"),
                    "build_manifest_sha256": main_manifest_sha,
                    "knowledge_manifest_sha256": sha256_file(stage / "knowledge" / "build_manifest.json", limiter),
                    "training_order_sha256": sha256_file(stage / "training_order.jsonl", limiter),
                    "training_byte_budget_utf8": result["training_utf8_bytes"],
                    "train_tokens_by_family_including_eos": family_tokens,
                    "train_tokens_total_including_eos": token_total,
                    "training_samples_seq256": metrics[short]["train_sample_count"],
                    "steps_131072_positions": steps,
                    "warmup_steps_fraction_matched": max(1, round(steps * (1000 / 21360))),
                    "qat_start_frac": 0.85, "wsd_cooldown_frac": 0.10,
                    "positions_per_step": args.batch_size * args.seq_len * args.grad_accum,
                    "train_positions": steps * args.batch_size * args.seq_len * args.grad_accum,
                    "analytic_compute": {"model": "L255 dense/attention MAC estimate; Engram lookup excluded",
                                         "head_macs_per_token": head_macs,
                                         "total_macs_per_token": model_macs,
                                         "head_flops_share": head_macs / model_macs,
                                         "head_flops_per_step": 2 * head_macs * args.batch_size * args.seq_len * args.grad_accum,
                                         "total_flops_per_step": 2 * model_macs * args.batch_size * args.seq_len * args.grad_accum},
                    "locked_eval_recipe_path": str(output_root / f"corpora_{short}" / "locked_eval_recipe.json"),
                    "policy_exclusion_path": str(output_root / f"corpora_{short}" / "policy_exclusions.json"),
                    "policy_exclusion_sha256": derived["policy_exclusion_sha256"]}
        result["training_order_sha256_by_arm"][short] = arm_info["training_order_sha256"]
        result["arms"][short] = arm_info
        final = output_root / f"corpora_{short}"
        os.replace(stage, final)
    _write_json_atomic(output_root / "corpora_manifest.json", result)
    return result


def _doc_token_lengths(root: Path, family: str, limiter: RateLimiter):
    froot = root if family == "general" else root / "knowledge"
    spans = froot / f"train_{family}.doc_spans.jsonl"
    if limiter.enabled and spans.drive.upper() == "T:":
        limiter.account(spans.stat().st_size)
    with spans.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                yield int(row["end"]) - int(row["start"])


def _write_json_atomic(path: Path, value: dict[str, Any]):
    tmp = path.with_name(path.name + ".tmp")
    if path.exists() or tmp.exists():
        raise FileExistsError(path)
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    sub = ap.add_subparsers(dest="action", required=True)
    sm = sub.add_parser("sample")
    sm.add_argument("--general-root", required=True)
    sm.add_argument("--knowledge-root", required=True)
    sm.add_argument("--frozen-tokenizer", required=True)
    sm.add_argument("--locked-audit", required=True)
    sm.add_argument("--locked-audit-sha256", required=True)
    sm.add_argument("--policy-exclusions", required=True)
    sm.add_argument("--policy-sha256", required=True)
    sm.add_argument("--out", required=True)
    sm.add_argument("--total-bytes", type=int, default=500_000_000)
    sm.add_argument("--seed", type=int, default=1996)
    tr = sub.add_parser("train")
    tr.add_argument("--sample", required=True)
    tr.add_argument("--sample-sha256", required=True)
    tr.add_argument("--vocab-size", type=int, choices=VOCABS, required=True)
    tr.add_argument("--out-dir", required=True)
    cp = sub.add_parser("compile")
    cp.add_argument("--general-root", required=True)
    cp.add_argument("--knowledge-root", required=True)
    cp.add_argument("--frozen-tokenizer", required=True)
    cp.add_argument("--locked-audit", required=True)
    cp.add_argument("--locked-audit-sha256", required=True)
    cp.add_argument("--policy-exclusions", required=True)
    cp.add_argument("--policy-sha256", required=True)
    cp.add_argument("--total-tokens", type=int, default=650_000_000)
    cp.add_argument("--seed", type=int, default=1996)
    cp.add_argument("--seq-len", type=int, default=256)
    cp.add_argument("--batch-size", type=int, default=64)
    cp.add_argument("--grad-accum", type=int, default=8)
    cp.add_argument("--encode-batch-size", type=int, default=64)
    cp.add_argument("--selection-only", action="store_true",
                    help="persist the deterministic selection/order plan without compiling shards")
    cp.add_argument("--benchmark-docs", type=int, default=0,
                    help="compile this many persisted training rows through the production loop")
    cp.add_argument("--benchmark-output-root", type=Path,
                    help="scratch root for benchmark shards; must not contain corpus roots")
    ev = sub.add_parser("eval-samples")
    ev.add_argument("--general-root", required=True)
    ev.add_argument("--knowledge-root", required=True)
    ev.add_argument("--frozen-tokenizer", required=True)
    ev.add_argument("--locked-audit", required=True)
    ev.add_argument("--locked-audit-sha256", required=True)
    ev.add_argument("--policy-exclusions", required=True)
    ev.add_argument("--policy-sha256", required=True)
    ev.add_argument("--repo-root", required=True)
    ev.add_argument("--g1-root", required=True)
    ev.add_argument("--g1-val-view", required=True)
    ev.add_argument("--g1-doc-count", type=int, default=2000)
    ev.add_argument("--reuse-g1-manifest")
    ev.add_argument("--val-seqs", type=int, default=1024)
    ev.add_argument("--seq-len", type=int, default=256)
    return ap.parse_args()


def main():
    args = parse_args()
    if not 1 <= args.threads <= 8:
        raise SystemExit("--threads must be between 1 and 8")
    if args.action == "compile" and (args.total_tokens < 1 or args.seq_len < 8 or args.batch_size < 1
                                      or args.grad_accum < 1 or args.encode_batch_size < 1
                                      or args.benchmark_docs < 0):
        raise SystemExit("invalid tokenizer comparison training geometry")
    if args.action == "eval-samples" and (args.val_seqs < 1 or args.seq_len < 8 or args.g1_doc_count < 1):
        raise SystemExit("invalid tokenizer comparison evaluation sample size")
    if os.name == "nt":
        if args.output_root.resolve() != OUTPUT_ROOT.resolve():
            raise SystemExit("WRX80 outputs must stay in the authorized tokenizer comparison root")
        args.output_root.mkdir(parents=True, exist_ok=True)
        written = ([Path(args.out)] if args.action == "sample" else
                   [Path(args.out_dir)] if args.action == "train" else
                   ([args.output_root / f"corpora_{short}" for short in ("08k", "12k", "16k")] +
                    [args.output_root / "corpora_manifest.json"] if args.action == "compile" else
                    [args.output_root / "val_rescore_windows.jsonl", args.output_root / "g1_val_documents.jsonl",
                     args.output_root / "eval_samples_manifest.json"]))
        if any(not path.resolve().is_relative_to(OUTPUT_ROOT.resolve()) for path in written):
            raise SystemExit("all WRX80 output paths must stay under the authorized tokenizer comparison root")
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    _set_windows_priority()
    monitor = ResourceMonitor(args.output_root, args.threads)
    limiter = RateLimiter(monitor)
    try:
        if args.action == "sample":
            result = build_sample(args, monitor, limiter)
        elif args.action == "train":
            result = train_tokenizer(
                Path(args.sample), Path(args.out_dir), args.vocab_size,
                args.sample_sha256, monitor, limiter,
            )
        elif args.action == "compile":
            result = compile_matched_corpora(args, monitor, limiter)
        else:
            result = _write_eval_samples(args, monitor, limiter)
            _write_json_atomic(Path(args.output_root) / "eval_samples_manifest.json", result)
        print(json.dumps(result, indent=2), flush=True)
        monitor.check()
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
