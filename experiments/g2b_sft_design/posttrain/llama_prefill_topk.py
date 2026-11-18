#!/usr/bin/env python3
"""Fast prefill-only top-k logprobs scorer using libllama (llama.dll / libllama.dylib) + torch.

Uses llama_decode with logits[i]=1 for all tokens in a document/batch, then computes
logsumexp + topk(k) in torch (GPU/MPS/CPU) without materializing a second [N, V] tensor.
"""

import argparse
import atexit
import ctypes
import hashlib
import json
import os
import queue
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from contextlib import nullcontext
from itertools import chain
from pathlib import Path

import numpy as np


class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("defrag_thold", ctypes.c_float),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


def load_lib(lib_path: str):
    if os.name == "nt":
        os.add_dll_directory(str(Path(lib_path).parent))
        for p in os.environ.get("PATH", "").split(";"):
            if p and Path(p).is_dir():
                os.add_dll_directory(p)
        cuda_bin = Path(r"D:\w680\cuda13.5\bin\x64")
        if cuda_bin.is_dir():
            os.add_dll_directory(str(cuda_bin))
    lib = ctypes.CDLL(lib_path)

    lib.llama_backend_init.argtypes = []
    lib.llama_backend_init.restype = None

    lib.llama_model_default_params.argtypes = []
    lib.llama_model_default_params.restype = LlamaModelParams

    lib.llama_context_default_params.argtypes = []
    lib.llama_context_default_params.restype = LlamaContextParams

    lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]
    lib.llama_model_load_from_file.restype = ctypes.c_void_p

    lib.llama_init_from_model.argtypes = [ctypes.c_void_p, LlamaContextParams]
    lib.llama_init_from_model.restype = ctypes.c_void_p

    lib.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
    lib.llama_model_get_vocab.restype = ctypes.c_void_p

    lib.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
    lib.llama_vocab_n_tokens.restype = ctypes.c_int32

    lib.llama_vocab_bos.argtypes = [ctypes.c_void_p]
    lib.llama_vocab_bos.restype = ctypes.c_int32

    lib.llama_tokenize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_bool,
        ctypes.c_bool,
    ]
    lib.llama_tokenize.restype = ctypes.c_int32

    lib.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.llama_batch_init.restype = LlamaBatch

    lib.llama_batch_free.argtypes = [LlamaBatch]
    lib.llama_batch_free.restype = None

    lib.llama_decode.argtypes = [ctypes.c_void_p, LlamaBatch]
    lib.llama_decode.restype = ctypes.c_int32

    lib.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)

    lib.llama_get_memory.argtypes = [ctypes.c_void_p]
    lib.llama_get_memory.restype = ctypes.c_void_p

    lib.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.llama_memory_clear.restype = None

    lib.llama_free.argtypes = [ctypes.c_void_p]
    lib.llama_free.restype = None
    lib.llama_model_free.argtypes = [ctypes.c_void_p]
    lib.llama_model_free.restype = None
    return lib


def tokenize(lib, vocab, text: str, max_len: int, bos_id: int, truncate=True, *, parse_special=False):
    b = text.encode("utf-8", errors="replace")
    buf = (ctypes.c_int32 * (max_len + 16))()
    n = lib.llama_tokenize(vocab, b, len(b), buf, max_len + 16, False, parse_special)
    if n < 0:
        need = -n
        buf2 = (ctypes.c_int32 * (need + 16))()
        n = lib.llama_tokenize(vocab, b, len(b), buf2, len(buf2), False, parse_special)
        arr = [buf2[i] for i in range(n)]
    else:
        arr = [buf[i] for i in range(n)]
    if truncate:
        arr = arr[: max_len - (1 if bos_id >= 0 else 0)]
    if bos_id >= 0:
        arr = [bos_id] + arr
    return arr


def split_doc_ids(doc_id: str, ids: list[int], max_len: int, bos_id: int):
    """Split content tokens into independent bounded-context scoring sequences."""
    if len(ids) <= max_len:
        yield doc_id, ids
        return
    prefix = ids[:1] if bos_id >= 0 else []
    content = ids[len(prefix) :]
    chunk_len = max_len - len(prefix)
    for part, start in enumerate(range(0, len(content), chunk_len)):
        yield f"{doc_id}#part{part:04d}", [
            *prefix,
            *content[start : start + chunk_len],
        ]


def iter_docs(
    docs: Path,
    lib,
    vocab,
    max_len: int,
    bos_id: int,
    limit: int,
    shard_index: int = 0,
    shard_count: int = 1,
    split_long_docs: bool = False,
    *,
    require_untruncated: bool = False,
    rendered_chat: bool = False,
):
    if rendered_chat and not require_untruncated:
        raise ValueError("rendered-chat scoring is only supported by bounded untruncated capture")
    source = (
        nullcontext(sys.stdin)
        if str(docs) == "-"
        else docs.open(encoding="utf-8", errors="replace")
    )
    with source as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            if i % shard_count != shard_index:
                continue
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            doc_id = r.get("id", str(i))
            ids = tokenize(
                lib, vocab, r["text"], max_len, -1 if rendered_chat else bos_id,
                truncate=not (split_long_docs or require_untruncated), parse_special=rendered_chat,
            )
            if require_untruncated and not 2 <= len(ids) <= max_len:
                raise ValueError("full-head capture document does not fit --max-len without truncation")
            if split_long_docs:
                for part in split_doc_ids(doc_id, ids, max_len, bos_id):
                    if len(part[1]) >= 2:
                        yield part
            elif len(ids) >= 2:
                yield doc_id, ids


def iter_batches(docs, docs_per_decode: int, n_batch: int):
    group = []
    tokens = 0
    for doc_id, ids in docs:
        n_in = len(ids) - 1
        if n_in > n_batch:
            raise ValueError(
                f"document {doc_id} has {n_in} tokens, exceeds --n-batch {n_batch}"
            )
        if group and (len(group) >= docs_per_decode or tokens + n_in > n_batch):
            yield group
            group = []
            tokens = 0
        group.append((doc_id, ids))
        tokens += n_in
    if group:
        yield group


def iter_decode_positions(group, start: int, chunk_tokens: int, interleave: bool):
    end = start + chunk_tokens
    if interleave:
        for pos in range(start, end):
            for seq_id, (_, ids) in enumerate(group):
                if pos < len(ids) - 1:
                    yield seq_id, pos
        return
    for seq_id, (_, ids) in enumerate(group):
        for pos in range(start, min(end, len(ids) - 1)):
            yield seq_id, pos


def logits_row_layout(row_addresses: list[int], n_vocab: int) -> tuple[int, list[int]]:
    """Map batch-token indices to rows in llama.cpp's logits output buffer."""
    if not row_addresses or n_vocab < 1:
        raise ValueError("logits row mapping requires outputs and a positive vocabulary")
    row_bytes = n_vocab * ctypes.sizeof(ctypes.c_float)
    base = min(row_addresses)
    offsets = [address - base for address in row_addresses]
    if any(offset % row_bytes for offset in offsets):
        raise RuntimeError("llama.cpp logits rows are not contiguous float32 rows")
    slots = [offset // row_bytes for offset in offsets]
    if sorted(slots) != list(range(len(row_addresses))):
        raise RuntimeError("llama.cpp logits output mapping is not a row permutation")
    return base, slots


def apply_affinity(compute_mask: int, io_mask: int) -> None:
    if os.name != "nt":
        if io_mask:
            raise ValueError("--io-affinity is supported only on Windows")
        return
    if not compute_mask and not io_mask:
        return
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    process_mask = compute_mask | io_mask
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.SetProcessAffinityMask.restype = wintypes.BOOL
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
    if process_mask and not kernel.SetProcessAffinityMask(
        kernel.GetCurrentProcess(), ctypes.c_size_t(process_mask)
    ):
        raise ctypes.WinError()
    if (
        io_mask
        and compute_mask
        and not kernel.SetThreadAffinityMask(
            kernel.GetCurrentThread(), ctypes.c_size_t(compute_mask)
        )
    ):
        raise ctypes.WinError()


def pin_worker_thread(
    io_mask: int, worker_ids: set[int], worker_lock: threading.Lock
) -> None:
    if os.name != "nt" or not io_mask:
        return
    kernel = ctypes.windll.kernel32
    if not kernel.SetThreadAffinityMask(
        kernel.GetCurrentThread(), ctypes.c_size_t(io_mask)
    ):
        raise ctypes.WinError()
    with worker_lock:
        worker_ids.add(kernel.GetCurrentThreadId())


def pin_compute_threads(
    compute_mask: int, worker_ids: set[int], worker_lock: threading.Lock
) -> tuple[int, list[int]]:
    if os.name != "nt" or not compute_mask:
        return 0, []
    from ctypes import wintypes

    class ThreadEntry32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    kernel = ctypes.windll.kernel32
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry32)]
    kernel.Thread32First.restype = wintypes.BOOL
    kernel.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry32)]
    kernel.Thread32Next.restype = wintypes.BOOL
    kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenThread.restype = wintypes.HANDLE
    kernel.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    snapshot = kernel.CreateToolhelp32Snapshot(0x00000004, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError()
    with worker_lock:
        excluded = set(worker_ids)
    count = 0
    failures: list[int] = []
    entry = ThreadEntry32()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        more = kernel.Thread32First(snapshot, ctypes.byref(entry))
        while more:
            tid = int(entry.th32ThreadID)
            if (
                entry.th32OwnerProcessID == kernel.GetCurrentProcessId()
                and tid not in excluded
            ):
                handle = kernel.OpenThread(0x0020 | 0x0040, False, tid)
                if not handle:
                    failures.append(tid)
                else:
                    try:
                        if kernel.SetThreadAffinityMask(
                            handle, ctypes.c_size_t(compute_mask)
                        ):
                            count += 1
                        else:
                            failures.append(tid)
                    finally:
                        kernel.CloseHandle(handle)
            more = kernel.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    return count, failures


def put_until_stopped(target: queue.Queue, item, stopped: threading.Event) -> bool:
    while not stopped.is_set():
        try:
            target.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def write_results(fout, records, output_format: str, logprob_f32: bool = False) -> None:
    for doc_id, ids, top_ids, top_lp in records:
        n_in = len(ids) - 1
        if output_format == "bin":
            id_b = str(doc_id).encode("utf-8")
            fout.write(struct.pack("<II", len(id_b), n_in))
            fout.write(id_b)
            fout.write(np.asarray(ids[1:], dtype=np.int32).tobytes())
            fout.write(top_ids.tobytes())
            fout.write(top_lp.tobytes())
        else:
            fout.write(
                json.dumps(
                    {
                        "id": doc_id,
                        "n": n_in,
                        "ids": ids[1:],
                        "top_ids": top_ids.tolist(),
                        "top_lp": [
                            [round(float(v), 7 if logprob_f32 else 4) for v in row]
                            for row in top_lp
                        ],
                    }
                )
                + "\n"
            )


def start_gpu_sampler(gpu_index: int):
    try:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return None, None
    stats = {
        "memory_used_mib": 0,
        "memory_total_mib": 0,
        "gpu_utilization_max_pct": 0,
        "gpu_utilization_sum_pct": 0,
        "gpu_utilization_samples": 0,
    }

    def sample() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                used, total, utilization = (
                    int(value.strip()) for value in line.split(",")
                )
            except ValueError:
                continue
            stats["memory_used_mib"] = max(stats["memory_used_mib"], used)
            stats["memory_total_mib"] = max(stats["memory_total_mib"], total)
            stats["gpu_utilization_max_pct"] = max(
                stats["gpu_utilization_max_pct"], utilization
            )
            stats["gpu_utilization_sum_pct"] += utilization
            stats["gpu_utilization_samples"] += 1

    thread = threading.Thread(target=sample, name="gpu-metrics", daemon=True)
    thread.start()
    return proc, (thread, stats)


def stop_gpu_sampler(proc) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=5)


class FullHeadCapture:
    """Bounded single-document tap of native rows before top-k or async copy."""

    def __init__(self, positions, source_sha, vocab, k):
        self.positions = frozenset(positions)
        if (not 1 <= len(positions) <= 16 or len(self.positions) != len(positions)
                or min(positions) < 0 or not 1 <= k <= vocab <= 1_000_000):
            raise ValueError("invalid full-head audit plan")
        self.vocab, self.k, self.source_sha = vocab, k, source_sha
        self.source, self.rows = None, {}

    def bind(self, group):
        if self.source is not None or len(group) != 1:
            raise ValueError("full-head audit requires exactly one source document")
        doc, ids = group[0]
        if max(self.positions) >= len(ids) - 1 or any(not 0 <= i < self.vocab for i in ids):
            raise ValueError("capture position without next token or token outside head")
        self.ids, self.doc = ids, doc
        self.source = struct.pack(f"<{len(ids)}i", *ids)
        if hashlib.sha256(self.source).hexdigest() != self.source_sha:
            raise ValueError("scored token IDs differ from independent source pin")

    def tap(self, arr, output_rows, batch_positions):
        for batch_i, pos in enumerate(batch_positions):
            if pos in self.positions:
                if pos in self.rows:
                    raise ValueError("duplicate captured position")
                row = arr[output_rows[batch_i]]
                if row.shape != (self.vocab,) or not np.isfinite(row).all():
                    raise ValueError("invalid native full-head row")
                self.rows[pos] = row.astype("<f4", copy=False).tobytes()

    def seal(self, out):
        if self.source is None or self.rows.keys() != self.positions:
            raise ValueError("not all planned full-head rows were captured")
        positions = sorted(self.rows)
        logits = b"".join(self.rows[pos] for pos in positions)
        rows = [dict(row_index=i, prefix_start=0, prefix_end=pos + 1,
                     next_label_offset=pos + 1, next_label=self.ids[pos + 1],
                     prefix_sha256=hashlib.sha256(self.source[:4 * (pos + 1)]).hexdigest())
                for i, pos in enumerate(positions)]
        manifest = dict(
            schema="kd_fullhead_rank_audit/v1", dtype="float32_le", token_dtype="int32_le",
            tie_policy="logit_desc_then_id_asc",
            filter=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, masked_ids=[], logit_bias=[]),
            rows=len(rows), head_width=self.vocab, k=self.k, rows_binding=rows,
            logits_sha256=hashlib.sha256(logits).hexdigest(), source_sha256=self.source_sha,
            document_id=self.doc,
            scope="native scorer capture; not independent checkpoint/template or cross-tokenizer proof",
        )
        out.mkdir(mode=0o700)
        for filename, payload in (("source.i32le", self.source), ("native.f32le", logits),
                                  ("manifest.json", (json.dumps(manifest, sort_keys=True)+"\n").encode())):
            with os.fdopen(os.open(out / filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(payload)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True, help="Path to llama.dll or libllama.dylib")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--docs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--n-batch", type=int, default=2048)
    ap.add_argument("--n-ubatch", type=int, default=0, help="0 uses --n-batch")
    ap.add_argument(
        "--output-chunk-tokens",
        type=int,
        default=0,
        help="decode at most this many logits per sequence per call; 0 uses --n-batch",
    )
    ap.add_argument(
        "--topk-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="device for logsumexp/top-k after llama.cpp decode",
    )
    ap.add_argument("--docs-per-decode", type=int, default=1)
    ap.add_argument(
        "--interleave-sequences",
        action="store_true",
        help="interleave positions across sequences in each llama_decode batch",
    )
    ap.add_argument(
        "--topk-chunk-tokens",
        type=int,
        default=0,
        help="limit logits copied to torch at once; 0 uses the full decode batch",
    )
    ap.add_argument(
        "--kv-unified",
        action="store_true",
        help="unify KV allocation across concurrent sequences",
    )
    ap.add_argument(
        "--swa-full",
        action="store_true",
        help="use full-size sliding-window attention cache",
    )
    ap.add_argument(
        "--async-topk",
        action="store_true",
        help="run top-k and writing on a worker thread, overlapping the next decode",
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--prefetch-batches",
        type=int,
        default=0,
        help="bounded CPU producer/writer queue; 0 disables",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--format", choices=("bin", "jsonl"), default="bin")
    ap.add_argument(
        "--split-long-docs",
        action="store_true",
        help="score every token by splitting long documents into bounded-context sequences",
    )
    ap.add_argument(
        "--logprob-f32",
        action="store_true",
        help="write float32 logprobs instead of the default float16 (for precision checks)",
    )
    ap.add_argument(
        "--affinity",
        default="0xFFFF",
        help="Windows CPU affinity mask (hex, 0 to skip)",
    )
    ap.add_argument(
        "--io-affinity",
        default="0",
        help="Windows mask for prefetch/writer threads (hex, 0 to skip)",
    )
    ap.add_argument(
        "--gpu-index",
        type=int,
        default=0,
        help="logical CUDA device index visible to this process",
    )
    ap.add_argument(
        "--metrics-gpu-index",
        type=int,
        default=-1,
        help="physical nvidia-smi index; defaults to --gpu-index",
    )
    ap.add_argument(
        "--cuda-visible-physical",
        type=int,
        default=-1,
        help="set CUDA_VISIBLE_DEVICES to this PCI_BUS_ID index and use logical GPU 0",
    )
    ap.add_argument(
        "--gpu-metrics",
        action="store_true",
        help="sample dedicated VRAM and utilization during scoring",
    )
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--fullhead-out", type=Path, help="optional private, bounded native-logit audit directory")
    ap.add_argument("--fullhead-pos", type=int, nargs="+", help="zero-based decoder input positions")
    ap.add_argument("--fullhead-source-sha", help="independent exact int32le token-stream SHA-256")
    ap.add_argument("--fullhead-rendered-chat", action="store_true",
                    help="capture only: parse specials in fully rendered chat; do not insert BOS")
    a = ap.parse_args()
    capture = None
    if a.fullhead_rendered_chat and a.fullhead_out is None:
        ap.error("--fullhead-rendered-chat requires bounded full-head capture")
    if any(x is not None for x in (a.fullhead_out, a.fullhead_pos, a.fullhead_source_sha)):
        if (a.fullhead_out is None or not a.fullhead_pos or a.fullhead_source_sha is None
                or len(a.fullhead_source_sha) != 64
                or any(c not in "0123456789abcdef" for c in a.fullhead_source_sha)
                or str(a.docs) == "-" or str(a.out) == "-" or a.out.exists() or a.limit or a.shard_count != 1 or a.split_long_docs
                or a.docs_per_decode != 1 or a.prefetch_batches or a.fullhead_out.exists()):
            ap.error("full-head capture needs a fresh directory, positions, source SHA and one unsharded document")
    def trace(message: str) -> None:
        if os.environ.get("T64_SCORE_TRACE") == "1":
            print(f"score-trace: {message}", file=sys.stderr, flush=True)

    trace("args parsed")

    if a.max_len < 2 or a.n_batch < a.max_len - 1 or a.n_batch <= 0:
        ap.error("--n-batch must fit one truncated document")
    if a.n_ubatch < 0 or (a.n_ubatch and a.n_ubatch > a.n_batch):
        ap.error("--n-ubatch must be 0 or between 1 and --n-batch")
    if a.docs_per_decode < 1 or a.prefetch_batches < 0:
        ap.error(
            "--docs-per-decode must be positive and --prefetch-batches nonnegative"
        )
    output_chunk_tokens = a.output_chunk_tokens or max(
        1, a.n_batch // a.docs_per_decode
    )
    if (
        a.output_chunk_tokens < 0
        or output_chunk_tokens * a.docs_per_decode > a.n_batch
    ):
        ap.error("--output-chunk-tokens times --docs-per-decode must fit --n-batch")
    if a.topk_chunk_tokens < 0:
        ap.error("--topk-chunk-tokens must be nonnegative")
    if a.shard_count < 1 or not 0 <= a.shard_index < a.shard_count:
        ap.error("--shard-index must be in [0, --shard-count)")
    if a.gpu_index < 0 or a.metrics_gpu_index < -1 or a.cuda_visible_physical < -1:
        ap.error(
            "GPU indices must be nonnegative (or -1 for automatic metrics/visibility)"
        )
    if a.cuda_visible_physical >= 0:
        if a.gpu_index != 0:
            ap.error("--gpu-index must be 0 when --cuda-visible-physical is set")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.cuda_visible_physical)
    metrics_default = (
        a.cuda_visible_physical if a.cuda_visible_physical >= 0 else a.gpu_index
    )
    metrics_gpu_index = (
        a.metrics_gpu_index if a.metrics_gpu_index >= 0 else metrics_default
    )
    try:
        compute_mask = int(a.affinity, 16) if a.affinity and a.affinity != "0" else 0
        io_mask = (
            int(a.io_affinity, 16) if a.io_affinity and a.io_affinity != "0" else 0
        )
    except ValueError as exc:
        ap.error(f"invalid affinity mask: {exc}")
    if compute_mask & io_mask:
        ap.error("--affinity and --io-affinity masks must not overlap")
    if io_mask and not a.prefetch_batches:
        ap.error("--io-affinity requires --prefetch-batches")
    if io_mask and not compute_mask:
        ap.error("--io-affinity requires a P-core --affinity mask")
    if a.threads < 1 or a.topk < 1:
        ap.error("--threads and --topk must be positive")
    out_to_stdout = str(a.out) == "-"
    if out_to_stdout and a.format != "jsonl":
        ap.error("--out - requires --format jsonl")
    n_ubatch = a.n_ubatch or a.n_batch
    apply_affinity(compute_mask, io_mask)

    import torch  # ABI and vocabulary preflight import this module without torch.

    trace("loading library")
    lib = load_lib(a.lib)
    trace("library loaded; initializing backend")
    lib.llama_backend_init()
    trace("backend initialized; loading model")

    mparams = lib.llama_model_default_params()
    mparams.n_gpu_layers = -1
    mparams.main_gpu = a.gpu_index
    model = lib.llama_model_load_from_file(a.model.encode("utf-8"), mparams)
    if not model:
        raise RuntimeError(f"Failed to load model {a.model}")
    trace("model loaded")

    vocab = lib.llama_model_get_vocab(model)
    n_vocab = lib.llama_vocab_n_tokens(vocab)
    bos_id = lib.llama_vocab_bos(vocab)
    if a.fullhead_out is not None:
        capture = FullHeadCapture(a.fullhead_pos, a.fullhead_source_sha, n_vocab, a.topk)

    cparams = lib.llama_context_default_params()
    cparams.n_ctx = a.max_len * a.docs_per_decode
    cparams.n_batch = a.n_batch
    cparams.n_ubatch = n_ubatch
    cparams.n_seq_max = a.docs_per_decode
    cparams.n_outputs_max = min(
        a.n_batch, output_chunk_tokens * a.docs_per_decode
    )
    cparams.n_outputs_max_per_seq = output_chunk_tokens
    cparams.n_threads = a.threads
    cparams.n_threads_batch = a.threads
    cparams.swa_full = a.swa_full
    cparams.kv_unified = a.kv_unified

    ctx = lib.llama_init_from_model(model, cparams)
    if not ctx:
        raise RuntimeError("Failed to create llama_context")
    trace("context initialized")

    if a.topk_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA top-k requested but CUDA is unavailable")
    if a.topk_device != "cpu" and torch.cuda.is_available():
        if a.gpu_index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA GPU index {a.gpu_index} is unavailable")
        torch.cuda.set_device(a.gpu_index)
        dev = "cuda"
    else:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"

    batch = lib.llama_batch_init(a.n_batch, 0, a.docs_per_decode)
    mem = lib.llama_get_memory(ctx)

    if not out_to_stdout:
        a.out.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_docs = 0
    compute_threads_pinned = 0
    compute_thread_failures: list[int] = []
    gpu_sampler, gpu_sample = (
        start_gpu_sampler(metrics_gpu_index) if a.gpu_metrics else (None, None)
    )
    if gpu_sampler is not None:
        atexit.register(stop_gpu_sampler, gpu_sampler)
    t0 = time.monotonic()

    mode = "wb" if a.format == "bin" else "w"
    enc_kw = {} if a.format == "bin" else {"encoding": "utf-8"}
    queue_end = object()
    stopped = threading.Event()
    worker_ids: set[int] = set()
    worker_lock = threading.Lock()
    producer_queue = (
        queue.Queue(maxsize=a.prefetch_batches) if a.prefetch_batches else None
    )
    writer_queue = (
        queue.Queue(maxsize=a.prefetch_batches) if a.prefetch_batches else None
    )
    producer_errors = []
    writer_errors = []
    producer_ready = threading.Event()
    writer_ready = threading.Event()
    producer_thread = None
    writer_thread = None

    output = nullcontext(sys.stdout) if out_to_stdout else a.out.open(mode, **enc_kw)
    with output as fout, torch.inference_mode():
        if producer_queue is not None:

            def produce() -> None:
                try:
                    pin_worker_thread(io_mask, worker_ids, worker_lock)
                    trace("prefetch producer started")
                    producer_ready.set()
                    docs = iter_docs(
                        a.docs,
                        lib,
                        vocab,
                        a.max_len,
                        bos_id,
                        a.limit,
                        a.shard_index,
                        a.shard_count,
                        a.split_long_docs,
                    )
                    for group in iter_batches(docs, a.docs_per_decode, a.n_batch):
                        if not put_until_stopped(producer_queue, group, stopped):
                            return
                except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                    producer_errors.append(exc)
                    put_until_stopped(producer_queue, exc, stopped)
                finally:
                    producer_ready.set()
                    put_until_stopped(producer_queue, queue_end, stopped)

            def write_worker() -> None:
                try:
                    pin_worker_thread(io_mask, worker_ids, worker_lock)
                    trace("top-k writer started")
                    writer_ready.set()
                    while not stopped.is_set():
                        try:
                            records = writer_queue.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if records is queue_end:
                            return
                        write_results(fout, records, a.format, a.logprob_f32)
                except (OSError, ValueError, RuntimeError, TypeError) as exc:
                    writer_errors.append(exc)
                    stopped.set()
                finally:
                    writer_ready.set()

            producer_thread = threading.Thread(
                target=produce, name="doc-prefetch", daemon=True
            )
            writer_thread = threading.Thread(
                target=write_worker, name="topk-writer", daemon=True
            )
            trace("starting prefetch workers")
            writer_thread.start()
            producer_thread.start()
            if not producer_ready.wait(timeout=10) or not writer_ready.wait(timeout=10):
                raise RuntimeError("prefetch/writer worker failed to initialize")
            trace("prefetch workers ready")
            if producer_errors:
                raise RuntimeError("prefetch worker failed") from producer_errors[0]

            def next_prefetched():
                while True:
                    try:
                        return producer_queue.get(timeout=0.2)
                    except queue.Empty:
                        if producer_errors:
                            raise RuntimeError(
                                "prefetch worker failed"
                            ) from producer_errors[0]
                        if stopped.is_set() and not producer_thread.is_alive():
                            return queue_end

            trace("waiting for first prefetch batch")
            first_group = next_prefetched()
            trace("first prefetch batch ready")
            groups = (
                chain(())
                if first_group is queue_end
                else chain((first_group,), iter(next_prefetched, queue_end))
            )
        else:
            trace("tokenizing input documents")
            encoded = list(
                iter_docs(
                    a.docs,
                    lib,
                    vocab,
                    a.max_len,
                    bos_id,
                    a.limit,
                    a.shard_index,
                    a.shard_count,
                    a.split_long_docs,
                    require_untruncated=capture is not None,
                    rendered_chat=a.fullhead_rendered_chat,
                )
            )
            trace(f"tokenized {len(encoded)} documents")
            if capture is not None:
                capture.bind(encoded)
            groups = iter_batches(encoded, a.docs_per_decode, a.n_batch)

        pinned_threads = False
        normal_completion = False
        topk_pool = ThreadPoolExecutor(max_workers=1) if a.async_topk else None
        topk_futures = []
        try:
            for group in groups:
                if isinstance(group, Exception):
                    raise group
                if writer_errors:
                    raise RuntimeError("top-k writer failed") from writer_errors[0]
                lib.llama_memory_clear(mem, True)
                n_in = sum(len(ids) - 1 for _, ids in group)
                top_ids_parts = [[] for _ in group]
                top_lp_parts = [[] for _ in group]
                max_doc_tokens = max(len(ids) - 1 for _, ids in group)
                for decode_start in range(0, max_doc_tokens, output_chunk_tokens):
                    batch.n_tokens = 0
                    indices_by_seq = [[] for _ in group]
                    for seq_id, pos in iter_decode_positions(
                        group,
                        decode_start,
                        output_chunk_tokens,
                        a.interleave_sequences,
                    ):
                        out_index = batch.n_tokens
                        batch.token[out_index] = group[seq_id][1][pos]
                        batch.pos[out_index] = pos
                        batch.n_seq_id[out_index] = 1
                        batch.seq_id[out_index][0] = seq_id
                        batch.logits[out_index] = 1
                        batch.n_tokens += 1
                        indices_by_seq[seq_id].append(out_index)

                    rc = lib.llama_decode(ctx, batch)
                    if rc != 0:
                        raise RuntimeError(
                            f"llama_decode failed with {rc} on {[row[0] for row in group]}"
                        )
                    trace(
                        f"decoded {batch.n_tokens} tokens at {decode_start}/{max_doc_tokens}"
                    )
                    if io_mask and not pinned_threads:
                        compute_threads_pinned, compute_thread_failures = (
                            pin_compute_threads(compute_mask, worker_ids, worker_lock)
                        )
                        pinned_threads = True

                    # llama_get_logits_ith maps each batch-token index to an
                    # output row; multi-sequence decode may permute those rows.
                    n_chunk = batch.n_tokens
                    logit_ptrs = [
                        lib.llama_get_logits_ith(ctx, i) for i in range(n_chunk)
                    ]
                    row_addresses = [
                        ctypes.addressof(ptr.contents) for ptr in logit_ptrs
                    ]
                    logits_base, output_rows = logits_row_layout(
                        row_addresses, n_vocab
                    )
                    logits_ptr = ctypes.cast(
                        logits_base, ctypes.POINTER(ctypes.c_float)
                    )
                    arr = np.ctypeslib.as_array(
                        logits_ptr, shape=(n_chunk * n_vocab,)
                    ).reshape(n_chunk, n_vocab)
                    if capture is not None:
                        capture.tap(arr, output_rows, [batch.pos[i] for i in range(n_chunk)])
                    if a.async_topk:
                        # The next llama_decode overwrites the logits buffer, so
                        # snapshot it and let the worker run top-k meanwhile.
                        arr = arr[output_rows].copy()
                        output_rows = list(range(n_chunk))

                    def topk_chunk_job(arr=arr, output_rows=output_rows,
                                       n_chunk=n_chunk, indices_by_seq=indices_by_seq,
                                       top_ids_parts=top_ids_parts,
                                       top_lp_parts=top_lp_parts):
                        top_ids = np.empty((n_chunk, a.topk), dtype=np.int32)
                        top_lp = np.empty((n_chunk, a.topk), dtype=np.float32)
                        topk_chunk = a.topk_chunk_tokens or n_chunk
                        for topk_start in range(0, n_chunk, topk_chunk):
                            topk_end = min(topk_start + topk_chunk, n_chunk)
                            rows = output_rows[topk_start:topk_end]
                            if all(row == rows[0] + i for i, row in enumerate(rows)):
                                logits = arr[rows[0] : rows[-1] + 1]
                            else:
                                logits = arr[rows]
                            lg = torch.from_numpy(logits).to(dev)
                            lse = torch.logsumexp(lg, dim=-1, keepdim=True)
                            top_v, top_i = torch.topk(lg, a.topk, dim=-1)
                            top_lp[topk_start:topk_end] = (top_v - lse).cpu().numpy()
                            top_ids[topk_start:topk_end] = top_i.to(torch.int32).cpu().numpy()
                            del lg, lse, top_v, top_i
                        for seq_id, token_indices in enumerate(indices_by_seq):
                            if token_indices:
                                top_ids_parts[seq_id].append(top_ids[token_indices].copy())
                                top_lp_parts[seq_id].append(top_lp[token_indices].copy())

                    if topk_pool is not None:
                        topk_futures.append(topk_pool.submit(topk_chunk_job))
                    else:
                        topk_chunk_job()

                def finish_group(group=group, top_ids_parts=top_ids_parts,
                                 top_lp_parts=top_lp_parts):
                    records = []
                    for seq_id, (doc_id, ids) in enumerate(group):
                        top_ids = np.concatenate(top_ids_parts[seq_id], axis=0)
                        top_lp = np.concatenate(top_lp_parts[seq_id], axis=0)
                        if not a.logprob_f32:
                            top_lp = top_lp.astype(np.float16)
                        records.append((doc_id, ids, top_ids, top_lp))
                    if writer_queue is not None:
                        if not put_until_stopped(writer_queue, records, stopped):
                            if writer_errors:
                                raise RuntimeError(
                                    "top-k writer failed"
                                ) from writer_errors[0]
                            raise RuntimeError("top-k writer stopped unexpectedly")
                    else:
                        write_results(fout, records, a.format, a.logprob_f32)

                if topk_pool is not None:
                    topk_futures.append(topk_pool.submit(finish_group))
                    while len(topk_futures) > 4:
                        topk_futures.pop(0).result()
                else:
                    finish_group()
                total_tokens += n_in
                total_docs += len(group)
            for fut in topk_futures:
                fut.result()
            normal_completion = True
        finally:
            if topk_pool is not None:
                topk_pool.shutdown(wait=normal_completion)
            if not normal_completion:
                stopped.set()
            if producer_thread is not None:
                producer_thread.join(timeout=5)
            if writer_thread is not None:
                if not stopped.is_set() and not writer_errors:
                    if put_until_stopped(writer_queue, queue_end, stopped):
                        writer_thread.join()
                    else:
                        writer_thread.join(timeout=5)
                else:
                    stopped.set()
                    writer_thread.join(timeout=5)

        if writer_errors:
            raise RuntimeError("top-k writer failed") from writer_errors[0]

    if capture is not None:
        capture.seal(a.fullhead_out)

    dt_s = time.monotonic() - t0
    if gpu_sampler is not None:
        stop_gpu_sampler(gpu_sampler)
        atexit.unregister(stop_gpu_sampler)
    if gpu_sample is not None:
        gpu_sample[0].join(timeout=5)
        metrics = gpu_sample[1]
    else:
        metrics = {
            "memory_used_mib": None,
            "memory_total_mib": None,
            "gpu_utilization_max_pct": None,
            "gpu_utilization_samples": 0,
        }
    tok_s = total_tokens / dt_s if dt_s > 0 else 0.0
    hrs_1b = (1e9 / tok_s / 3600.0) if tok_s > 0 else float("inf")
    util_samples = metrics["gpu_utilization_samples"]
    result = json.dumps(
        {
            "model": a.model,
            "engine": "llama.cpp",
            "topk_dev": dev,
            "gpu_index": a.gpu_index,
            "metrics_gpu_index": metrics_gpu_index,
            "cuda_visible_physical": a.cuda_visible_physical,
            "docs": total_docs,
            "tokens": total_tokens,
            "sec": round(dt_s, 2),
            "tok_per_s": round(tok_s, 1),
            "gpu_memory_peak_mib": metrics["memory_used_mib"],
            "gpu_memory_total_mib": metrics["memory_total_mib"],
            "gpu_utilization_avg_pct": (
                round(metrics["gpu_utilization_sum_pct"] / util_samples, 1)
                if util_samples
                else None
            ),
            "gpu_utilization_max_pct": metrics["gpu_utilization_max_pct"],
            "gpu_utilization_samples": util_samples,
            "hours_per_1b_tokens": round(hrs_1b, 2),
            "n_batch": a.n_batch,
            "n_ubatch": n_ubatch,
            "topk_chunk_tokens": a.topk_chunk_tokens,
            "logprob_dtype": "float32" if a.logprob_f32 else "float16",
            "docs_per_decode": a.docs_per_decode,
            "interleave_sequences": a.interleave_sequences,
            "swa_full": a.swa_full,
            "kv_unified": a.kv_unified,
            "threads": a.threads,
            "compute_threads_pinned": compute_threads_pinned,
            "compute_thread_failures": compute_thread_failures,
            "prefetch_batches": a.prefetch_batches,
            "shard": f"{a.shard_index}/{a.shard_count}",
        }
    )
    print(result, file=sys.stderr if out_to_stdout else sys.stdout)

    lib.llama_batch_free(batch)
    lib.llama_free(ctx)
    lib.llama_model_free(model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
