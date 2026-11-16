#!/usr/bin/env python3
"""Fast prefill-only top-k logprobs scorer using libllama (llama.dll / libllama.dylib) + torch.

Uses llama_decode with logits[i]=1 for all tokens in a document/batch, then computes
logsumexp + topk(k) in torch (GPU/MPS/CPU) without materializing a second [N, V] tensor.
"""
import argparse
import ctypes
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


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
        ("_pad", ctypes.c_uint8 * 64),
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
        ("_pad", ctypes.c_uint8 * 256),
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
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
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


def tokenize(lib, vocab, text: str, max_len: int, bos_id: int):
    b = text.encode("utf-8", errors="replace")
    buf = (ctypes.c_int32 * (max_len + 16))()
    n = lib.llama_tokenize(vocab, b, len(b), buf, max_len + 16, False, False)
    if n < 0:
        need = -n
        buf2 = (ctypes.c_int32 * (need + 16))()
        n = lib.llama_tokenize(vocab, b, len(b), buf2, len(buf2), False, False)
        arr = [buf2[i] for i in range(min(n, max_len - (1 if bos_id >= 0 else 0)))]
    else:
        arr = [buf[i] for i in range(min(n, max_len - (1 if bos_id >= 0 else 0)))]
    if bos_id >= 0:
        arr = [bos_id] + arr
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True, help="Path to llama.dll or libllama.dylib")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--docs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--n-batch", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--format", choices=("bin", "jsonl"), default="bin")
    ap.add_argument("--affinity", default="0xFFFF", help="Windows CPU affinity mask (hex, 0 to skip)")
    a = ap.parse_args()

    if os.name == "nt" and a.affinity and a.affinity != "0":
        mask = int(a.affinity, 16)
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), mask)

    lib = load_lib(a.lib)
    lib.llama_backend_init()

    mparams = lib.llama_model_default_params()
    mparams.n_gpu_layers = -1
    model = lib.llama_model_load_from_file(a.model.encode("utf-8"), mparams)
    if not model:
        raise RuntimeError(f"Failed to load model {a.model}")

    vocab = lib.llama_model_get_vocab(model)
    n_vocab = lib.llama_vocab_n_tokens(vocab)
    bos_id = lib.llama_vocab_bos(vocab)

    cparams = lib.llama_context_default_params()
    cparams.n_ctx = a.max_len
    cparams.n_batch = a.n_batch
    cparams.n_ubatch = a.n_batch
    cparams.n_seq_max = 1
    cparams.n_outputs_max = a.n_batch
    cparams.n_outputs_max_per_seq = a.n_batch
    cparams.n_threads = a.threads
    cparams.n_threads_batch = a.threads

    ctx = lib.llama_init_from_model(model, cparams)
    if not ctx:
        raise RuntimeError("Failed to create llama_context")

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    encoded = []
    with a.docs.open(encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if a.limit and i >= a.limit:
                break
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ids = tokenize(lib, vocab, r["text"], a.max_len, bos_id)
            if len(ids) >= 2:
                encoded.append((r.get("id", str(i)), ids))

    batch = lib.llama_batch_init(a.max_len, 0, 1)
    mem = lib.llama_get_memory(ctx)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    t0 = time.monotonic()

    mode = "wb" if a.format == "bin" else "w"
    enc_kw = {} if a.format == "bin" else {"encoding": "utf-8"}
    with a.out.open(mode, **enc_kw) as fout, torch.inference_mode():
        for doc_id, ids in encoded:
            lib.llama_memory_clear(mem, True)
            n_in = len(ids) - 1
            batch.n_tokens = n_in
            for i in range(n_in):
                batch.token[i] = ids[i]
                batch.pos[i] = i
                batch.n_seq_id[i] = 1
                batch.seq_id[i][0] = 0
                batch.logits[i] = 1

            rc = lib.llama_decode(ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode failed with {rc} on {doc_id}")

            # llama_get_logits_ith(ctx, 0) points to contiguous [n_in, n_vocab] float32 buffer
            ptr = lib.llama_get_logits_ith(ctx, 0)
            arr = np.ctypeslib.as_array(ptr, shape=(n_in, n_vocab))
            lg = torch.from_numpy(arr).to(dev)
            lse = torch.logsumexp(lg, dim=-1, keepdim=True)
            top_v, top_i = torch.topk(lg, a.topk, dim=-1)
            top_lp_t = (top_v - lse).to(torch.float16).cpu()
            top_id_t = top_i.to(torch.int32).cpu()

            total_tokens += n_in
            if a.format == "bin":
                id_b = doc_id.encode("utf-8")
                fout.write(struct.pack("<II", len(id_b), n_in))
                fout.write(id_b)
                fout.write(np.asarray(ids[1:], dtype=np.int32).tobytes())
                fout.write(top_id_t.numpy().tobytes())
                fout.write(top_lp_t.numpy().tobytes())
            else:
                top_lp = top_lp_t.float().tolist()
                top_id = top_id_t.tolist()
                fout.write(json.dumps({
                    "id": doc_id,
                    "n": n_in,
                    "ids": ids[1:],
                    "top_ids": top_id,
                    "top_lp": [[round(v, 4) for v in row] for row in top_lp],
                }) + "\n")

    dt_s = time.monotonic() - t0
    tok_s = total_tokens / dt_s if dt_s > 0 else 0.0
    hrs_1b = (1e9 / tok_s / 3600.0) if tok_s > 0 else float("inf")
    gpu_mem_mib = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        gpu_mem_mib = int(out.splitlines()[0].strip())
    except Exception:
        pass
    print(json.dumps({
        "model": a.model,
        "engine": "llama.cpp",
        "topk_dev": dev,
        "docs": len(encoded),
        "tokens": total_tokens,
        "sec": round(dt_s, 2),
        "tok_per_s": round(tok_s, 1),
        "gpu_mem_mib": gpu_mem_mib,
        "hours_per_1b_tokens": round(hrs_1b, 2),
    }))

    lib.llama_batch_free(batch)
    lib.llama_free(ctx)
    lib.llama_model_free(model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
