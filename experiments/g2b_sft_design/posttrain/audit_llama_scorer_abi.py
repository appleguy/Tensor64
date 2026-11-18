"""Compare the pinned scorer C ABI and replay its real vocabulary path, without decode."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from . import llama_prefill_topk as scorer
from . import preflight_lfm3_fullhead_input as pre

STRUCTS = {"llama_model_params": scorer.LlamaModelParams,
           "llama_context_params": scorer.LlamaContextParams,
           "llama_batch": scorer.LlamaBatch}
# This member was retired in the tested header. Its former slot must be
# either a matching C field or padding between the same surrounding fields.
OPTIONAL = ("llama_context_params", "defrag_thold")


def c_source(header_bytes):
    lines = ["#include <llama.h>", "#include <stddef.h>", "#include <stdio.h>", "int main(void) {"]
    for name, cls in STRUCTS.items():
        s = "struct " + name
        lines.append(f'printf("{name} - %zu %zu\\n", sizeof({s}), _Alignof({s}));')
        for key, _ in cls._fields_:
            if (name, key) == OPTIONAL and b"defrag_thold" not in header_bytes:
                continue
            lines.append(f'printf("{name} {key} %zu %zu\\n", '
                         f'offsetof({s}, {key}), sizeof((({s}*)0)->{key}));')
    return "\n".join([*lines, "return 0;", "}"])


def c_layout(header, cc):
    if header.name != "llama.h":
        raise ValueError("header must be the actual llama.h used by the C probe")
    data = header.read_bytes()
    with TemporaryDirectory(prefix="llama-abi-") as w:
        src, exe = Path(w) / "layout.c", Path(w) / "layout"
        src.write_text(c_source(data))
        subprocess.run([cc, "-std=c11", "-Werror", "-I", str(header.parent),
                        str(src), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True)
    result = {s: {} for s in STRUCTS}
    for line in out.splitlines():
        s, k, off, size = line.split()
        result[s][k] = [int(off), int(size)]
    return result


def reconcile(report):
    if set(report) != set(STRUCTS):
        raise ValueError("missing or extra ABI structures")
    result = {}
    for name, cls in STRUCTS.items():
        actual = report[name]
        expected = {"-": [c.sizeof(cls), c.alignment(cls)],
                    **{f: [getattr(cls, f).offset, c.sizeof(t)] for f, t in cls._fields_}}
        is_padding = name == OPTIONAL[0] and OPTIONAL[1] not in actual
        if is_padding:
            start, size = expected.pop(OPTIONAL[1])
            prior, prior_size = actual["yarn_orig_ctx"]
            successor, _ = actual["cb_eval"]
            if not prior + prior_size == start or not start + size == successor:
                raise ValueError("removed defrag_thold has no equivalent padding slot")
        if actual != expected:
            different = sorted(k for k in actual.keys() | expected.keys()
                               if actual.get(k) != expected.get(k))
            raise ValueError(f"{name} ABI mismatch: {', '.join(different)}")
        result[name] = dict(bytes=actual["-"][0], alignment=actual["-"][1],
                            checked_fields=len(actual) - 1,
                            retired_defrag_padding=is_padding)
    return result


def vocab_replay(library, model, doc, native_tape, receipt):
    if pre.hash_file(model) != receipt["gguf_sha256"]:
        raise ValueError("GGUF does not match probe")
    raw_doc = doc.read_bytes()
    if hashlib.sha256(raw_doc).hexdigest() != receipt["scorer_input_sha256"]:
        raise ValueError("probe JSONL does not match pinned rendered input")
    expected = native_tape.read_bytes()
    if hashlib.sha256(expected).hexdigest() != receipt["source_i32le_sha256"]:
        raise ValueError("expected i32le tape mismatch")
    # No context and no weights: use the real scorer's C types and tokenize call.
    lib = scorer.load_lib(str(library))
    lib.llama_backend_init()
    params = lib.llama_model_default_params()
    devices = (c.c_void_p * 1)(None)
    params.devices = c.cast(devices, c.c_void_p).value
    params.n_gpu_layers = 0
    params.vocab_only = True
    handle = lib.llama_model_load_from_file(str(model).encode(), params)
    if not handle:
        raise ValueError("failed to load vocabulary")
    try:
        vocab = lib.llama_model_get_vocab(handle)
        width = lib.llama_vocab_n_tokens(vocab)
        bos = lib.llama_vocab_bos(vocab)
        if (width, bos) != (receipt["head_width"], receipt["bos"]):
            raise ValueError("vocabulary metadata mismatch")
        groups = list(scorer.iter_docs(doc, lib, vocab, 256, bos, 0,
                                      require_untruncated=True, rendered_chat=True))
        if len(groups) != 1 or groups[0][0] != receipt["document"]:
            raise ValueError("probe document count or identity mismatch")
        data = pre.tape(groups[0][1], width)
        if data != expected:
            raise ValueError("real scorer token tape differs from independent tokenizer")
        return dict(tokens=len(data)//4, head_width=width, source_i32le_sha256=hashlib.sha256(data).hexdigest())
    finally:
        lib.llama_model_free(handle)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("header", "library", "model", "doc", "native_tape"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--lib-sha256", required=True)
    ap.add_argument("--header-sha256", required=True)
    ap.add_argument("--cc", default="cc")
    a = ap.parse_args()
    if (pre.hash_file(a.library) != a.lib_sha256 or
            pre.hash_file(a.header) != a.header_sha256):
        ap.error("library or header hash drift; refusing C calls")
    abi = reconcile(c_layout(a.header, a.cc))
    receipt = json.loads(Path(__file__).with_name("lfm3_fullhead_input_receipt.json").read_bytes())
    vocab = vocab_replay(a.library, a.model, a.doc, a.native_tape, receipt)
    print(json.dumps(dict(scope="layout and vocabulary only; no inference context, logits or launch",
                          header_sha256=a.header_sha256, library_sha256=a.lib_sha256,
                          abi=abi, vocab=vocab), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
