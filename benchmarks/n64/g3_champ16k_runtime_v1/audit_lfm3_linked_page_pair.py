"""Verify unbooted matched-address 512/128-byte LFM3 links and host parity."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from benchmarks.n64.g3_champ16k_runtime_v1.audit_lfm3_fixture_pi import audit
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_lfm3_cart import load_encoder
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_lfm3_unicode import audit as audit_utf8

PAGES = (512, 128)
VOCABS = (2048, 4096, 8192)
MATCH = ("tokenizer_sha256", "asset_sha256", "asset_bytes", "asset_rom_offset",
         "asset_rom_end_exclusive", "dfs_rom_offset", "libdragon_sha256", "gcc",
         "fixture_probe_cases", "fixture_expected_token_ids", "unicode_class_table_bytes",
         "prompt_contract", "rom_bytes", "trace_enabled")


def pair(root, tokenizers, n):
    paths = {b: root / f"{n}-page{b}" for b in PAGES}
    variants = {b: json.loads((p / "link_receipt.json").read_bytes()) for b, p in paths.items()}
    ref, candidate = (variants[b] for b in PAGES)
    if any(ref[k] != candidate[k] for k in MATCH):
        raise ValueError("pair differs in payload, address, toolchain or fixture contract")
    if ref["trace_enabled"] is not True:
        raise ValueError("paired fixtures must expose wall and PI ticks")
    if ref["rom_sha256"] == candidate["rom_sha256"] or ref["elf_sha256"] == candidate["elf_sha256"]:
        raise ValueError("expected two independent links")
    raw = (tokenizers / str(n) / "tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["tokenizer_sha256"]:
        raise ValueError("unexpected tokenizer")
    if (paths[512] / "expected.h").read_bytes() != (paths[128] / "expected.h").read_bytes():
        raise ValueError("pair has different oracle probes")
    results = {}
    for b, p in paths.items():
        r = variants[b]
        if (r["hash_page_bytes"] != b or r["named_static_symbols_bytes"]["cart"] != 52 + b
                or r["named_static_symbols_bytes"]["bounce"] != 512):
            raise ValueError("linked symbol extent does not match page geometry")
        if hashlib.sha256((p / "obj/fixture.elf").read_bytes()).hexdigest() != r["elf_sha256"]:
            raise ValueError("linked ELF does not match receipt")
        # Use only each image's own compiled page size on its exact ROM bytes.
        replay = audit(p, pages=(b,))
        with tempfile.TemporaryDirectory(prefix="lfm3-page-parity-") as tmp:
            dll = load_encoder(tmp, ["-DVISITOR_LFM3_UTF8=1", f"-DVISITOR_CART_HASH_PAGE_BYTES={b}"])
            parity = audit_utf8(dll, raw)
        if parity["mismatches"] or parity["asset_sha256"] != r["asset_sha256"]:
            raise ValueError("candidate fails Unicode parity or uses other asset bytes")
        band = replay["cache_page_variants"][str(b)]
        results[str(b)] = {
            "rom_sha256": r["rom_sha256"],
            "elf_sha256": r["elf_sha256"],
            "cart_symbol_bytes": r["named_static_symbols_bytes"]["cart"],
            "bounce_symbol_bytes": r["named_static_symbols_bytes"]["bounce"],
            "public_probe_dma_calls": band["public_multilingual_probes"]["totals"]["transfer_calls"],
            "public_probe_dma_bytes": band["public_multilingual_probes"]["totals"]["transfer_bytes"],
            "all_probe_count": band["all_probes"]["cases"],
            "utf8_host_cases": parity["tested"],
            "invalid_inputs_rejected": parity["invalid_or_too_long_rejected"],
        }
    return {"matched": {k: ref[k] for k in MATCH}, "pages": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("tokenizers", type=Path)
    a = ap.parse_args()
    print(json.dumps({"evidence": "MATCHED_UNBOOTED_LINKS_AND_HOST_PARITY",
                      "sizes": {n: pair(a.root, a.tokenizers, n) for n in VOCABS}},
                     sort_keys=True, indent=2))
