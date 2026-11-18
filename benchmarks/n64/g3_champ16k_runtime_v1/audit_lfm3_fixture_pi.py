"""Count exact host-executed PI adapter requests against linked LFM3 ROM bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import shutil
import subprocess
import tempfile

from benchmarks.n64.g3_champ16k_runtime_v1.link_lfm3_cart_fixture import fixture_extent
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_pi import HEADER

HERE = Path(__file__).resolve().parent
HARNESS = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visitor_cart_pi.c"
#include "expected.h"

static uint8_t *rom;
static size_t rom_n;
static uint32_t base, size, hash_off, hash_end;
static unsigned calls, bytes, map_calls, map_bytes, bank_splits, hash_calls, hash_bytes;
static unsigned prev_hash_end, block_bytes;
unsigned fake_tick(void) { return 0; }
int debugf(const char *fmt, ...) { (void)fmt; return 0; }
void data_cache_hit_invalidate(void *p, unsigned long n) {
    if (((uintptr_t)p & 63) || n!=512) abort();
}
uint32_t dfs_rom_addr(const char *name) {
    if (strcmp(name,"visitor_tok.bin")) abort();
    return base|0xa0000000u;
}
int dfs_rom_size(const char *name) {
    if (strcmp(name,"visitor_tok.bin")) abort();
    return (int)size;
}
void dma_read(void *dst, unsigned long a, unsigned long n) {
    if (((uintptr_t)dst & 63) || (a&1) || !n || (n&1) || n>512 ||
        (a&65535u)+n>65536 || a<base || a-base+n>size ||
        a-CART_BASE+n>rom_n || (a<USB_END && a+n>USB_BEGIN)) abort();
    unsigned off=(unsigned)(a-base);
    calls++; bytes+=(unsigned)n;
    if (off>=36 && off+n<=1060) { map_calls++; map_bytes+=(unsigned)n; }
    if (off>=hash_off && off+n<=hash_end) {
        hash_calls++; hash_bytes+=(unsigned)n;
        if ((a&65535u)==0 && off==prev_hash_end && ((off-hash_off)%block_bytes)) bank_splits++;
        prev_hash_end=off+(unsigned)n;
    } else prev_hash_end=0;
    memcpy(dst,rom+(a-CART_BASE),n);
}
static void reset(void) {
    calls=bytes=map_calls=map_bytes=bank_splits=hash_calls=hash_bytes=prev_hash_end=0;
}
int main(int argc,char **argv) {
    if (argc!=7) abort();
    const unsigned total=sizeof probes/sizeof probes[0];
    base=CART_BASE+(uint32_t)strtoul(argv[2],0,10);
    size=(uint32_t)strtoul(argv[3],0,10);
    hash_off=(uint32_t)strtoul(argv[4],0,10);
    hash_end=(uint32_t)strtoul(argv[5],0,10);
    block_bytes=(unsigned)strtoul(argv[6],0,10);
    if (block_bytes!=128 && block_bytes!=256 && block_bytes!=512) abort();
    FILE *f=fopen(argv[1],"rb");
    if (!f || fseek(f,0,SEEK_END)) abort();
    long len=ftell(f);
    if (len<=0 || fseek(f,0,SEEK_SET)) abort();
    rom_n=(size_t)len; rom=malloc(rom_n);
    if (!rom || fread(rom,1,rom_n,f)!=rom_n || fclose(f)) abort();
    if (!visitor_tokenizer_init()) abort();
    printf("%u,%u\n",calls,bytes);
    for (unsigned i=0;i<total;i++) {
        unsigned ids[512];
        const struct fixture_probe p=probes[i];
        if (!visitor_tokenizer_init()) abort();
        reset();
        unsigned n=visitor_encode_ascii(inputs+p.off,p.len,ids,512);
        if (!n || n!=p.count || memcmp(ids,expected+p.idx,n*sizeof ids[0])) abort();
        printf("%u,%u,%u,%u,%u,%u,%u,%u,%u\n",
            p.len,n,calls,bytes,map_calls,map_bytes,hash_calls,hash_bytes,bank_splits);
    }
    free(rom);
    return 0;
}
'''
# The original linked fixture sources predate the compile-time geometry knob.
LEGACY_READER = {
    "visitor_cart_reader.c": "e0674a6a7e3b4ca59b7307d093f0d692915d2af533e3be6a91fefe13d43e7cd0",
    "visitor_cart_reader.h": "9bc665b977e0c8d87cf45893341e27d7c2ac2cbff5add3082b3342430b9d6190",
}
METRICS = ("prompt_bytes", "token_ids", "transfer_calls", "transfer_bytes",
           "byte_map_calls", "byte_map_bytes", "hash_calls", "hash_bytes", "hash_split_continuations")


def summary(rows):
    if not rows:
        raise ValueError("missing oracle probes")
    return {
        "cases": len(rows),
        "totals": dict(zip(METRICS, map(sum, zip(*rows)))),
        "max_transfer_calls": max(r[2] for r in rows),
        "max_transfer_bytes": max(r[3] for r in rows),
    }


def audit(path, pages=(512, 256, 128)):
    receipt = json.loads((path / "link_receipt.json").read_bytes())
    rom_path = path / "fixture.z64"
    rom, asset = rom_path.read_bytes(), (path / "fs/visitor_tok.bin").read_bytes()
    for key, raw in (("rom_sha256", rom), ("asset_sha256", asset)):
        if hashlib.sha256(raw).hexdigest() != receipt[key]:
            raise ValueError(f"fixture {key} disagrees")
    extent = fixture_extent(rom, (path / "obj/fixture.dfs").read_bytes(), asset)
    if any(receipt[k] != v for k, v in extent.items()):
        raise ValueError("fixture layout disagrees")
    files = ("visitor_cart_pi.c", "visitor_cart_reader.c", "visitor_cart_reader.h",
             "visitor_cart_encode.c", "visitor_cart_encode.h", "visitor_lfm3_classes.inc", "visitor_tokenizer.h")
    legacy = all(hashlib.sha256((path / f).read_bytes()).hexdigest() == sha
                 for f, sha in LEGACY_READER.items())
    for f in files:
        if legacy and f in LEGACY_READER:
            continue
        if (path / f).read_bytes() != (HERE / f).read_bytes():
            raise ValueError(f"fixture adapter/encoder source differs from checkout: {f}")
    for field in ("fixture_probe_cases", "fixture_expected_token_ids"):
        if type(receipt[field]) is not int or receipt[field] <= 0:
            raise ValueError("invalid fixture probe inventory")
    slots, = struct.unpack_from(">I", asset, 16)
    hash_off, = struct.unpack_from(">I", asset, 32)
    variants = {}
    for block in pages:
        with tempfile.TemporaryDirectory(prefix="lfm3-pi-") as tmp:
            tmp = Path(tmp)
            for f in (*files, "expected.h"):
                shutil.copyfile(path / f, tmp / f)
            if legacy and block != 512:
                # Keep cart ABI, hash slots, probe order and PI adapter unchanged.
                # Replace only the reader's one cached page and its slot math.
                for file, old, new in (
                    ("visitor_cart_reader.h", "block[512]", f"block[{block}]"),
                    ("visitor_cart_reader.c", "slot/32", f"slot/{block // 16}"),
                    ("visitor_cart_reader.c", "block*512", f"block*{block}"),
                    ("visitor_cart_reader.c", "slot%32", f"slot%{block // 16}"),
                ):
                    target = tmp / file
                    code = target.read_text()
                    if code.count(old) != 1:
                        raise ValueError(f"cache source witness changed: {old}")
                    target.write_text(code.replace(old, new))
            (tmp / "libdragon.h").write_text(HEADER)
            (tmp / "audit.c").write_text(HARNESS)
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-DVISITOR_LFM3=1", "-DVISITOR_LFM3_UTF8=1",
                            f"-DVISITOR_CART_HASH_PAGE_BYTES={block}", f"-I{tmp}",
                            str(tmp / "audit.c"), str(tmp / "visitor_cart_reader.c"),
                            str(tmp / "visitor_cart_encode.c"), "-o", str(tmp / "audit")], check=True)
            log = subprocess.check_output([str(tmp / "audit"), str(rom_path),
                                           *map(str, (extent["asset_rom_offset"], len(asset),
                                                      hash_off, hash_off + 16 * slots, block))], text=True)
        init, *rows = [tuple(map(int, line.split(","))) for line in log.splitlines()]
        if len(rows) != receipt["fixture_probe_cases"] or sum(r[1] for r in rows) != receipt["fixture_expected_token_ids"]:
            raise ValueError("host probe execution does not match linked inventory")
        variants[str(block)] = {
            "init_calls": init[0], "init_bytes": init[1], "all_probes": summary(rows),
            "public_multilingual_probes": summary(rows[:8]),
            "single_piece_probes": summary(rows[8:]),
        }
    return {k: receipt[k] for k in ("rom_sha256", "asset_sha256", "asset_rom_offset")} | {
        "expected_header_sha256": hashlib.sha256((path / "expected.h").read_bytes()).hexdigest(),
        "cache_page_variants": variants,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    print(json.dumps({"evidence": "HOST_ADAPTER_REQUESTS_NOT_TARGET_PI_TIMING",
                      "independent_cold_prompts": True,
                      "sizes": {str(n): audit(root / str(n)) for n in (2048, 4096, 8192)}},
                     indent=2, sort_keys=True))
