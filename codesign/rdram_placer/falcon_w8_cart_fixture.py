"""Compare the offline C cart reader with every retained SD-bank token piece."""
import argparse
from collections import Counter
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from falcon_w8_residency import align, inspect_bank

HERE = Path(__file__).parent
BASE = 0x10100000  # arbitrary host fixture address; no linked-ROM placement
READ = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32)


class Cart(C.Structure):
    _fields_ = [("read", READ), ("opaque", C.c_void_p), ("base", C.c_uint32),
                ("logical", C.c_uint32), ("extent", C.c_uint32)]


def reader(tmp):
    lib = Path(tmp) / "cart.so"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-pedantic", "-shared", "-fPIC", str(HERE / "falcon_w8_cart_piece.c"),
                    "-o", str(lib)], check=True)
    dll = C.CDLL(str(lib))
    dll.fw8_cart_init.argtypes = [C.POINTER(Cart), READ, C.c_void_p, C.c_uint32, C.c_uint32]
    dll.fw8_cart_init.restype = C.c_bool
    dll.fw8_cart_piece.argtypes = [C.POINTER(Cart), C.c_uint32, C.c_void_p, C.c_uint32,
                                 C.POINTER(C.c_uint32)]
    dll.fw8_cart_piece.restype = C.c_bool
    return dll


class Fixture:
    def __init__(self, dll, table, base=BASE, extent=None):
        self.dll, self.cart, self.requests = dll, Cart(), Counter()
        self.blob = table + bytes(align(len(table), 16) - len(table))

        @READ
        def read(_, addr, dst, n):
            off = addr - base
            if not 0 <= off < off + n <= len(self.blob) or (addr | dst | n) & 15:
                self.requests["rejected"] += 1
                return False
            self.requests[n] += 1
            C.memmove(dst, self.blob[off:off + n], n)
            return True

        self.callback = read
        self.valid = dll.fw8_cart_init(C.byref(self.cart), read, None, base,
                                       len(self.blob) if extent is None else extent)

    def piece(self, i, cap):
        out, n = C.create_string_buffer(cap), C.c_uint32()
        ok = self.dll.fw8_cart_piece(C.byref(self.cart), i, out, cap, C.byref(n))
        return out.raw[:n.value] if ok else None


def verify(table, dll):
    fx = Fixture(dll, table)
    if not fx.valid:
        raise ValueError("cart init rejected retained bytes")
    pool = 8 + (32768 + 1) * 4
    offsets = struct.unpack_from(">32769I", table, 8)
    result = {}
    for cap in (48, 256):
        fx.requests.clear()
        maximum = 0
        omitted = 0
        for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
            want = table[pool + a:pool + b]
            if len(want) > cap:
                omitted += 1
                want = b""
            before = fx.requests.total()
            previous_bytes = sum(k * n for k, n in fx.requests.items() if isinstance(k, int))
            if fx.piece(i, cap) != want or fx.requests["rejected"] or fx.requests.total() - before != 1 + bool(want):
                raise ValueError(f"cart cap {cap}, token {i}: data or transfer mismatch")
            after_bytes = sum(k * n for k, n in fx.requests.items())
            maximum = max(maximum, after_bytes - previous_bytes)
        result[cap] = {"all_rows_match": len(offsets) - 1, "suppressed_long_pieces": omitted,
                       "max_aligned_pi_bytes_per_piece": maximum,
                       "all_vocab_reads_by_byte_count": dict(sorted(fx.requests.items()))}
    return {"scope": "host-only C callback fixture; no actual PI, candidate link or ROM execution",
            "placement": "arbitrary stand-in for ROM address; validate actual linked extent separately",
            "asset_sha256": sha256(table).hexdigest(), "logical_bytes": len(table),
            "aligned_bytes": len(fx.blob), "padded_sha256": sha256(fx.blob).hexdigest(),
            "caps": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    blob = a.bank.read_bytes()
    meta = inspect_bank(blob, a.sha256)["tokenizer"]
    start = meta["bank_offset"]
    with TemporaryDirectory() as tmp:
        report = verify(blob[start:start + meta["asset_bytes"]], reader(tmp))
    report["sd_bank_sha256"] = a.sha256
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
