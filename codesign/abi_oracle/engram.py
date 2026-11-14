"""Independent Engram-real oracle (t-train.17.5): 8 hashed bank rows (order-2 x4, order-3 x4) -> INT4 dequant -> fused K|V projection
-> RMSNorm(h), RMSNorm(k) -> serial float32 dot -> sigmoid gate -> x += gate*V.  Float32-exact op order, reuses fp32.py."""
import numpy as np
import oracle as o
import fp32 as f
F = np.float32
M32 = 0xFFFFFFFF
ROWS_O2, ROWS_O3, PER_SECTOR, STRIDE, SENTINEL = 1179649, 1966123, 15, 34, 16384
SECT_O2, SECT_O3 = (ROWS_O2 + 14) // 15, (ROWS_O3 + 14) // 15
MULT2 = [(0xF148CE9B, 0x7CA7FD45, 0xAFA582FB), (0xEFE97E1B, 0x0BFEC08D, 0xB00B7A83), (0x9A798529, 0xC6661B15, 0x3C312E63), (0x5A4B125D, 0x45AFAF27, 0xF099C175)]
MULT3 = [(0x683CF3FB, 0xD0340EF9, 0xBF04DCD5, 0x655D015B), (0x43B2A959, 0x256E625D, 0x78FE66DF, 0x85565663),
         (0x49E081DB, 0x2DD96C09, 0xBFC36509, 0x054B13F3), (0xAAD065ED, 0x0CE4FB15, 0x450165F3, 0x3B963767)]

def row_index(j, p2, p1, cur):
    """Table j (0..3 order-2 over (p1,cur); 4..7 order-3 over (p2,p1,cur)), uint32 wraparound, modulo the table's prime row count."""
    if j < 4:
        m = MULT2[j]; h = ((p1 * m[0]) & M32) ^ ((cur * m[1]) & M32); rows = ROWS_O2; last = m[2]
    else:
        m = MULT3[j - 4]; h = ((p2 * m[0]) & M32) ^ ((p1 * m[1]) & M32) ^ ((cur * m[2]) & M32); rows = ROWS_O3; last = m[3]
    h ^= h >> 15; h = (h * last) & M32; h ^= h >> 13
    return h % rows

def bank_offset(j, idx):
    """Byte offset in the packed bank: table-sequential 512 B sectors, 15 rows x 34 B per sector."""
    start = j * SECT_O2 if j < 4 else 4 * SECT_O2 + (j - 4) * SECT_O3
    return (start + idx // PER_SECTOR) * 512 + (idx % PER_SECTOR) * STRIDE

def fp16(h):
    """Exact IEEE binary16 -> float32 (subnormals preserved; no scale sanitizer on this path)."""
    return F(np.array([h], '>u2').view('>f2')[0])

def decode_row(row34):
    """32 nibble bytes (high nibble = even element, offset-binary) then BE binary16 scale -> 64 float32."""
    b = np.frombuffer(row34, np.uint8, 32); sc = fp16(int.from_bytes(row34[32:34], 'big'))
    c = np.empty(64, np.int16); c[0::2] = (b >> 4).astype(np.int16) - 8; c[1::2] = (b & 15).astype(np.int16) - 8
    return c.astype(F) * sc

def rmsnorm(x, gamma):
    """t64_rmsnorm: sequential sum of squares, 1/sqrtf(s/d+1e-6), (x*inv)*gamma."""
    x = np.asarray(x, F); s = f.seq_sum(x * x)
    inv = F(1) / np.sqrt(F(s / F(len(x))) + F(1e-6))
    return (x * F(inv)) * np.asarray(gamma, F)

class EngramState:
    """Assets: bank (np.memmap/bytes of sol11_bank.bin), fused K|V tile blob (codes+scales), norms blob (BE f32 h_norm|k_norm)."""
    def __init__(self, bank, fused, norms):
        self.bank = bank
        self.kv = o.decode_tiles(fused[:262144], fused[262144:262144 + 2048], 1024, 512)
        n = np.frombuffer(norms, '>f4').astype(F); self.h_norm, self.k_norm = n[:512], n[512:]

def lookup_rows(st, ids, pos):
    """Decoded 8x64 rows for the token at `pos` of `ids` (absent context = sentinel 16384). Returns (x512, raw bank offsets)."""
    cur = ids[pos]; p1 = ids[pos - 1] if pos >= 1 else SENTINEL; p2 = ids[pos - 2] if pos >= 2 else SENTINEL
    offs = [bank_offset(j, row_index(j, p2, p1, cur)) for j in range(8)]
    return np.concatenate([decode_row(bytes(st.bank[off:off + 34])) for off in offs]), offs

def engram_stage(x, pos, step_state, ids=None):
    """x (pre-Engram state, float32[512]) -> post-Engram state. step_state = (EngramState, ids list)."""
    st, ids = step_state if ids is None else (step_state, ids)
    rows, _ = lookup_rows(st, ids, pos)
    return engram_mix(x, rows, st)[0]

def engram_mix(x, rows, st):
    act, sc = o.quantize_act(rows)
    q6 = o.gemv_q6(*st.kv, act); fct = F(sc / F(64))
    k = q6[:512].astype(F) * fct; v = q6[512:].astype(F) * fct
    hx = rmsnorm(x, st.h_norm); kn = rmsnorm(k, st.k_norm)
    dot = f.seq_sum(hx * kn)
    gate = F(1) / (F(1) + f.expf(np.array([-F(dot / F(22.627416997969522))], F))[0])
    return np.asarray(x, F) + F(gate) * v, q6, gate
