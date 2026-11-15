"""Full SOL11 SD extents. No card access; raw rows and bank are separate files.

The index is the guest's arithmetic x5r_lba/x5r_lookup contract: eight
sequential tables at LBA 8192, four 128-byte slots per 512-byte sector.
Each slot starts with exactly 34 source bytes (32 packed INT4 + BE FP16).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

BASE_LBA = 8192
ROWS = (98317,) * 4 + (163841,) * 4
ROW_BYTES = 34
SLOTS = 4
SECTOR = 512
# (d_model, num_experts): shipped D512/E10, D640 primary E10, D640 fallback E12
SUPPORTED_D_EXPERTS = ((512, 10), (640, 10), (640, 12))
SUPPORTED_VOCAB = (16384, 8192)  # p1 16K; mix-8K for the D640 long run (b-913l.8)


def architecture_geometry(path: Path) -> dict:
    """Read frozen trainer geometry; every head owns a full prime-sized table.

    This only describes/ packs the bank. It does not imply that an existing
    guest or host replay has been configured for this geometry.
    """
    raw = path.read_bytes()
    arch = json.loads(raw)
    required = {'n_heads':8, 'n_kv_heads':2,
                'head_dim':64, 'n_groups':5, 'n_physical_layers':2, 'loops':2,
                'kv_share_loops':True, 'use_moe':True, 'top_k':1,
                'head_rank':128, 'head_tied_input':False,
                'moe_route_source':'prev_token_early', 'moe_top1_raw_gate':True,
                'moe_top1_st_gate':False, 'rms_norm_eps':1e-6, 'engram_after_step':0}
    if any(arch.get(k) != v or type(arch.get(k)) is not type(v) for k,v in required.items()):
        raise ValueError('architecture contains unsupported decoder geometry or routing')
    vocab = arch.get('vocab_size')
    if type(vocab) is not int or vocab not in SUPPORTED_VOCAB:
        raise ValueError('architecture contains unsupported vocab_size')
    d_model, experts = arch.get('d_model'), arch.get('num_experts')
    if (type(d_model) is not int or type(experts) is not int or
            (d_model, experts) not in SUPPORTED_D_EXPERTS):
        raise ValueError('architecture contains unsupported d_model/num_experts')
    shared, expert = arch.get('shared_ffn_hidden'), arch.get('expert_ffn_hidden')
    if (type(shared) is not int or type(expert) is not int or
            shared < 64 or shared > 4096 or shared % 64 or
            expert < 64 or expert > shared or expert % 64):
        raise ValueError('unsupported shared/expert FFN widths')
    if arch.get('loops_per_group') != [2]*5:
        raise ValueError('architecture requires five groups with two loops each')
    if type(arch.get('max_seq_len')) is not int or arch['max_seq_len'] < 255:
        raise ValueError('architecture max_seq_len cannot hold sustained proof')
    spec = arch.get('engram_v2')
    if not isinstance(spec, dict) or spec.get('orders') != [2, 3] or spec.get('heads') != 4 or spec.get('d_head') != 64 or spec.get('table_bits') != 4 or spec.get('seed', 0) != 0:
        raise ValueError('unsupported Engram v2 shape/hash; refuse incompatible bank')
    rows = spec.get('rows')
    if not isinstance(rows, list) or len(rows) != 2 or any(type(n) is not int or n < 2 or n > 0xffffffff for n in rows):
        raise ValueError('expected two positive table row counts')
    def next_prime(n):
        while True:
            if all(n % d for d in range(2, int(n**0.5) + 1)):
                return n
            n += 1
    primes = [next_prime(n) for n in rows]
    return dict(rows=[primes[0]] * 4 + [primes[1]] * 4,
                d_model=d_model, num_experts=experts, vocab_size=vocab,
                shared_ffn_hidden=shared, expert_ffn_hidden=expert,
                slots=15, stride=34, exact_fp16=True,
                architecture_max_seq_len=arch['max_seq_len'],
                architecture_sha256=hashlib.sha256(raw).hexdigest())


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def synthetic_tables(checkpoint: Path, output: Path, *, geometry=None) -> list[Path]:
    """Model-bound pseudo-random rows, NOT weights read from the checkpoint."""
    checkpoint_hash = sha_file(checkpoint)
    seed = int.from_bytes(bytes.fromhex(checkpoint_hash)[:16], 'big')
    rng = np.random.default_rng(seed)
    output.mkdir(exist_ok=False)
    paths = []
    for j, n in enumerate(ROWS if geometry is None else geometry['rows']):
        p = output / f'table{j}.rows34'
        with p.open('xb') as f:
            for start in range(0, n, 8192):
                count = min(8192, n-start)
                rows = np.empty((count, ROW_BYTES), dtype=np.uint8)
                rows[:, :32] = rng.integers(0, 256, (count, 32), dtype=np.uint8)
                rows[:, 32] = 0x30  # positive finite BE FP16 scale
                rows[:, 33] = 0x00
                f.write(rows.tobytes())
        paths.append(p)
    if sha_file(checkpoint) != checkpoint_hash:
        raise ValueError('model input changed during synthetic generation')
    return paths


def build(checkpoint: Path, tables: list[Path], output: Path, *, synthetic: bool, geometry=None) -> dict:
    """Full coverage only. Checkpoint SHA is a binding, not provenance proof."""
    if len(tables) != 8:
        raise ValueError('SOL11 requires all eight full tables, in order 2 heads 0..3 then order 3 heads 0..3')
    if not checkpoint.is_file():
        raise ValueError('checkpoint/model input must be an existing file')
    rows = ROWS if geometry is None else tuple(geometry['rows'])
    slots = SLOTS if geometry is None else geometry['slots']
    stride = 128 if geometry is None else geometry['stride']
    exact_fp16 = False if geometry is None else geometry['exact_fp16']
    if len(rows) != 8 or any(type(n) is not int or n <= 0 for n in rows) or (slots, stride) not in ((4,128),(15,34)):
        raise ValueError('unsupported bank geometry')
    for j, (p, n) in enumerate(zip(tables, rows)):
        if p.stat().st_size != n * ROW_BYTES:
            raise ValueError(f'table {j} needs exactly {n} rows of {ROW_BYTES} bytes')
    manifest = output.with_name(output.name + '.json')
    if output.exists() or manifest.exists():
        raise FileExistsError('refusing to overwrite bank or metadata')
    checkpoint_hash = sha_file(checkpoint)
    h = hashlib.sha256()
    index = []
    lba = BASE_LBA
    with output.open('xb') as dst:
        for j, (path, n) in enumerate(zip(tables, rows)):
            sectors = (n + slots - 1) // slots
            index.append(dict(table=j, order=2 if j < 4 else 3, head=j % 4,
                              rows=n, start_lba=lba, sectors=sectors,
                              source=str(path.resolve()), source_sha256=sha_file(path)))
            with path.open('rb') as src:
                for first in range(0, sectors, 2048):
                    ns = min(2048, sectors-first)
                    count = min(ns*slots, n-first*slots)
                    raw = src.read(count*ROW_BYTES)
                    if len(raw) != count*ROW_BYTES:
                        raise ValueError('source changed during packing')
                    source_rows = np.frombuffer(raw, dtype=np.uint8).reshape(count, ROW_BYTES)
                    scales = (source_rows[:,32].astype(np.uint16) << 8) | source_rows[:,33]
                    if not exact_fp16 and (np.any((scales & 0x8000) != 0) or np.any((scales & 0x7c00) == 0) or np.any((scales & 0x7c00) >= 0x3c00)):
                        raise ValueError(f'table {j}: scale would be rewritten by guest sanitizer')
                    out = np.zeros((ns, SECTOR), dtype=np.uint8)
                    for slot in range(slots):
                        subset = source_rows[slot::slots]
                        out[:len(subset), slot*stride:slot*stride+ROW_BYTES] = subset
                    blob = out.tobytes()
                    dst.write(blob); h.update(blob)
                if src.read(1):
                    raise ValueError('source grew during packing')
            if sha_file(path) != index[-1]['source_sha256']:
                raise ValueError('source changed during packing')
            lba += sectors
    if sha_file(checkpoint) != checkpoint_hash:
        raise ValueError('model input changed during packing')
    meta = dict(schema='t64-sol11-sd-bank-v1', status='synthetic/untrained' if synthetic else 'supplied full rows; provenance not attested',
                checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                bank_file=str(output.resolve()), sha256=h.hexdigest(), start_lba=BASE_LBA,
                last_lba=lba-1, sector_bytes=SECTOR, row_bytes=ROW_BYTES,
                slot_stride=stride, rows_per_sector=slots, tables=index,
                indexing='x5v6_engram_real.h x5r_row_index + x5r_lba',
                derivation=('PRNG seeded by model SHA; rows are not read from or trained in model' if synthetic
                            else 'input rows supplied externally; checkpoint-to-row provenance must be attested separately'))
    if geometry is not None:
        meta.update(architecture_sha256=geometry.get('architecture_sha256'),
                    scale_policy='exact BE IEEE-754 binary16; runtime compatibility not yet established',
                    runtime_compatibility='unverified')
    with manifest.open('x') as f:
        json.dump(meta, f, indent=2); f.write('\n')
    return meta
