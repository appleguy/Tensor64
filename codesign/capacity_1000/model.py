"""Analytic byte, parameter and placement accounting for the 1000 ms capacity sweep.

Pure arithmetic, no Tick import. Every anchor is a documented shipped-model
number (G3 reference, G2-B checkpoint 81bf07a6, architecture e86cfa93); every
delta is computed from the geometry. Nothing here is a physical measurement of
a candidate: candidates are SIM-UNVALIDATED extrapolations of the shipped build.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

TICKS_PER_MS = 46875
TILE_BYTES = 258                      # 8x64 INT4 tile: 256 code bytes + 2 scale bytes
PI_DOMAIN = (512, 1_048_576)          # calibrated transfer sizes, bytes
NORM_STEP_BYTES_PER_D = 16            # 8,192 B norm/step block at D=512

from codesign import pwd0
from codesign.event_sim.capacity import ROM_CAP, STRETCH, STRICT, USB_END, USB_START

PI_SETUP, PI_SLOPE = pwd0.count_law("pwd4", "57.967", "2.407765")  # Count ticks; the same law as service_catalog.pi_v2_ticks

SHIPPED_ROM_BYTES = 66_715_648            # g5l2 build ROM (binding_chain_750/RESULT.md)
STREAM_START = 2_896_704                  # first group offset: legacy prefix 2,761,920 + 134,784 real Engram
LAYOUT_TAIL = 1_109_888                   # shipped ROM minus the legacy 65,605,760 B layout image (head etc.)
PREFIX_UNCERTAINTY = 4_456_448            # embedding table: could sit before or after the stream (ASSUMPTION)
SHIPPED_STRICT_HEADROOM = 16_016          # 01_ledger.md: free bytes under STRICT at G3
SHIPPED_RDRAM = STRICT - SHIPPED_STRICT_HEADROOM
SCRATCH_CUT = 3_584                       # physically exact scratch reduction, same ledger
FP32_VECTORS_PER_D = 16                   # ASSUMPTION: live D-wide FP32 vectors that grow with D
SHIPPED_ENGRAM_PARAMS = 805_300_000
# Actual trained G3 SD bank ABI: four 2-gram heads and four 3-gram heads,
# 34-byte packed INT4+FP16 rows, 15 rows per 512-byte physical sector.
# See benchmarks/n64/g3_champ16k_runtime_v1/EXPORT_ABI.md and test_sol11_bank.py.
ENGRAM_ORDER2_ROWS = 1_179_649
ENGRAM_ORDER3_ROWS = 1_966_123
ENGRAM_HEADS_PER_ORDER = 4
ENGRAM_ROWS_PER_SECTOR = 15
ENGRAM_SECTOR_BYTES = 512
SD_JOB_MS = 6.7                           # shipped 4,096 B / 8-sector Engram SD job, overlapped
SD_SECTOR_MS = SD_JOB_MS / 8


@dataclass(frozen=True)
class Geometry:
    d_model: int = 512
    kv_dim: int = 128
    head_dim: int = 64
    ffn_shared: int = 704
    ffn_expert: int = 640
    experts: int = 10
    top_k: int = 1
    head_rank: int = 128
    vocab: int = 16384
    ctx: int = 256
    layers: int = 10                  # physical layers; 5 groups x 2 layers
    visits: int = 2
    engram_dim: int = 1024
    engram_scale: float = 1.0         # rows multiplier on the 805.3M-parameter tables
    engram_lookups: int = 8           # 512 B SD sectors per token
    shared_slots: int = 3
    expert_slots: int = 3
    embed_on_sd: bool = False

    def validate(self):
        for name in ('d_model', 'kv_dim', 'ffn_shared', 'ffn_expert', 'head_rank'):
            if getattr(self, name) % 64:
                raise ValueError(f'{name} must be a multiple of 64 (8x64 tiles)')
        if self.d_model % self.head_dim or self.kv_dim % self.head_dim:
            raise ValueError('d_model and kv_dim must be multiples of head_dim')
        if (self.d_model // self.head_dim) % (self.kv_dim // self.head_dim):
            raise ValueError('query heads must be a multiple of kv heads (grouped-query attention)')
        if self.top_k != 1 or not 1 <= self.experts or self.top_k > self.experts:
            raise ValueError('only top-1 routing is modeled')
        if not 1 <= self.expert_slots <= self.shared_slots:
            raise ValueError('expert slots must be 1..shared slots')
        return self

    @property
    def n_heads(self):
        return self.d_model // self.head_dim

    @property
    def kv_heads(self):
        return self.kv_dim // self.head_dim

    @property
    def passes(self):
        return self.layers * self.visits


REFERENCE = Geometry()


def tiles(rows: int, cols: int) -> int:
    return -(-rows // 8) * -(-cols // 64)


def matrices(g: Geometry) -> dict[str, tuple[int, int]]:
    """(rows, cols) per streamed or resident matrix, rows = outputs."""
    return {'q': (g.d_model, g.d_model), 'o': (g.d_model, g.d_model),
            'k': (g.kv_dim, g.d_model), 'v': (g.kv_dim, g.d_model),
            'wg': (g.ffn_shared, g.d_model), 'wu': (g.ffn_shared, g.d_model),
            'wd': (g.d_model, g.ffn_shared),
            'eg': (g.ffn_expert, g.d_model), 'eu': (g.ffn_expert, g.d_model),
            'ed': (g.d_model, g.ffn_expert),
            'head_a': (g.head_rank, g.d_model), 'head_b': (g.vocab, g.head_rank),
            'engram': (g.engram_dim, g.d_model)}


def matrix_tiles(g: Geometry) -> dict[str, int]:
    return {name: tiles(r, c) for name, (r, c) in matrices(g).items()}


def _align16(n: int) -> int:
    return -(-n // 16) * 16


def shared_bytes(g: Geometry) -> int:
    t = matrix_tiles(g)
    attn = t['q'] + t['o'] + t['k'] + t['v']
    ffn = t['wg'] + t['wu'] + t['wd']
    return _align16((attn + ffn) * TILE_BYTES + NORM_STEP_BYTES_PER_D * g.d_model)


def expert_bytes(g: Geometry) -> int:
    t = matrix_tiles(g)
    return _align16((t['eg'] + t['eu'] + t['ed']) * TILE_BYTES)


def stream_bytes_per_token(g: Geometry) -> int:
    return g.layers * (shared_bytes(g) + g.top_k * expert_bytes(g))


def pi_transfer_ticks(nbytes: int) -> int:
    """PI law; a transfer above the calibrated 1 MiB domain splits into equal requests."""
    parts = -(-nbytes // PI_DOMAIN[1])
    ticks = parts * PI_SETUP + PI_SLOPE * nbytes
    return -(-ticks.numerator // ticks.denominator)


def pi_domain_flags(g: Geometry) -> list[str]:
    out = []
    for name, size in (('shared', shared_bytes(g)), ('expert', expert_bytes(g))):
        if size > PI_DOMAIN[1]:
            out.append(f'{name} transfer {size} B exceeds the calibrated 1 MiB PI domain (split into '
                       f'{-(-size // PI_DOMAIN[1])} requests, EXTRAPOLATED)')
    return out


def pi_floor_ms(g: Geometry) -> float:
    """PI busy time for the streamed weights alone: the raw-transfer lower bound."""
    ticks = g.layers * (pi_transfer_ticks(shared_bytes(g)) + g.top_k * pi_transfer_ticks(expert_bytes(g)))
    return ticks / TICKS_PER_MS


def head_bytes(g: Geometry) -> int:
    t = matrix_tiles(g)
    return (t['head_a'] + t['head_b']) * TILE_BYTES


def engram_projection_bytes(g: Geometry) -> int:
    return matrix_tiles(g)['engram'] * TILE_BYTES


def embedding_bytes(g: Geometry) -> int:
    return g.vocab * 272              # 256 B of INT4 codes + 8 Q15 scales per row (README)


def router_bytes(g: Geometry) -> int:
    return g.layers * g.experts * g.d_model * 4   # FP32 router weights, resident


def kv_bytes(g: Geometry) -> int:
    """Resident hot KV: codes plus FP32 scales per position per layer (2,720 B/position at G3)."""
    per_position = g.layers * 2 * g.kv_dim + g.layers * 2 * g.kv_heads * 4
    return g.ctx * per_position


def ring_bytes(g: Geometry) -> int:
    return g.shared_slots * shared_bytes(g) + g.expert_slots * expert_bytes(g)


def rdram_ledger(g: Geometry) -> dict[str, int]:
    """Additive analytic high-water projection, not a proven allocation map.

    The fixed residual includes linked code/BSS, logits/scratch, UI, stack,
    tokenizer and allocator/SD buffers, all anchored to the shipped G3 sample.
    Input embeddings are in cartridge SDRAM and are *not* RDRAM residents.
    The runtime may change fixed allocations at new widths or contexts.
    """
    r = REFERENCE
    fixed = SHIPPED_RDRAM - (ring_bytes(r) + head_bytes(r) +
                              engram_projection_bytes(r) + router_bytes(r) + kv_bytes(r))
    return {'shared_ring': g.shared_slots * shared_bytes(g),
            'expert_ring': g.expert_slots * expert_bytes(g),
            'resident_head': head_bytes(g),
            'engram_projection': engram_projection_bytes(g),
            'router_fp32': router_bytes(g),
            'hot_kv': kv_bytes(g),
            'width_scratch_delta': FP32_VECTORS_PER_D * 4 * (g.d_model - r.d_model),
            'fixed_anchor_including_code_ui_stack': fixed}


def rdram_bytes(g: Geometry) -> int:
    """Shipped sustained RDRAM (STRICT - 16,016 B) plus per-component deltas.

    Components that depend on geometry: weight ring, resident head, Engram
    projection, router, hot KV, and D-wide FP32 work vectors. Everything else
    (code, tokenizer, SD buffers, stack) is held at the shipped value.
    """
    r = REFERENCE
    return (SHIPPED_RDRAM + (ring_bytes(g) - ring_bytes(r)) + (head_bytes(g) - head_bytes(r))
            + (engram_projection_bytes(g) - engram_projection_bytes(r))
            + (router_bytes(g) - router_bytes(r)) + (kv_bytes(g) - kv_bytes(r))
            + FP32_VECTORS_PER_D * 4 * (g.d_model - r.d_model))


def layer_record(g: Geometry) -> int:
    """One layer's cart record: the shared FFN/attention block plus every expert."""
    return shared_bytes(g) + g.experts * expert_bytes(g)


def rom_layout(g: Geometry, start_shift: int = 0) -> dict:
    """Cart layout with the builder's USB debug-window gap (event_sim.sweep_capacity.moe_layout rule).

    A layer record crossing the 0x3800000..+1 MiB window is pushed to the window end;
    the builder only supports that for a group's second layer. Shipped geometry reproduces
    the 65,605,760 B legacy layout image exactly.
    """
    rec = layer_record(g)
    at = STREAM_START + start_shift
    gaps, unplaceable = [], []
    for group in range(g.layers // 2):
        at += 64
        for layer in range(2):
            if at < USB_END and at + rec > USB_START:
                if layer == 1:
                    gap = (USB_END - at + 63) // 64 * 64
                    at += gap
                    gaps.append(gap)
                else:
                    unplaceable.append(group)
            at += rec
    return {'image': (at + 63) // 64 * 64, 'gaps': gaps, 'unplaceable_groups': unplaceable}


def sdram_bytes(g: Geometry, start_shift: int = 0) -> int:
    """ROM image in SC64 SDRAM: stream layout (with USB gap) plus the shipped tail and component deltas."""
    r = REFERENCE
    embed = lambda x: 0 if x.embed_on_sd else embedding_bytes(x)
    resident = (head_bytes(g) - head_bytes(r)) + (engram_projection_bytes(g) - engram_projection_bytes(r)) \
        + (router_bytes(g) - router_bytes(r)) + (embed(g) - embed(r))
    return rom_layout(g, start_shift)['image'] + LAYOUT_TAIL + resident


def sdram_worst_bytes(g: Geometry) -> int:
    """Worst ROM size over the prefix-placement uncertainty (embedding table before or after the stream)."""
    return max(sdram_bytes(g, shift) for shift in (-PREFIX_UNCERTAINTY, 0, PREFIX_UNCERTAINTY))


def sd_bytes_per_token(g: Geometry) -> int:
    return g.engram_lookups * 512 + (512 if g.embed_on_sd else 0)


def sd_extra_ms(g: Geometry) -> float:
    """ANALYTIC extra SD time on the PI resource versus shipped (lookups; embedding row on the critical path)."""
    extra = SD_SECTOR_MS * (g.engram_lookups - REFERENCE.engram_lookups)
    return extra + (SD_SECTOR_MS if g.embed_on_sd else 0.0)


def engram_params(g: Geometry) -> int:
    return round(SHIPPED_ENGRAM_PARAMS * g.engram_scale)


def engram_sd_bytes_int4(g: Geometry) -> int:
    """Physical SD bank footprint under the frozen 8-head row/sector ABI.

    This is *not* the streamed 8x64 258-byte weight tile representation.
    Row-scale changes assume each head's source table scales proportionally;
    a new table geometry needs regenerated hashes, exports and verification.
    """
    def sectors(rows: int) -> int:
        scaled = round(rows * g.engram_scale)
        return -(-scaled // ENGRAM_ROWS_PER_SECTOR)

    return (ENGRAM_HEADS_PER_ORDER * (sectors(ENGRAM_ORDER2_ROWS) +
             sectors(ENGRAM_ORDER3_ROWS)) * ENGRAM_SECTOR_BYTES)


def params(g: Geometry) -> dict[str, int]:
    t = matrix_tiles(g)
    per_layer_attn = (t['q'] + t['o'] + t['k'] + t['v']) * 512
    per_layer_shared = (t['wg'] + t['wu'] + t['wd']) * 512
    per_layer_expert = (t['eg'] + t['eu'] + t['ed']) * 512
    router = g.experts * g.d_model
    fixed = (g.vocab * g.d_model + g.head_rank * (g.d_model + g.vocab) + g.engram_dim * g.d_model)
    layer_total = per_layer_attn + per_layer_shared + g.experts * per_layer_expert + router
    layer_active = per_layer_attn + per_layer_shared + g.top_k * per_layer_expert + router
    return {'total': fixed + g.layers * layer_total, 'active': fixed + g.layers * layer_active}


def with_slots(g: Geometry, shared: int, expert: int) -> Geometry:
    return replace(g, shared_slots=shared, expert_slots=expert)


def fits(g: Geometry) -> dict:
    rd, sd, sw = rdram_bytes(g), sdram_bytes(g), sdram_worst_bytes(g)
    return {'rdram_bytes': rd, 'rdram_strict_headroom': STRICT - rd, 'rdram_stretch_headroom': STRETCH - rd,
            'sdram_bytes': sd, 'sdram_headroom': ROM_CAP - sd, 'sdram_worst_headroom': ROM_CAP - sw,
            'builder_gap_unplaceable': bool(rom_layout(g)['unplaceable_groups']),
            'rdram_ok_strict': rd <= STRICT, 'rdram_ok_stretch': rd <= STRETCH, 'sdram_ok': sd <= ROM_CAP, 'sdram_ok_worst': sw <= ROM_CAP}
