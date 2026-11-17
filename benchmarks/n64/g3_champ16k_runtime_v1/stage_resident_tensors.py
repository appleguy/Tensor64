#!/usr/bin/env python3
"""Pack selected whole shared tensors into run-lifetime RDRAM residency."""
from __future__ import annotations

import struct

ALIGN = 64
MATRIX_ITEMS = (("wq", 0, 165120), ("wk", 165120, 41280),
                ("wv", 206400, 41280), ("wo", 247680, 165120),
                ("wg", 412800, 185792), ("wu", 598592, 185792),
                ("wd", 784384, 185792))
CPU_OFF = 970176
TAIL_ITEMS = (("attn_norm", CPU_OFF, 2560), ("ffn_norm", CPU_OFF + 2560, 2560),
              ("step0", CPU_OFF + 5120, 2560), ("step1", CPU_OFF + 7680, 2560))
ITEMS = tuple((name, off, size) for name, off, size in (*MATRIX_ITEMS, *TAIL_ITEMS))
ITEM_COUNT = len(ITEMS)
CPU_TAIL_MASK = sum(1 << i for i in range(7, ITEM_COUNT))
RESIDENT_TABLE_BYTES = 384  # includes allocator/alignment overhead conservatively
STRICT_LIMIT = 7_597_480
BASELINE_HIGH_WATER = 6_939_952
HEADROOM = STRICT_LIMIT - BASELINE_HIGH_WATER
EXPERTS = 10


def _align(value: int) -> int:
    return (value + ALIGN - 1) & ~(ALIGN - 1)


def make_plan() -> dict:
    """Maximize cached bytes with exact 3-shared-slot ring-stride credit."""
    sizes = [size for _, _, size in ITEMS]
    by_sum: dict[int, list[int]] = {}
    for mask in range(1 << ITEM_COUNT):
        if mask & CPU_TAIL_MASK != CPU_TAIL_MASK:
            continue  # every CPU-read byte is resident; ring-slot invalidation is then provably unnecessary
        total = sum(sizes[i] for i in range(ITEM_COUNT) if mask & (1 << i))
        by_sum.setdefault(total // ALIGN, []).append(mask)
    values = sorted(by_sum)
    # The RDRAM plan includes data, a conservative 384-B table/allocation guard,
    # and the three shared ring strides released by the minimum layer reduction.
    budget = (HEADROOM - RESIDENT_TABLE_BYTES) // ALIGN
    best = None
    for minimum in values:
        options = [v for v in values if v >= minimum]
        cap = budget + 3 * minimum
        if options[0] > cap // 10:
            continue
        reach = [1]
        for _ in range(10):
            prior = reach[-1]
            nxt = 0
            for value in options:
                if value <= cap:
                    nxt |= prior << value
            reach.append(nxt & ((1 << (cap + 1)) - 1))
        total = reach[-1].bit_length() - 1
        if total < 0 or not (reach[-1] >> total) & 1:
            continue
        if best is None or (total, minimum) > (best[0], best[1]):
            remaining = total
            chosen = []
            for layer in range(10, 0, -1):
                choices = [v for v in options if v <= remaining and (reach[layer - 1] >> (remaining - v)) & 1]
                if not choices:
                    raise AssertionError("knapsack reconstruction failed")
                value = max(choices)
                chosen.append(value)
                remaining -= value
            chosen.reverse()
            masks = [min(by_sum[v], key=lambda m: (-m.bit_count(), m)) for v in chosen]
            best = (total, minimum, masks)
    if best is None:
        raise ValueError("no feasible resident tensor plan")
    total, minimum, masks = best
    layers = []
    offset = 0
    for layer, mask in enumerate(masks):
        offsets = [0xFFFFFFFF] * ITEM_COUNT
        for item, (_, _, size) in enumerate(ITEMS):
            if mask & (1 << item):
                offsets[item] = offset
                offset += size
        layers.append({"global_layer": layer, "mask": mask, "bytes": sum(
            ITEMS[i][2] for i in range(ITEM_COUNT) if mask & (1 << i)), "asset_offset": offsets})
    net = total * ALIGN + RESIDENT_TABLE_BYTES - 3 * minimum * ALIGN
    if net > HEADROOM:
        raise AssertionError(f"resident planner exceeded headroom: {net} > {HEADROOM}")
    return {"layers": layers, "resident_bytes": total * ALIGN, "minimum_layer_saved_bytes": minimum * ALIGN,
            "ring_bytes_released": 3 * minimum * ALIGN, "rdram_increment_bytes": net,
            "strict_headroom_bytes": HEADROOM, "rdram_slack_bytes": HEADROOM - net,
            "items": [{"name": name, "offset": off, "bytes": size} for name, off, size in ITEMS],
            "table_and_allocator_guard_bytes": RESIDENT_TABLE_BYTES,
            "steady_state_pi_bytes_saved_per_token": total * ALIGN,
            "128_token_amortized_pi_bytes_saved_per_token": (total * ALIGN * 127) // 128}


def repack_group(blob: bytes, group: int, plan: dict, experts: int = EXPERTS) -> tuple[bytes, bytes]:
    """Remove selected spans from shared records; return packed group and layer-ordered cache."""
    if blob[:8] != b"T64MOE01" or struct.unpack_from(">II", blob, 8) != (2, experts):
        raise ValueError("resident pack expects T64MOE01 v2 with ten expert records")
    layers = plan["layers"]
    resident = bytearray()
    group_base = min((x for layer in layers[group * 2:group * 2 + 2]
                      for x in layer["asset_offset"] if x != 0xFFFFFFFF), default=0)
    packed_layers = []
    for local in range(2):
        layer = layers[group * 2 + local]
        record = struct.unpack_from(">IIII", blob, 16 + 16 * local)
        shared_off, shared_bytes, expert_off, expert_bytes = record
        if shared_bytes != 980416 or expert_off != shared_off + shared_bytes:
            raise ValueError(f"g{group}l{local}: unsupported shared record geometry")
        for item, (_, off, size) in enumerate(ITEMS):
            if layer["mask"] & (1 << item):
                if layer["asset_offset"][item] - group_base != len(resident):
                    raise ValueError("cache table is not in global-layer order")
                resident.extend(blob[shared_off + off:shared_off + off + size])
        selected = [(off, off + size) for i, (_, off, size) in enumerate(ITEMS)
                    if layer["mask"] & (1 << i)]
        selected.sort()
        if any(start < CPU_OFF and end > CPU_OFF for start, end in selected):
            raise ValueError("cache item crosses CPU tail boundary")
        removed = [(off, off + size) for i, (_, off, size) in enumerate(ITEMS)
                   if layer["mask"] & (1 << i)]
        removed.sort()
        kept = bytearray()
        cursor = 0
        for start, end in removed:
            if start < cursor or end > shared_bytes:
                raise ValueError("invalid remove range")
            kept.extend(blob[shared_off + cursor:shared_off + start])
            cursor = end
        kept.extend(blob[shared_off + cursor:shared_off + shared_bytes])
        packed_layers.append({"old_shared_off": shared_off, "old_expert_off": expert_off,
                              "expert_bytes": expert_bytes, "shared": bytes(kept),
                              "expert_data": blob[expert_off:expert_off + experts * expert_bytes]})
    out = bytearray(blob[:64])
    previous_end = 64
    for local in range(2):
        layer = packed_layers[local]
        old = struct.unpack_from(">IIII", blob, 16 + 16 * local)
        old_shared, _, old_expert, old_expert_bytes = old
        new_shared = _align(len(out) + (old_shared - previous_end))
        out.extend(blob[previous_end:old_shared])
        if len(out) != new_shared:
            raise ValueError("unaligned preserved group gap")
        new_expert = new_shared + len(layer["shared"])
        out.extend(layer["shared"])
        out.extend(layer["expert_data"])
        previous_end = old_expert + experts * old_expert_bytes
        struct.pack_into(">IIII", out, 16 + 16 * local, new_shared,
                         len(layer["shared"]), new_expert, old_expert_bytes)
    if previous_end != len(blob):
        raise ValueError("unexpected source group tail")
    return bytes(out), bytes(resident)


def stage(source: str, plan: dict) -> str:
    """Patch the generated runtime for plan-specific pointers and one-time preload."""
    def once(old: str, new: str, label: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"resident tensor staging drift at {label}: {source.count(old)}")
        source = source.replace(old, new, 1)

    layer_bases = []
    offset_table = []
    for layer in plan["layers"]:
        cached = [x for x in layer["asset_offset"]]
        if layer["mask"] & CPU_TAIL_MASK != CPU_TAIL_MASK:
            raise ValueError("all CPU-read norms and step embeddings must have whole-case residency")
        base = next((x for x in cached if x != 0xFFFFFFFF), 0)
        layer_bases.append(base)
        offset_table.append([0xFFFF if x == 0xFFFFFFFF else (x - base) // ALIGN for x in cached])
    base_rows = ",\n    ".join(f"{x}u" for x in layer_bases)
    item_rows = ",\n    ".join("{" + ",".join(f"{x}u" for x in row) + "}" for row in offset_table)
    declarations = f'''static uint8_t *core_buffer;
enum {{ G3_RESIDENT_BYTES={plan['resident_bytes']}u, G3_RESIDENT_ITEMS={ITEM_COUNT} }};
static uint8_t *g3_resident_weights;
static const uint32_t g3_resident_base[10] = {{ {base_rows} }};
static const uint16_t g3_resident_off64[10][G3_RESIDENT_ITEMS] = {{
    {item_rows}
}};
static inline const uint8_t *g3_resident_item(unsigned layer, unsigned item) {{
    uint16_t off = g3_resident_off64[layer][item];
    return off == 0xffffu ? NULL : g3_resident_weights + g3_resident_base[layer] + (size_t)off * 64u;
}}'''
    once("static uint8_t *core_buffer;", declarations, "cache declarations")
    map_start = source.index("static bool map_stream_layer(")
    map_end = source.index("/* ---- streaming:", map_start)
    body = source[map_start:map_end]
    old = '''        e_mat *w = &m->w[global_layer][k]; w->rows = MAT_ROWS[k]; w->cols = MAT_COLS[k];
        w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;
        q = p + align64((size_t)(q - p));
        w->scales = q; q += (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2;
        q = p + align64((size_t)(q - p));'''
    new = '''        e_mat *w = &m->w[global_layer][k]; w->rows = MAT_ROWS[k]; w->cols = MAT_COLS[k];
        const uint8_t *cached = g3_resident_item(global_layer, k);
        if (cached) {
            w->codes = cached;
            w->scales = cached + align64((size_t)MAT_ROWS[k] * MAT_COLS[k] / 2);
            continue;
        }
        w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;
        q = p + align64((size_t)(q - p));
        w->scales = q; q += (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2;
        q = p + align64((size_t)(q - p));'''
    if body.count(old) != 1:
        raise ValueError("matrix parser fragment drift")
    body = body.replace(old, new, 1)
    cpu_start = body.index("    for (unsigned d = 0; d < E_D; ++d) m->attn_norm")
    cpu_end = body.index("    size_t record_end", cpu_start)
    cpu = '''    const uint8_t *tail = g3_resident_item(global_layer, 7); if (!tail) tail = q;
    for (unsigned d = 0; d < E_D; ++d) {
        m->attn_norm[global_layer][d] = rdf32be(tail + 4 * d);
    }
    if (!g3_resident_item(global_layer, 7)) q = p + align64((size_t)(q - p) + E_D * 4);
    tail = g3_resident_item(global_layer, 8); if (!tail) tail = q;
    for (unsigned d = 0; d < E_D; ++d) {
        m->ffn_norm[global_layer][d] = rdf32be(tail + 4 * d);
    }
    if (!g3_resident_item(global_layer, 8)) q = p + align64((size_t)(q - p) + E_D * 4);
    unsigned step_base = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + local_layer;
    for (unsigned r = 0; r < LOOPS_PER_GROUP; ++r) {
        tail = g3_resident_item(global_layer, 9 + r); if (!tail) tail = q;
        for (unsigned d = 0; d < E_D; ++d)
            m->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(tail + 4 * d);
        if (!g3_resident_item(global_layer, 9 + r)) q = p + align64((size_t)(q - p) + E_D * 4);
    }
'''
    body = body[:cpu_start] + cpu + body[cpu_end:]
    source = source[:map_start] + body + source[map_end:]
    # Cached CPU tails are immutable and no longer reside in ring slots; preserve legacy invalidation otherwise.
    source = source.replace('data_cache_hit_invalidate(dst + stream.cpu_off, bytes - stream.cpu_off);',
                            'if (bytes > stream.cpu_off) data_cache_hit_invalidate(dst + stream.cpu_off, bytes - stream.cpu_off);')
    source = source.replace('data_cache_hit_invalidate(slot_ptr(k) + stream.cpu_off, bytes - stream.cpu_off);',
                            'if (bytes > stream.cpu_off) data_cache_hit_invalidate(slot_ptr(k) + stream.cpu_off, bytes - stream.cpu_off);')
    preload = '''static bool g3_preload_resident(void) {
    const char *name = "g3_resident_tensors.bin";
    uint32_t alias = dfs_rom_addr(name);
    int bytes = dfs_rom_size(name);
    if (!alias || bytes != (int)G3_RESIDENT_BYTES) {
        X5_STEP_FAIL("resident_tensor_asset", "addr=%08x,bytes=%d,expected=%u", (unsigned)alias, bytes, (unsigned)G3_RESIDENT_BYTES);
        return false;
    }
    g3_resident_weights = memalign(64, G3_RESIDENT_BYTES);
    if (!g3_resident_weights) return false;
    kernel_cache_wbi(g3_resident_weights, G3_RESIDENT_BYTES);
    dma_read(g3_resident_weights, alias & 0x1fffffffu, G3_RESIDENT_BYTES);
    kernel_cache_inv(g3_resident_weights, G3_RESIDENT_BYTES);
    return true;
}

'''
    once("/* ---- streaming: load k = ", preload + "/* ---- streaming: load k = ", "preload definition")
    once("    stream.buffer = core_buffer;", "    stream.buffer = core_buffer;\n    if (!g3_preload_resident()) goto fail;", "preload call")
    once("static void free_case_memory(void **resident) {",
         "static void free_case_memory(void **resident) {\n    if (g3_resident_weights) { free(g3_resident_weights); g3_resident_weights = NULL; }",
         "resident cleanup")
    return source
