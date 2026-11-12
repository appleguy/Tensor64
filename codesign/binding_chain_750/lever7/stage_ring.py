"""Fail-closed physical-only 4-shared/2-expert ring source staging.

Never edits checked-in sources. The shared and expert banks are independently
recyclable, preserving FIFO logical load order and exact record bytes.
"""
from __future__ import annotations


def once(src: str, before: str, after: str) -> str:
    count = src.count(before)
    if count != 1:
        raise ValueError(f"lever7 staging drift ({count} matches): {before[:100]!r}")
    return src.replace(before, after, 1)


def patch_sched(raw: str) -> str:
    raw = once(raw, "#define RING_SLOTS 3u",
               "#define RING_SLOTS 4u\n#define G3_EXPERT_SLOTS 2u /* independent MoE rear bank */")
    raw = once(raw, "&r->finished[ring_slot(r->prev_load)]",
               "&r->finished[(unsigned)(r->prev_load % G3_EXPERT_SLOTS)]")
    raw = once(raw,
               "return load < RING_SLOTS || r->finished[ring_slot(load)] >= (int64_t)load - (int64_t)RING_SLOTS;",
               "return load < G3_EXPERT_SLOTS || r->finished[(unsigned)(load % G3_EXPERT_SLOTS)] >= (int64_t)load - (int64_t)G3_EXPERT_SLOTS;")
    return raw


def patch_main(raw: str) -> str:
    raw = once(raw, "    uint8_t *buffer;\n    core_image images[X5_GROUPS];",
               "    uint8_t *buffer;\n    uint8_t *expert_buffer; /* 2-slot MoE rear, disjoint from 4 shared fronts */\n    core_image images[X5_GROUPS];")
    raw = once(raw, "    size_t slot_bytes, cpu_off;",
               "    size_t slot_bytes, expert_slot_bytes, cpu_off;")
    raw = once(raw,
               "const uint8_t *p, size_t layer_bytes) {",
               "const uint8_t *p, size_t layer_bytes, const uint8_t *expert_region) {")
    raw = once(raw, "const uint8_t *expert = p + layer_bytes, *e = expert;",
               "const uint8_t *expert = expert_region, *e = expert;")
    marker = "static inline uint8_t *slot_ptr(uint64_t k) { return stream.buffer + (size_t)slot_of(k) * stream.slot_bytes; }"
    raw = once(raw, marker,
               marker + "\nstatic inline uint8_t *expert_slot_ptr(uint64_t k) { return stream.expert_buffer + (size_t)(k % G3_EXPERT_SLOTS) * stream.expert_slot_bytes; }")
    raw = once(raw, "dma_read_async(slot_ptr(k) + im->layer_bytes[layer],",
               "dma_read_async(expert_slot_ptr(k),")
    raw = once(raw, "PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);",
               "PI_REG_DRAM = w7_phys24(expert_slot_ptr(k));")
    raw = once(raw, "map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer]);",
               "map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer], expert_slot_ptr(k));")
    raw = once(raw,
               "    stream.slot_bytes = align64(max_layer); stream.cpu_off = layer_cpu_off();",
               """    size_t max_shared = 0, max_expert = 0;
    for (unsigned g = 0; g < X5_GROUPS; ++g)
        for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l) {
            if (stream.images[g].layer_bytes[l] > max_shared)
                max_shared = stream.images[g].layer_bytes[l];
            if (stream.images[g].expert_bytes[l] > max_expert)
                max_expert = stream.images[g].expert_bytes[l];
        }
    stream.slot_bytes = align64(max_shared);
    stream.expert_slot_bytes = align64(max_expert);
    size_t ring_total = RING_SLOTS * stream.slot_bytes + G3_EXPERT_SLOTS * stream.expert_slot_bytes;
    stream.cpu_off = layer_cpu_off();""")
    raw = once(raw, "stream.cpu_off >= max_layer", "stream.cpu_off >= stream.slot_bytes")
    raw = once(raw, "core_buffer = memalign(64, RING_SLOTS * stream.slot_bytes);",
               "core_buffer = memalign(64, ring_total);")
    raw = once(raw, "name, rep, (unsigned)(RING_SLOTS * stream.slot_bytes)); goto fail; }",
               "name, rep, (unsigned)ring_total); goto fail; }")
    raw = once(raw, "kernel_cache_wbi(core_buffer, RING_SLOTS * stream.slot_bytes);",
               "kernel_cache_wbi(core_buffer, ring_total);")
    raw = once(raw, "    stream.buffer = core_buffer;",
               "    stream.buffer = core_buffer;\n    stream.expert_buffer = core_buffer + RING_SLOTS * stream.slot_bytes;")
    # Some G3 revisions add an allocation receipt; update it only if present.
    if raw.count("(unsigned)(RING_SLOTS * stream.slot_bytes),\n"):
        raw = once(raw, "(unsigned)(RING_SLOTS * stream.slot_bytes),\n",
                   "(unsigned)ring_total,\n")
    return raw
