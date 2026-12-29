"""V6 planar history adapter and opt-in TinyBrain source hook."""
from codesign.tick_e2e.joint_kv import Layout, Site

LAYERS, HEADS, DIM, CONTEXT = 12, 4, 64, 128
ROW = DIM * 2


def sites():
    return tuple(Site(f"layer.{i}", tuple(f"{plane}.{h}" for plane in ("keys", "values")
                                          for h in range(HEADS)), ROW) for i in range(LAYERS))


def candidates(nm, choices):
    """Choices are (capacity, key/value prefix bytes), bound to existing symbols."""
    by_name = {}
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[-1] in ("keys", "values"):
            addr, size = (int(s, 16) for s in fields[:2])
            if fields[-1] in by_name or size != LAYERS * HEADS * CONTEXT * ROW:
                raise ValueError("ambiguous or unexpected linked KV symbol")
            by_name[fields[-1]] = (addr, addr + size)
    envelopes = tuple(by_name[lane.split(".")[0]] for site in sites() for lane in site.lanes)
    for capacity, offset in choices:
        if not 0 < capacity <= CONTEXT or offset < 0 or offset % ROW:
            raise ValueError("invalid V6 geometry")
        bases = tuple(a + offset + (layer * HEADS + h) * capacity * ROW
                      for a, layer, h in ((envelopes[i * 2 * HEADS + j][0], i, j % HEADS)
                                         for i in range(LAYERS) for j in range(2 * HEADS)))
        yield Layout(capacity, bases, envelopes)


def header(layout):
    k, v = (layout.bases[i] - layout.envelopes[i][0] for i in (0, HEADS))
    # Check every head and layer before reducing the table to three constants.
    for i, (a, (lo, hi)) in enumerate(zip(layout.bases, layout.envelopes, strict=True)):
        layer, j = divmod(i, 2 * HEADS)
        off = k if j < HEADS else v
        expected = lo + off + (layer * HEADS + j % HEADS) * layout.capacity * ROW
        if a != expected or a + layout.capacity * ROW > hi:
            raise ValueError("layout cannot be lowered to V6 planar strides")
    if (len(layout.bases) != LAYERS * 2 * HEADS or not 0 < layout.capacity <= CONTEXT
            or min(k, v) < 0 or k % ROW or v % ROW):
        raise ValueError("invalid V6 C layout")
    return (f"#define TB_KV_CAPACITY {layout.capacity}\n"
            f"#define TB_KV_KEYS_OFFSET {k // 2}\n"
            f"#define TB_KV_VALUES_OFFSET {v // 2}\n")


def verify_link(layout, nm):
    """Use after linking; the selected absolute bindings are link-specific."""
    k = layout.bases[0] - layout.envelopes[0][0]
    same, = candidates(nm, ((layout.capacity, k),))
    if same != layout:
        raise ValueError("linked history addresses differ from the selected geometry")


def hook(source):
    """Apply once to the TinyBrain translation unit, after other build transforms."""
    arrays = ("static uint16_t keys[LAYERS][KV_HEADS][TB_CONTEXT][DIM];\n"
              "static uint16_t values[LAYERS][KV_HEADS][TB_CONTEXT][DIM];")
    replacement = """#ifdef TB_KV_CAPACITY
#if !defined(TB_V8) || defined(TB_CACHE_ATTENTION)
#error Generated KV requires the mixed V6 native history path
#endif
_Static_assert(LAYERS == 12 && KV_HEADS == 4 && DIM == 64 && TB_CONTEXT == 128,
               "generated KV architecture differs from target");
enum { TB_KV_ELEMENTS = LAYERS * KV_HEADS * TB_CONTEXT * DIM };
_Static_assert(TB_KV_CAPACITY > 0 && TB_KV_CAPACITY <= TB_CONTEXT, "invalid history capacity");
_Static_assert(TB_KV_KEYS_OFFSET + LAYERS * KV_HEADS * TB_KV_CAPACITY * DIM <= TB_KV_ELEMENTS &&
               TB_KV_VALUES_OFFSET + LAYERS * KV_HEADS * TB_KV_CAPACITY * DIM <= TB_KV_ELEMENTS,
               "history exceeds linked backing arrays");
static uint16_t keys[TB_KV_ELEMENTS], values[TB_KV_ELEMENTS];
#define TB_HISTORY_ROW(plane, l, h, p) \\
    (&plane[TB_KV_ ## plane ## _OFFSET + (((l) * KV_HEADS + (h)) * TB_KV_CAPACITY + (p)) * DIM])
#define TB_KV_keys_OFFSET TB_KV_KEYS_OFFSET
#define TB_KV_values_OFFSET TB_KV_VALUES_OFFSET
#else
""" + arrays + """
#define TB_KV_CAPACITY TB_CONTEXT
#define TB_HISTORY_ROW(plane, l, h, p) (&plane[l][h][p][0])
#endif"""
    edits = [(arrays, replacement),
             ("TB_CONTEXT - position - predict", "TB_KV_CAPACITY - position - predict"),
             ("TB_CONTEXT, pos + 1, attended, scores", "TB_KV_CAPACITY, pos + 1, attended, scores")]
    for name in ("keys", "values"):
        edits.extend((f"{name}[layer][{head}][{pos}][i]",
                      f"TB_HISTORY_ROW({name}, layer, {head}, {pos})[i]")
                     for head, pos in (("h", "pos"), ("kv_head", "prior"))
                     if f"{name}[layer][{head}][{pos}][i]" in source)
        edits.append((f"&{name}[layer][0][0][0]", f"TB_HISTORY_ROW({name}, layer, 0, 0)"))
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("TinyBrain history hook source changed: " + before)
        source = source.replace(before, after)
    return source


def render(source, layout):
    return header(layout) + hook(source)

# physical-memory · Codex GPT-6 · 01a2c2ee-ba17-7383-96e0-4ad9f27eedcf · trial-r79.1
