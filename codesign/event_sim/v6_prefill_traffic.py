"""V6 c128 cold-expert traffic through the first prediction, on saved V8 routes.

Use the compact V8 weights in the existing dense cartridge reservations. Start
with FP32 router/norm constants and the FP16 KV arena in RDRAM. Each tile
executes all rows causally, retaining the original four outputs in rank order.
No expert stays resident across tiles or turns. KV counts describe logical
FP16 accesses, independent of cache hits or the prompt weight tile size.

The link floors assume ideal overlap at caller-supplied decimal MB/s. They omit
initial model load, SD list publication, HEAD/poll service, PI setup, arbitration,
compute and fill/drain. SD and PI both carry each expert byte. Do not add these
floors to a compute schedule as elapsed time.
"""
from math import isfinite

from .tinybrain_v6 import (CONSOLE_CONTEXT, KV_BYTES_PER_POSITION, LAYERS,
                           TOP, WIDTH, dense_cart_placement)
from .v6_packed_experts import LAYOUT, LIMIT, SCRATCH, SLATE
from .v6_trace import read_trace
from .v6_weight_layout import ATTN, PAGE, SECTOR, ceil_bytes


TILE_ROWS = 32
BATCHES = (1, 8, 16, TILE_ROWS)
PI_MB_S, SD_MB_S = 51.10, 23.11
# Prefill borrows the transient decode pages, never the fixed prefix pool.
SCRATCH_SPANS = ((SCRATCH, LIMIT), (SLATE[0], SLATE[-1] + PAGE))


def read_prompts(stream):
    """Return only input IDs from the Broad64 PROMPT/OUT/BYTES tape."""
    prompts = {}
    for line in stream:
        if line.startswith("PROMPT\t"):
            _, name, ids = line.rstrip("\n").split("\t")
            if not name or name in prompts:
                raise ValueError("missing or duplicate prompt name")
            prompts[name] = tuple(map(int, ids.split(",")))
    if not prompts:
        raise ValueError("empty prompt tape")
    return prompts


def read_step_zero(stream, prompts):
    """Keep every (position, layer, rank) from the V8 affine 4/free arm.

    read_trace validates the wire format but retains just the last position.
    The affine exporter writes the entire prompt in position-major order.
    """
    routes = {}
    for line in stream:
        fields = line.split("\t", 7)
        if fields[0] != "STEP" or fields[2:5] != ["4", "free", "0"]:
            continue
        name = fields[1]
        if name in routes or name not in prompts:
            raise ValueError(f"duplicate or unexpected STEP zero for {name}")
        arms, _ = read_trace([line])
        step = arms[4, "free"][name][0]
        ids = prompts[name]
        if step.n_input != len(ids) or step.input_id != ids[-1]:
            raise ValueError(f"STEP zero mismatches prompt {name}")
        flat = tuple(map(int, fields[7].split("\t", 1)[0].split(",")))
        routes[name] = tuple(flat[i:i+TOP] for i in range(0, len(flat), TOP))
    if routes.keys() != prompts.keys():
        raise ValueError("missing STEP zero")
    return routes


def route_tiles(n, groups, batch):
    """Match tinybrain.c mix(): ascending expert IDs, original per-row ranks."""
    if batch == "full":
        batch = n
    elif type(batch) is not int or not 1 <= batch <= TILE_ROWS:
        raise ValueError("expected 1 to 32 rows or the recompiled full prompt")
    if len(groups) != n * LAYERS or n < 1:
        raise ValueError("need all prompt rows, no decode rows")
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        for layer in range(LAYERS):
            active = {}
            for pos in range(start, stop):
                picks = groups[pos*LAYERS + layer]
                if len(picks) != TOP or len(set(picks)) != TOP or min(picks) < 0 or max(picks) >= 24:
                    raise ValueError("invalid top-four expert group")
                for rank, expert in enumerate(picks):
                    active.setdefault(expert, []).append((pos, rank))
            yield start, stop, layer, sorted(active.items())


def prefill_traffic(prompt_ids, groups, layout, *, batch=TILE_ROWS,
                    pi_mb_s=PI_MB_S, sd_mb_s=SD_MB_S):
    """One prompt, its full ordered STEP-zero groups and layout['mixes']['V8'].

    An embedding gathers one aligned eight-row group per ID. The final row
    alone performs a vocabulary scan. Alternate packed sector-aligned expert
    bundles between scratch and the transient slate. Publish at most PAGE
    bytes per SD job. SD control is unpriced.
    """
    n = len(prompt_ids)
    if not 1 <= n < CONSOLE_CONTEXT or any(not 0 <= t < 32000 for t in prompt_ids):
        raise ValueError("invalid c128 prompt")
    if any(not isfinite(rate) or rate <= 0 for rate in (pi_mb_s, sd_mb_s)):
        raise ValueError("expected positive finite link rates")
    bundles = layout["bundle_bytes"]
    jobs = layout["expert_packed_jobs"]
    cart = dense_cart_placement()
    if (layout["types"]["attn_v"] != {"Q8_0": LAYERS}
            or any(layout["types"][key] != {"Q4_K": LAYERS} for key in ATTN - {"attn_v"})
            or layout["types"]["token_embd"] != {"Q6_K": 1}
            or len(bundles) != LAYERS or len(jobs) != LAYERS
            or any(size <= 0 or size % SECTOR or count != ceil_bytes(size, PAGE)//PAGE
                   for size, count in zip(bundles, jobs))
            or layout["attention"] > LAYOUT[1] - LAYOUT[0]
            or layout["head"] > cart["head"][1] - cart["head"][0]
            or any(base % PAGE or max(bundles) > end-base for base, end in SCRATCH_SPANS)):
        raise ValueError("expected packed V8 layout within the dense cart reservations")

    loads = [0] * LAYERS
    tiles = 0
    for _, _, layer, active in route_tiles(n, groups, batch):
        loads[layer] += len(active)
        tiles += layer == 0
    experts = sum(count * size for count, size in zip(loads, bundles))
    embedding = n * layout["embedding_row"]
    attention = tiles * layout["attention"]
    head = layout["head"]
    final_norm = WIDTH * 4
    constants = tiles * (layout["fp32"] - final_norm) + final_norm
    pi = 8*embedding + attention + experts + head
    pi_ms = pi / (1000 * pi_mb_s)
    sd_ms = experts / (1000 * sd_mb_s)
    # Append through the current row before attending. TB_V8's tb_v6_grouped
    # shares one load among three queries. TB_SCALAR_ATTENTION rereads it.
    pairs = n * (n+1)//2
    return dict(prompt_rows=n, batch=batch, tiles=tiles, readout_rows=1, readout_index=n-1,
                expert_calls=n * LAYERS * TOP, expert_loads=sum(loads),
                layer_loads=loads, expert_bytes=experts, attention_bytes=attention,
                embedding_useful_bytes=embedding, embedding_bytes=8*embedding,
                head_bytes=head, fp32_read_bytes=constants,
                requested_bytes=embedding + attention + experts + constants + head,
                kv_write_bytes=n * KV_BYTES_PER_POSITION,
                kv_read_bytes=pairs * KV_BYTES_PER_POSITION,
                scalar_kv_read_bytes=3 * pairs * KV_BYTES_PER_POSITION,
                cart_stage_offsets=[base for base, _ in SCRATCH_SPANS],
                pi_bytes=pi, sd_bytes=experts, sd_sectors=experts//SECTOR,
                sd_jobs=sum(count*num for count, num in zip(loads, jobs)),
                pi_mb_s=pi_mb_s, sd_mb_s=sd_mb_s, pi_floor_ms=pi_ms,
                sd_floor_ms=sd_ms, transport_floor_ms=max(pi_ms, sd_ms))


def broad64(tape, trace, layout, *, batches=BATCHES, pi_mb_s=PI_MB_S, sd_mb_s=SD_MB_S):
    """Return batch -> turn ID -> traffic, with no reuse between independent turns."""
    prompts = read_prompts(tape)
    if prompts.keys() != {f"b{i:02d}" for i in range(1, 65)}:
        raise ValueError("expected all 64 Broad64 turns")
    groups = read_step_zero(trace, prompts)
    return {batch: {name: prefill_traffic(ids, groups[name], layout, batch=batch,
                                         pi_mb_s=pi_mb_s, sd_mb_s=sd_mb_s)
                    for name, ids in prompts.items()} for batch in batches}


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.4
