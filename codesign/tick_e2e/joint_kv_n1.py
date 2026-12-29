"""N1 block-major history byte geometry, from sc64/n1/n1.h."""
from codesign.tick_e2e.joint_kv import Layout, Site

BLOCK = 8192  # sizeof n1_kvb: 4096 K bytes and 4096 V bytes.
POSITIONS = 16


def block_geometry(passes, context, base, pool):
    """Supply link/runtime base and pool, or use a clearly modeled relative base."""
    names = ("stem.0", "stem.1", *(f"core.{i}" for i in range(5 * passes)), "coda")
    blocks = len(names)
    sites = tuple(Site(n, ("packed_kv",), BLOCK, POSITIONS, blocks * BLOCK) for n in names)
    layout = Layout(context, tuple(base + i * BLOCK for i in range(blocks)), (pool,) * blocks)
    return sites, layout

# physical-memory · Codex GPT-6 · 01a2c2ee-ba17-7383-96e0-4ad9f27eedcf · trial-r79.1
