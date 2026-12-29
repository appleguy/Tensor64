"""Use the Dec 17 pages.py visit and variant profiles with shared page packing."""
from codesign.tick_e2e.program_packing import Kernel, Visit, pack


def n1(pages, *, case="low", active=32, passes=3, count=3, seconds=1):
    """Match historical weighted cyclic visits, charging in nanoseconds.

    Only the pair has compute prices here. Historical code sizes are rounded
    to DMA alignment. DMEM was not modeled, so reserve it in full per call.
    """
    if active <= 0 or active % 2 or passes < 1 or case not in ("low", "high"):
        raise ValueError("expected positive pairs and passes and a known profile")
    variants = []
    profile = pages.S.LOW if case == "low" else pages.S.HIGH
    for name in ("n8", "n16", "n32", "n64"):
        timing, size, *_ = pages.S.profile(pages.replace(profile, kernel=name))
        ns = round(1000 * (timing["pair0"] + (active//2-1)*timing["pair1"] + timing["shared"]))
        variants.append(Kernel(name, size, 4096, ns))
    catalog = {role:[Kernel(role,size,4096,0)] for role,size in pages.SIZE.items()}
    catalog["pair"] = variants
    visits = [Visit(tuple(pages.visit(layer, repeat, active//2)), weight, True)
              for layer in range(5) for repeat, weight in enumerate((1, passes-1)) if weight]
    return pack(catalog, visits, pages=count, swap=13200, resident=pages.BASE,
                imem=pages.IMEM, seconds=seconds)


if __name__ == "__main__":
    import pages
    plan = n1(pages)
    print({k:v for k,v in plan.items() if k != "order"})

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
