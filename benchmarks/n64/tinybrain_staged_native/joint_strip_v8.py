"""Price the two linked Q4 call paths using matched physical receipts."""
from dataclasses import dataclass

from codesign.tick_e2e.joint_programs import choose_program


ROLES = {
    "q": (768, 24), "k": (768, 24), "o": (768, 24),
    "gate": (768, 24), "up": (768, 24), "down_q4": (512, 16),
}
VALID_BYTES = {768: 28416, 512: 18944}


def footprint(arm, width):
    """Half-open SP-local byte ranges from the two reviewed links."""
    if width not in VALID_BYTES:
        raise ValueError("unmeasured Q4 shape")
    shared = {"activation": (0, 0x210), "constants": (0xFA0, 0xFB0)}
    if arm == "stock":
        imem = (0, 0x200)
        dmem = dict(shared, weight=(0x640, 0xAC0), raw=(0xE00, 0xE40),
                    config=(0xFC0, 0xFD0))
    elif arm == "strip":
        imem = (0, 0x340)
        dmem = dict(shared, weight=(0x300, 0x780), alternate_weight=(0x780, 0xC00),
                    raw=(0xC00, 0xCC0 if width == 768 else 0xC80), config=(0xFC0, 0xFD4))
    else:
        raise ValueError("unlinked Q4 arm")
    return {"imem": imem, "imem_window": (0, 0x800), "dmem": dmem}


@dataclass(frozen=True)
class Envelope:
    calls: int
    ticks: int
    first: int
    fold: int

    def estimate(self, calls):
        """Aggregate average at this role and phase, including load and fold."""
        if type(calls) is not int or calls <= 0:
            raise ValueError("expected a positive projection count")
        return (self.ticks * calls + self.calls // 2) // self.calls


def profiles(stock, strip):
    """Read validated capture results (the result field under each capture)."""
    identity = ("prefill", "steps", "stop", "t1", "t2", "t3")
    if (not all(r["physical"] and r["hz"] == 46875000 for r in (stock, strip))
            or any(stock["ids"][key] != strip["ids"][key] for key in identity)
            or stock["media"]["build"] != "tb4c29" or strip["media"]["build"] != "tb4s29"):
        raise ValueError("expected physical TB4C and TB4S receipts")
    result = {"stock": {}, "strip": {}}
    for left, right in zip(stock["phases"][1:], strip["phases"][1:], strict=True):
        if (left["i"] != right["i"]
                or any(left[key] != right[key] for key in ("sd_bytes", "pi_bytes", "sd_calls"))
                or any(set(p["qstrip"]) != ROLES.keys() for p in (left, right))):
            raise ValueError("Q4 timing fixtures have different demand")
        for role, (width, tiles) in ROLES.items():
            a, b = left["qstrip"][role], right["qstrip"][role]
            if a["calls"] != b["calls"] or any(p["tiles"] != tiles for p in (a, b)):
                raise ValueError("Q4 timing fixtures have different projections")
            for name, row in (("stock", a), ("strip", b)):
                result[name][left["i"], role, width] = Envelope(
                    row["calls"], row["ticks"], row["first"], row["fold"])
    return result


def linked_programs(wave, measured, phase, bindings):
    """Bind consumer IDs to (role, width, calls) for the matching safe points.

    Each binding names the sole consumer of its wave request. Other requests
    use their original compute price. The measured replacement already pays
    the in-call IMEM load, so there are no additional page actions here.
    Apply separately verified memory footprints to each complete linked arm.
    """
    consumers = [request.consumers[0] for request in wave.requests]
    if (len(set(consumers)) != len(consumers) or not bindings
            or not bindings.keys() <= set(consumers)
            or any(request.consumers != (key,) for request, key in zip(wave.requests, consumers)
                   if key in bindings)):
        raise ValueError("Q4 price requires one whole consumer per bound request")

    def requests(arm):
        for request, key in zip(wave.requests, consumers):
            if key in bindings:
                role, width, calls = bindings[key]
                band_role = "down" if role == "down_q4" else role
                if request.band.role != band_role or request.band.valid_bytes != VALID_BYTES.get(width):
                    raise ValueError("Q4 price does not match packed band role and extent")
                ticks = measured[arm][phase, role, width].estimate(calls)
            else:
                ticks = wave.model.event_prices[key].value
            yield (((), ticks),)

    return tuple(choose_program(arm, (), (), requests(arm)) for arm in ("stock", "strip"))


def price_linked_decode(measured, phase, q4s_mask):
    """Replay linked pages and quote inclusive Q4 clocks for one b18 decode.

    Quote each role from its measured arm only if every visit keeps the
    endpoint's load pattern. Leave changed roles unpriced and still report
    their visits. The quoted clocks cover Q4 only.
    """
    from linked_page_trace import decode_epochs
    from linked_pages_v8 import Q4_ROLES, replay

    if phase not in (2, 3, 4):
        raise ValueError("linked decode geometry requires a decode phase")
    epochs = tuple(decode_epochs())
    selected = replay(epochs, q4s_mask)
    endpoints = {
        "stock": replay(epochs, 0),
        "strip": replay(epochs, (1 << len(Q4_ROLES)) - 1),
    }
    prices, unpriced = {}, []
    for bit, role in enumerate(Q4_ROLES):
        arm = "strip" if q4s_mask & (1 << bit) else "stock"
        actual = [v["load"] for v in selected["visits"] if v["role"] == role]
        reference = [v["load"] for v in endpoints[arm]["visits"] if v["role"] == role]
        width, _ = ROLES[role]
        envelope = measured[arm][phase, role, width]
        if len(actual) != envelope.calls:
            raise ValueError("Q4 timing fixture has different decode demand")
        if actual == reference:
            prices[role] = envelope.ticks
        else:
            unpriced.append(role)
    return dict(selected, inclusive_ticks_by_role=prices, unpriced_roles=unpriced,
                inclusive_q4_ticks=None if unpriced else sum(prices.values()))


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-r79
