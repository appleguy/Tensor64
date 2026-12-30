"""Score rolling-cart bank exposure as a Tick placement tie-break."""
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

from .verify_schedule import Interval


def service_overlap(
    sd: Iterable[tuple[Interval, Hashable]],
    pi: Iterable[tuple[Interval, Hashable]],
) -> dict[tuple[Hashable, Hashable], int]:
    """Intersect two ordered, non-overlapping service rails by endpoint pair.

    Endpoints are caller-defined, so one sweep can be scored against many
    address layouts. Only the supplied half-open service intervals contribute.
    """
    rails = []
    for rail in (sd, pi):
        ordered = []
        for span, endpoint in rail:
            if span.start < 0 or span.end < span.start:
                raise ValueError("invalid service interval")
            if span.start == span.end:
                continue
            if ordered and span.start < ordered[-1][0].end:
                raise ValueError("service rail must be ordered and non-overlapping")
            ordered.append((span, endpoint))
        rails.append(ordered)

    sd_services, pi_services = rails
    totals = Counter()
    i = j = 0
    while i < len(sd_services) and j < len(pi_services):
        s, source = sd_services[i]
        p, target = pi_services[j]
        begin, end = max(s.start, p.start), min(s.end, p.end)
        if begin < end:
            totals[source, target] += end - begin
        if s.end <= p.end:
            i += 1
        if p.end <= s.end:
            j += 1
    return dict(totals)


@dataclass(frozen=True)
class PendingScore:
    sd_descriptors: int
    sd_bytes: int
    pending_pairs: int
    same_bank_pairs: int
    oldest_same_bank: int
    adjacent_bank_switches: int

    @property
    def tie_break(self) -> tuple[int, int]:
        """Lower is better after the primary Tick objective ties."""
        return self.oldest_same_bank, self.same_bank_pairs


def score_pending(
    groups: Iterable[Mapping[str, Any]],
    page_starts: Sequence[int],
    bank_for: Callable[[int], Hashable],
) -> PendingScore:
    """Replay Tick rolling bypass groups in actual issue order.

    Each group contains `requests` (with positive `pi_bytes`) and `actions`
    (request index, opcode, logical cart page ID, logical RAM landing ID).
    A page stays live from SD_ISSUE to PI_JOIN_RESTORE. The SD pending window
    ends at software SD_READY, independently of cart residence. A RAM
    landing stays live from PI_ISSUE to RELEASE. Groups must drain fully.
    Page starts use the caller's PI address space and bank mapping.
    """
    if not page_starts or any(type(start) is not int or start < 0 for start in page_starts):
        raise ValueError("expected nonnegative PI addresses for rolling pages")
    banks = tuple(map(bank_for, page_starts))
    sd_descriptors = sd_bytes = pending_pairs = same_bank_pairs = oldest_same_bank = switches = 0
    previous_page = None

    for group in groups:
        requests = group["requests"]
        widths = [request["pi_bytes"] for request in requests]
        if not widths or any(type(width) is not int or width <= 0 for width in widths):
            raise ValueError("expected positive transfer sizes for a rolling group")
        cart = {}
        pending = {}
        ram = {}
        active = None
        next_issue = next_pi = next_use = released = 0

        for request, op, page, landing in group["actions"]:
            label = f"{group.get('id', 'bypass')} request {request} {op}"
            if type(request) is not int or not 0 <= request < len(widths):
                raise ValueError(f"{label}: invalid request index")
            if type(page) is not int or page != request % len(page_starts):
                raise ValueError(f"{label}: invalid rolling page order")
            if type(landing) is not int or landing < 0:
                raise ValueError(f"{label}: invalid RAM landing")

            if op == "SD_ISSUE":
                if page in cart:
                    raise ValueError(f"{label}: overwrite of a live cart page")
                if active is not None or request != next_issue:
                    raise ValueError(f"{label}: invalid SD issue order")
                start = page_starts[page]
                end = start + widths[request]
                if any(start < page_starts[other] + widths[owner] and page_starts[other] < end
                       for other, owner in cart.items()):
                    raise ValueError(f"{label}: overlaps a live cart extent")
                cart[page] = request
                pending[request] = page
                next_issue += 1
                sd_descriptors += 1
                sd_bytes += widths[request]
                if previous_page is not None:
                    switches += banks[page] != banks[previous_page]
                previous_page = page
            elif op == "SD_READY":
                if active is not None or next(iter(pending), None) != request:
                    raise ValueError(f"{label}: invalid SD ready order")
                del pending[request]
            elif op == "PI_ISSUE":
                if active is not None or request != next_pi or cart.get(page) != request or request in pending:
                    raise ValueError(f"{label}: PI requires a ready cart page in request order")
                if landing in ram:
                    raise ValueError(f"{label}: overwrite of a live RAM landing")
                pending_pairs += len(pending)
                same_bank_pairs += sum(banks[page] == banks[other] for other in pending.values())
                oldest = next(iter(pending.values()), None)
                if oldest is not None:
                    oldest_same_bank += banks[page] == banks[oldest]
                active = request, landing
                ram[landing] = request, "busy"
                next_pi += 1
            elif op == "PI_JOIN_RESTORE":
                if active != (request, landing):
                    raise ValueError(f"{label}: no matching active PI")
                active = None
                del cart[page]
                ram[landing] = request, "ready"
            elif op == "USE":
                if request != next_use or ram.get(landing) != (request, "ready"):
                    raise ValueError(f"{label}: RAM landing not ready in request order")
                ram[landing] = request, "used"
                next_use += 1
            elif op == "RELEASE":
                if ram.get(landing) != (request, "used"):
                    raise ValueError(f"{label}: no matching used RAM landing")
                del ram[landing]
                released += 1
            else:
                raise ValueError(f"{label}: unsupported rolling action")

        if cart or ram or pending or active is not None or released != len(widths):
            raise ValueError(f"{group.get('id', 'bypass')}: incomplete group")

    return PendingScore(sd_descriptors, sd_bytes, pending_pairs, same_bank_pairs, oldest_same_bank, switches)
